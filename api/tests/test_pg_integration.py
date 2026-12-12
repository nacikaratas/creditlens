from __future__ import annotations

import threading
from typing import Any

import psycopg
import pytest

from creditlens.application.decisioning import DecisionService
from creditlens.application.errors import Conflict, NotFound
from creditlens.domain.applicant import AuditProfile, Gender
from creditlens.infrastructure.notices import TemplateNoticeWriter
from creditlens.infrastructure.pg import PgModelProvider, PgStore

from .helpers import good_applicant, risky_applicant

pytestmark = pytest.mark.integration


def _service(store: PgStore) -> DecisionService:
    return DecisionService(PgModelProvider(store, ttl=0), store, TemplateNoticeWriter())


def _exec(dsn: str, sql: str, params: tuple[Any, ...] = ()) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql, params)


def _one(dsn: str, sql: str, params: tuple[Any, ...] = ()) -> Any:
    with psycopg.connect(dsn, autocommit=True) as conn:
        row = conn.execute(sql, params).fetchone()
        return row[0] if row else None


# ---- registry ----------------------------------------------------------------------------------------------------------
def test_bootstrap_makes_first_artifact_champion_and_is_idempotent(seeded: PgStore, artifacts: Any) -> None:
    from creditlens.infrastructure import training

    models = seeded.list_models()
    assert [m["status"] for m in sorted(models, key=lambda m: m["status"])] == ["champion", "shadow"]
    assert seeded.bootstrap(training.load_all(artifacts)) is False
    active = seeded.active_models()
    assert active is not None and len(active.shadows) == 1
    assert active.champion.cutoff_pd == pytest.approx(1 / 7, abs=1e-6)


def test_database_allows_only_one_champion(seeded: PgStore, dsn: str) -> None:
    other = next(m["version"] for m in seeded.list_models() if m["status"] == "shadow")
    with pytest.raises(psycopg.errors.UniqueViolation):
        _exec(dsn, "UPDATE model_versions SET status = 'champion' WHERE version = %s", (other,))


def test_promote_swaps_champion_and_keeps_the_old_one_as_shadow(seeded: PgStore) -> None:
    before = next(m for m in seeded.list_models() if m["status"] == "champion")["version"]
    other = next(m["version"] for m in seeded.list_models() if m["status"] == "shadow")
    assert seeded.promote(other) == before
    statuses = {m["version"]: m["status"] for m in seeded.list_models()}
    assert statuses == {other: "champion", before: "shadow"}
    assert seeded.promote(other) == other  # idempotent
    with pytest.raises(NotFound):
        seeded.promote("nope")


def test_concurrent_promotions_never_produce_two_champions_or_errors(
    seeded: PgStore, artifacts: Any, trained: Any
) -> None:
    from creditlens.infrastructure import training

    # register a third version so threads have something to fight over
    text = trained[0].model.model_string()
    seeded.register_model("extra-v3", text, trained[0].card, status="shadow")
    versions = [v for v, _, _ in training.load_all(artifacts)] + ["extra-v3"]
    errors: list[BaseException] = []
    barrier = threading.Barrier(12)

    def worker(i: int) -> None:
        try:
            barrier.wait()
            seeded.promote(versions[i % len(versions)])
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    statuses = [m["status"] for m in seeded.list_models()]
    assert statuses.count("champion") == 1 and statuses.count("shadow") == 2


def test_champion_cannot_be_demoted_directly(seeded: PgStore) -> None:
    champ = next(m["version"] for m in seeded.list_models() if m["status"] == "champion")
    with pytest.raises(Conflict):
        seeded.set_status(champ, "retired")
    shadow = next(m["version"] for m in seeded.list_models() if m["status"] == "shadow")
    seeded.set_status(shadow, "retired")
    assert seeded.active_models() is not None and seeded.active_models().shadows == ()  # type: ignore[union-attr]


# ---- decisions and constraints -----------------------------------------------------------------------------------------
def test_decision_roundtrip_with_notice_shadow_and_audit(seeded: PgStore, dsn: str) -> None:
    service = _service(seeded)
    decision_id, record, created = service.decide(risky_applicant(), AuditProfile(Gender.FEMALE, 27), "ref-1")
    assert created and record.outcome == "decline"
    row = seeded.get_decision(decision_id)
    assert row["outcome"] == "decline" and row["notice"] and row["notice_source"] == "template"
    assert 1 <= len(row["reasons"]) <= 4 and len(row["shadows"]) == 1
    assert row["pd"] == pytest.approx(record.pd) and row["contributions"].keys() == record.contributions.keys()
    assert _one(dsn, "SELECT age_band FROM audit_attributes") == "18-29"  # generated column


def test_external_ref_makes_the_decision_idempotent(seeded: PgStore, dsn: str) -> None:
    service = _service(seeded)
    first, _, created1 = service.decide(good_applicant(), None, "same")
    second, _, created2 = service.decide(good_applicant(annual_income=1.0 + 90_000), None, "same")
    assert (created1, created2) == (True, False) and first == second
    assert _one(dsn, "SELECT count(*) FROM applications") == 1


def test_decisions_are_immutable(seeded: PgStore, dsn: str) -> None:
    decision_id, _, _ = _service(seeded).decide(risky_applicant(), None, "imm")
    for sql in (
        "UPDATE decisions SET outcome = 'approve' WHERE id = %s",
        "DELETE FROM decisions WHERE id = %s",
        "UPDATE adverse_notices SET body = 'edited by hand, definitely not the original' WHERE decision_id = %s",
        "DELETE FROM shadow_scores WHERE decision_id = %s",
    ):
        with pytest.raises(psycopg.errors.IntegrityConstraintViolation, match="append-only"):
            _exec(dsn, sql, (decision_id,))
    with pytest.raises(psycopg.errors.IntegrityConstraintViolation):
        _exec(
            dsn,
            "UPDATE applications SET loan_amount = 1 WHERE id = (SELECT application_id FROM decisions WHERE id = %s)",
            (decision_id,),
        )


def _insert_decision(dsn: str, *, outcome: str, pd: float, reasons: str, cutoff: float = 0.142857) -> int:
    with psycopg.connect(dsn, autocommit=True) as conn:
        app_id = conn.execute(
            """INSERT INTO applications (annual_income, employment_years, credit_history_years, debt_to_income, credit_utilization,
                   delinquencies_2y, recent_inquiries_6m, open_accounts, loan_amount, loan_term_months, loan_purpose, home_ownership)
               VALUES (50000,3,5,0.3,0.3,0,0,4,5000,36,'car','rent') RETURNING id"""
        ).fetchone()[0]  # type: ignore[index]
        version = conn.execute("SELECT version FROM model_versions WHERE status = 'champion'").fetchone()[0]  # type: ignore[index]
        return int(
            conn.execute(
                """INSERT INTO decisions (application_id, model_version, outcome, pd, score, cutoff_pd, base_log_odds, contributions, reasons)
                   VALUES (%s,%s,%s,%s,600,%s,0,'{}',%s::jsonb) RETURNING id""",
                (app_id, version, outcome, pd, cutoff, reasons),
            ).fetchone()[0]  # type: ignore[index]
        )


def test_database_rejects_a_decline_without_principal_reasons(seeded: PgStore, dsn: str) -> None:
    with pytest.raises(psycopg.errors.CheckViolation, match="decline_needs_reasons"):
        _insert_decision(dsn, outcome="decline", pd=0.5, reasons="[]")
    with pytest.raises(psycopg.errors.CheckViolation, match="decline_needs_reasons"):
        _insert_decision(dsn, outcome="decline", pd=0.5, reasons="[1,2,3,4,5]")
    assert _insert_decision(dsn, outcome="decline", pd=0.5, reasons='[{"feature":"x"}]') > 0


def test_database_rejects_a_decision_that_contradicts_the_cutoff(seeded: PgStore, dsn: str) -> None:
    with pytest.raises(psycopg.errors.CheckViolation, match="outcome_follows_cutoff"):
        _insert_decision(dsn, outcome="approve", pd=0.6, reasons="[]")
    with pytest.raises(psycopg.errors.CheckViolation, match="outcome_follows_cutoff"):
        _insert_decision(dsn, outcome="decline", pd=0.01, reasons='[{"feature":"x"}]')


def test_adverse_notice_can_only_attach_to_a_decline(seeded: PgStore, dsn: str) -> None:
    approved = _insert_decision(dsn, outcome="approve", pd=0.01, reasons="[]")
    body = "x" * 40
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        _exec(
            dsn, "INSERT INTO adverse_notices (decision_id, body, source) VALUES (%s, %s, 'template')", (approved, body)
        )
    declined = _insert_decision(dsn, outcome="decline", pd=0.5, reasons='[{"feature":"x"}]')
    _exec(dsn, "INSERT INTO adverse_notices (decision_id, body, source) VALUES (%s, %s, 'template')", (declined, body))


@pytest.mark.parametrize(
    "column,value",
    [
        ("annual_income", "-5"),
        ("debt_to_income", "9"),
        ("loan_term_months", "30"),
        ("loan_purpose", "'yacht'"),
        ("home_ownership", "'castle'"),
    ],
)
def test_application_check_constraints(seeded: PgStore, dsn: str, column: str, value: str) -> None:
    cols = {"annual_income": "50000", "employment_years": "1", "credit_history_years": "1", "debt_to_income": "0.3",
            "credit_utilization": "0.3", "delinquencies_2y": "0", "recent_inquiries_6m": "0", "open_accounts": "1",
            "loan_amount": "1000", "loan_term_months": "36", "loan_purpose": "'car'", "home_ownership": "'rent'"}  # fmt: skip
    cols[column] = value
    with pytest.raises(psycopg.errors.CheckViolation):
        _exec(dsn, f"INSERT INTO applications ({', '.join(cols)}) VALUES ({', '.join(cols.values())})")


# ---- monitoring --------------------------------------------------------------------------------------------------------
def test_shadow_comparison_is_computed_in_sql_and_matches_python(seeded: PgStore) -> None:
    service = _service(seeded)
    from creditlens.domain.generator import generate, row_to_applicant

    ds = generate(120, seed=4)
    records = [service.decide(row_to_applicant(ds.x[i]), None, f"s{i}")[1] for i in range(len(ds))]
    [report] = seeded.shadow_comparison()
    assert report["n"] == 120
    agree = sum(r.outcome == r.shadows[0].outcome for r in records)
    assert report["agreement"] == pytest.approx(agree / 120)
    diffs = sorted(abs(r.pd - r.shadows[0].pd) for r in records)
    assert report["mean_abs_pd_diff"] == pytest.approx(sum(diffs) / 120, abs=1e-6)
    assert report["newly_declined"] + report["newly_approved"] == 120 - agree
    assert report["champion_approval_rate"] == pytest.approx(sum(r.outcome == "approve" for r in records) / 120)
    # nothing to compare after a promotion until new traffic arrives with the new champion: old rows still compare
    assert report["champion_version"] != report["shadow_version"]


def test_live_fairness_groups_by_database_derived_age_band(seeded: PgStore) -> None:
    service = _service(seeded)
    for i, (g, age) in enumerate([(Gender.FEMALE, 25), (Gender.MALE, 45), (Gender.MALE, 61), (Gender.FEMALE, 33)]):
        service.decide(good_applicant(), AuditProfile(g, age), f"f{i}")
    rows = {(r["attribute"], r["grp"]): r for r in seeded.live_fairness()}
    assert rows[("gender", "female")]["n"] == 2 and rows[("age_band", "50+")]["n"] == 1
    assert rows[("age_band", "18-29")]["n"] == 1 and rows[("age_band", "30-49")]["n"] == 2
    assert all(r["flagged"] is False for r in rows.values())  # groups far below the minimum size are never flagged


def test_stats_and_listing(seeded: PgStore) -> None:
    service = _service(seeded)
    service.decide(good_applicant(), None, "a")
    service.decide(risky_applicant(), None, "b")
    stats = seeded.stats()
    assert (
        stats["total"] == 2
        and stats["decisions"] == {"approve": 1, "decline": 1}
        and stats["notices"] == {"template": 1}
    )
    assert [r["outcome"] for r in seeded.list_decisions(outcome="decline")] == ["decline"]
    assert seeded.list_decisions(limit=1)[0]["external_ref"] == "b"
    with pytest.raises(NotFound):
        seeded.get_decision(999)


def test_decisions_after_a_promotion_use_the_new_champion(seeded: PgStore) -> None:
    service = _service(seeded)
    _, before, _ = service.decide(good_applicant(), None, "p1")
    seeded.promote(before.shadows[0].model_version)
    _, after, _ = service.decide(good_applicant(), None, "p2")
    assert after.model_version == before.shadows[0].model_version
    assert after.shadows[0].model_version == before.model_version  # the old champion keeps shadow-scoring


def test_shadow_comparison_can_be_limited_to_one_version(seeded: PgStore) -> None:
    service = _service(seeded)
    service.decide(good_applicant(), None, "one")
    shadow = next(m["version"] for m in seeded.list_models() if m["status"] == "shadow")
    assert [r["shadow_version"] for r in seeded.shadow_comparison(shadow)] == [shadow]
    assert seeded.shadow_comparison("no-such-version") == []
