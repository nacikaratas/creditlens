"""PostgreSQL adapter: decisions, the model registry, shadow comparison and live fairness (all plain SQL)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from creditlens.application.errors import Conflict, NotFound
from creditlens.application.ports import ActiveModels, DecisionRecord, LoadedModel
from creditlens.domain.fairness import approval_disparity
from creditlens.infrastructure.credit_model import CreditModel

PROMOTION_LOCK = 726_013
STATUSES = ("candidate", "shadow", "champion", "retired")


def _json_default(record: DecisionRecord) -> list[dict[str, Any]]:
    return [{"feature": r.feature, "text": r.text, "contribution": r.contribution} for r in record.reasons]


class PgStore:
    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self._pool = ConnectionPool(
            dsn, min_size=min_size, max_size=max_size, kwargs={"row_factory": dict_row}, open=True
        )
        self._pool.wait()

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        with self._pool.connection() as conn:
            yield conn

    def close(self) -> None:
        self._pool.close()

    # ---- decisions -------------------------------------------------------------------------------------------------
    def save(self, record: DecisionRecord) -> tuple[int, bool]:
        a = record.applicant
        with self._conn() as conn, conn.transaction():
            row = conn.execute(
                """INSERT INTO applications (external_ref, annual_income, employment_years, credit_history_years,
                       debt_to_income, credit_utilization, delinquencies_2y, recent_inquiries_6m, open_accounts,
                       loan_amount, loan_term_months, loan_purpose, home_ownership)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (external_ref) DO NOTHING RETURNING id""",
                (
                    record.external_ref, a.annual_income, a.employment_years, a.credit_history_years, a.debt_to_income,
                    a.credit_utilization, a.delinquencies_2y, a.recent_inquiries_6m, a.open_accounts, a.loan_amount,
                    a.loan_term_months, a.loan_purpose.value, a.home_ownership.value,
                ),
            ).fetchone()  # fmt: skip
            if row is None:  # same external_ref seen before: replay returns the original decision
                existing = conn.execute(
                    "SELECT d.id FROM decisions d JOIN applications p ON p.id = d.application_id WHERE p.external_ref = %s",
                    (record.external_ref,),
                ).fetchone()
                if existing is None:
                    raise Conflict("application exists without a decision")
                return int(existing["id"]), False
            app_id = int(row["id"])
            if record.audit is not None:
                conn.execute(
                    "INSERT INTO audit_attributes (application_id, gender, age) VALUES (%s,%s,%s)",
                    (app_id, record.audit.gender.value, record.audit.age),
                )
            decision = conn.execute(
                """INSERT INTO decisions (application_id, model_version, outcome, pd, score, cutoff_pd, base_log_odds,
                       contributions, reasons)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                (
                    app_id, record.model_version, record.outcome, record.pd, record.score, record.cutoff_pd,
                    record.base_log_odds, Jsonb(record.contributions), Jsonb(_json_default(record)),
                ),
            ).fetchone()  # fmt: skip
            assert decision is not None
            decision_id = int(decision["id"])
            if record.notice is not None and record.notice_source is not None:
                conn.execute(
                    "INSERT INTO adverse_notices (decision_id, body, source, recourse) VALUES (%s,%s,%s,%s)",
                    (
                        decision_id, record.notice, record.notice_source,
                        Jsonb([
                            {"changes": [{"feature": c.feature, "from": c.from_value, "to": c.to_value} for c in r.changes],
                             "resulting_pd": r.resulting_pd}
                            for r in record.recourse
                        ]),
                    ),
                )  # fmt: skip
            for s in record.shadows:
                conn.execute(
                    "INSERT INTO shadow_scores (decision_id, model_version, outcome, pd, score) VALUES (%s,%s,%s,%s,%s)",
                    (decision_id, s.model_version, s.outcome, s.pd, s.score),
                )
            return decision_id, True

    _DECISION_SQL = """
        SELECT d.id, d.application_id, d.model_version, d.outcome, d.pd::float AS pd, d.score, d.cutoff_pd::float AS cutoff_pd,
               d.base_log_odds, d.contributions, d.reasons, d.created_at,
               p.external_ref, p.annual_income::float AS annual_income, p.employment_years::float AS employment_years,
               p.credit_history_years::float AS credit_history_years, p.debt_to_income::float AS debt_to_income,
               p.credit_utilization::float AS credit_utilization, p.delinquencies_2y, p.recent_inquiries_6m,
               p.open_accounts, p.loan_amount::float AS loan_amount, p.loan_term_months, p.loan_purpose, p.home_ownership,
               n.body AS notice, n.source AS notice_source, n.recourse
        FROM decisions d
        JOIN applications p ON p.id = d.application_id
        LEFT JOIN adverse_notices n ON n.decision_id = d.id
    """

    def get_decision(self, decision_id: int) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(self._DECISION_SQL + " WHERE d.id = %s", (decision_id,)).fetchone()
            if row is None:
                raise NotFound(f"decision {decision_id}")
            row["shadows"] = conn.execute(
                "SELECT model_version, outcome, pd::float AS pd, score FROM shadow_scores WHERE decision_id = %s ORDER BY model_version",
                (decision_id,),
            ).fetchall()
            return dict(row)

    def list_decisions(self, *, limit: int = 50, outcome: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                self._DECISION_SQL + " WHERE (%s::text IS NULL OR d.outcome = %s) ORDER BY d.id DESC LIMIT %s",
                (outcome, outcome, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._conn() as conn:
            by_outcome = {
                r["outcome"]: int(r["n"])
                for r in conn.execute("SELECT outcome, count(*) AS n FROM decisions GROUP BY outcome").fetchall()
            }
            agg = conn.execute(
                "SELECT count(*) AS n, coalesce(avg(score), 0)::float AS avg_score, coalesce(avg(pd), 0)::float AS avg_pd FROM decisions"
            ).fetchone()
            notices = {
                r["source"]: int(r["n"])
                for r in conn.execute("SELECT source, count(*) AS n FROM adverse_notices GROUP BY source").fetchall()
            }
        return {
            "decisions": by_outcome,
            "total": int(agg["n"]),
            "avg_score": agg["avg_score"],
            "avg_pd": agg["avg_pd"],
            "notices": notices,
        }

    # ---- registry --------------------------------------------------------------------------------------------------
    def register_model(self, version: str, model_text: str, card: dict[str, Any], *, status: str = "candidate") -> bool:
        if status not in STATUSES or status == "champion":
            raise ValueError("register as candidate/shadow; use promote() for the champion")
        with self._conn() as conn, conn.transaction():
            cutoff = card["policy"]["cutoff_pd"]
            row = conn.execute(
                """INSERT INTO model_versions (version, status, model_text, card, cutoff_pd) VALUES (%s,%s,%s,%s,%s)
                   ON CONFLICT (version) DO NOTHING RETURNING version""",
                (version, status, model_text, Jsonb(card), round(cutoff, 6)),
            ).fetchone()
            return row is not None

    def bootstrap(self, artifacts: list[tuple[str, str, dict[str, Any]]]) -> bool:
        """First start: first artifact becomes champion, the rest shadow. No-op when the registry is not empty."""
        with self._conn() as conn:
            if conn.execute("SELECT 1 FROM model_versions LIMIT 1").fetchone() is not None:
                return False
        for i, (version, text, card) in enumerate(artifacts):
            self.register_model(version, text, card, status="shadow")
            if i == 0:
                self.promote(version)
        return True

    def list_models(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT m.version, m.status, m.cutoff_pd::float AS cutoff_pd, m.created_at, m.promoted_at,
                          (m.card -> 'metrics' ->> 'roc_auc')::float AS roc_auc, (m.card -> 'metrics' ->> 'ks')::float AS ks,
                          (m.card -> 'policy' ->> 'approval_rate')::float AS approval_rate, m.card ->> 'recipe' AS recipe,
                          (SELECT count(*) FROM decisions d WHERE d.model_version = m.version) AS decisions,
                          (SELECT count(*) FROM shadow_scores s WHERE s.model_version = m.version) AS shadow_scores
                   FROM model_versions m ORDER BY m.created_at, m.version"""
            ).fetchall()
            return [dict(r) for r in rows]

    def model_card(self, version: str | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT version, status, card FROM model_versions WHERE (%s::text IS NULL AND status = 'champion') OR version = %s",
                (version, version),
            ).fetchone()
            if row is None:
                raise NotFound(f"model {version or 'champion'}")
            return {**row["card"], "status": row["status"]}

    def active_models(self) -> ActiveModels | None:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT version, status, model_text, card, cutoff_pd::float AS cutoff_pd FROM model_versions WHERE status IN ('champion','shadow')"
            ).fetchall()
        loaded = {
            r["version"]: (
                r["status"],
                LoadedModel(CreditModel.from_string(r["model_text"], r["version"]), r["cutoff_pd"], r["card"]),
            )
            for r in rows
        }
        champions = [m for s, m in loaded.values() if s == "champion"]
        if not champions:
            return None
        return ActiveModels(
            champions[0], tuple(m for s, m in sorted(loaded.values(), key=lambda t: t[1].version) if s == "shadow")
        )

    def set_status(self, version: str, status: str) -> None:
        if status not in ("candidate", "shadow", "retired"):
            raise ValueError("use promote() for the champion")
        with self._conn() as conn, conn.transaction():
            current = conn.execute(
                "SELECT status FROM model_versions WHERE version = %s FOR UPDATE", (version,)
            ).fetchone()
            if current is None:
                raise NotFound(f"model {version}")
            if current["status"] == "champion":
                raise Conflict("the champion cannot be demoted directly; promote another model")
            conn.execute("UPDATE model_versions SET status = %s WHERE version = %s", (status, version))

    def promote(self, version: str) -> str | None:
        """Make `version` the champion; the previous champion keeps scoring as a shadow (instant rollback path).

        Serialised by an advisory lock; the partial unique index `one_champion` is the backstop if anyone bypasses it.
        Returns the previous champion's version.
        """
        with self._conn() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (PROMOTION_LOCK,))
            target = conn.execute("SELECT status FROM model_versions WHERE version = %s", (version,)).fetchone()
            if target is None:
                raise NotFound(f"model {version}")
            previous = conn.execute("SELECT version FROM model_versions WHERE status = 'champion'").fetchone()
            if previous is not None and previous["version"] == version:
                return str(version)
            conn.execute("UPDATE model_versions SET status = 'shadow' WHERE status = 'champion'")
            conn.execute(
                "UPDATE model_versions SET status = 'champion', promoted_at = now() WHERE version = %s", (version,)
            )
            return None if previous is None else str(previous["version"])

    # ---- monitoring ------------------------------------------------------------------------------------------------
    def shadow_comparison(self, shadow_version: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT s.model_version AS shadow_version, d.model_version AS champion_version,
                          count(*) AS n,
                          avg((s.outcome = d.outcome)::int)::float AS agreement,
                          count(*) FILTER (WHERE d.outcome = 'approve' AND s.outcome = 'decline') AS newly_declined,
                          count(*) FILTER (WHERE d.outcome = 'decline' AND s.outcome = 'approve') AS newly_approved,
                          avg((d.outcome = 'approve')::int)::float AS champion_approval_rate,
                          avg((s.outcome = 'approve')::int)::float AS shadow_approval_rate,
                          avg(d.pd)::float AS champion_mean_pd,
                          avg(s.pd)::float AS shadow_mean_pd,
                          avg(abs(s.pd - d.pd))::float AS mean_abs_pd_diff,
                          percentile_cont(0.95) WITHIN GROUP (ORDER BY abs(s.pd - d.pd))::float AS p95_abs_pd_diff
                   FROM shadow_scores s
                   JOIN decisions d ON d.id = s.decision_id
                   WHERE s.model_version <> d.model_version AND (%s::text IS NULL OR s.model_version = %s)
                   GROUP BY s.model_version, d.model_version
                   ORDER BY s.model_version, d.model_version""",
                (shadow_version, shadow_version),
            ).fetchall()
            return [dict(r) for r in rows]

    def live_fairness(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT 'gender' AS attribute, a.gender AS grp, count(*) AS n,
                          avg((d.outcome = 'approve')::int)::float AS approval_rate, avg(d.pd)::float AS mean_pd
                   FROM decisions d JOIN audit_attributes a ON a.application_id = d.application_id GROUP BY a.gender
                   UNION ALL
                   SELECT 'age_band', a.age_band, count(*),
                          avg((d.outcome = 'approve')::int)::float, avg(d.pd)::float
                   FROM decisions d JOIN audit_attributes a ON a.application_id = d.application_id GROUP BY a.age_band
                   ORDER BY 1, 2"""
            ).fetchall()
        return approval_disparity([dict(r) for r in rows])


class PgModelProvider:
    """Reads the registry from PostgreSQL, cached for `ttl` seconds, so a promotion on any replica is picked up."""

    def __init__(self, store: PgStore, ttl: float = 5.0) -> None:
        self._store = store
        self._ttl = ttl
        self._cached: tuple[float, ActiveModels] | None = None

    def invalidate(self) -> None:
        self._cached = None

    def active(self) -> ActiveModels:
        from creditlens.application.errors import NoChampion

        now = time.monotonic()
        if self._cached is not None and now - self._cached[0] < self._ttl:
            return self._cached[1]
        active = self._store.active_models()
        if active is None:
            raise NoChampion("no champion model registered")
        self._cached = (now, active)
        return active
