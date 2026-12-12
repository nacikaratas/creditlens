from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from creditlens.application.decisioning import DecisionService, score_with
from creditlens.application.ports import (
    ActiveModels,
    DecisionRecord,
    LoadedModel,
    NoticeFact,
    NoticeFacts,
)
from creditlens.domain.applicant import FEATURE_NAMES, MONOTONE
from creditlens.domain.generator import generate
from creditlens.domain.recourse import Change, Recourse
from creditlens.domain.scorecard import pd_to_score
from creditlens.infrastructure import training
from creditlens.infrastructure.credit_model import CreditModel
from creditlens.infrastructure.notices import (
    OpenAICompatNoticeWriter,
    TemplateNoticeWriter,
    validate_llm_text,
)

from .helpers import good_applicant, risky_applicant


def _loaded(t: training.Trained) -> LoadedModel:
    return LoadedModel(t.model, t.card["policy"]["cutoff_pd"], t.card)


# ---- model -------------------------------------------------------------------------------------------------------------
def test_shap_contributions_are_additive_and_match_the_prediction(trained: list[training.Trained]) -> None:
    model = trained[0].model
    for a in (good_applicant(), risky_applicant()):
        contributions, base = model.contributions(a)
        margin = base + sum(contributions.values())
        assert 1 / (1 + np.exp(-margin)) == pytest.approx(model.predict_pd(a), abs=1e-9)
        assert set(contributions) == set(FEATURE_NAMES)


def test_risk_ordering_is_sensible(trained: list[training.Trained]) -> None:
    model = trained[0].model
    assert model.predict_pd(good_applicant()) < 0.05 < 0.4 < model.predict_pd(risky_applicant())


@pytest.mark.parametrize("feature", sorted(MONOTONE))
def test_champion_respects_its_monotone_constraints(trained: list[training.Trained], feature: str) -> None:
    """Sweep each constrained feature across its range: PD must never move against the declared direction."""
    model, direction = trained[0].model, MONOTONE[feature]
    ds = generate(300, seed=99)
    idx = FEATURE_NAMES.index(feature)
    lo, hi = float(ds.x[:, idx].min()), float(ds.x[:, idx].max())
    sweep = np.linspace(lo, hi, 25)
    for row in ds.x[:60]:
        rows = np.tile(row, (len(sweep), 1))
        rows[:, idx] = sweep
        pd = model.predict_matrix(rows)
        diffs = np.diff(pd) * direction
        assert (diffs >= -1e-9).all(), f"{feature} violates its monotone constraint"


def test_candidate_has_no_constraints_and_card_says_so(trained: list[training.Trained]) -> None:
    champion, candidate = trained
    assert champion.card["monotone_constraints"] and not candidate.card["monotone_constraints"]
    assert champion.model.version != candidate.model.version


def test_model_card_contains_what_a_reviewer_needs(trained: list[training.Trained]) -> None:
    card = trained[0].card
    assert card["metrics"]["roc_auc"] > 0.68 and 0 < card["metrics"]["ks"] < 1
    assert len(card["metrics"]["calibration"]) == 10
    assert card["policy"]["cutoff_pd"] == pytest.approx(1 / 7)
    assert card["policy"]["profit_per_application"] > card["policy"]["profit_per_application_approve_all"]
    assert set(card["fairness"]) == {"gender", "age_band"}
    assert card["excluded_protected_attributes"] == ["gender", "age"]
    assert card["limitations"] and set(card["reference_approved_median"]) == set(FEATURE_NAMES)
    approved_default = card["policy"]["default_rate_of_approved"]
    assert approved_default < card["training_data"]["default_rate"]  # the policy actually removes risk


def test_calibration_is_reasonable(trained: list[training.Trained]) -> None:
    for row in trained[0].card["metrics"]["calibration"]:
        assert abs(row["mean_predicted"] - row["observed"]) < 0.06


def test_artifacts_roundtrip_through_disk_and_string(trained: list[training.Trained], artifacts: Path) -> None:
    loaded = training.load_all(artifacts)
    assert loaded[0][0] == trained[0].model.version  # champion recipe first
    version, text, _ = loaded[0]
    assert "\r" not in text  # written as bytes: Windows must not translate newlines inside the model file
    again = CreditModel.from_string(text, version)
    a = risky_applicant()
    assert again.predict_pd(a) == pytest.approx(trained[0].model.predict_pd(a), abs=1e-12)


def test_training_is_deterministic() -> None:
    from creditlens.infrastructure.credit_model import CHAMPION_RECIPE

    a = training.build(CHAMPION_RECIPE, rows=3000, seed=11)
    b = training.build(CHAMPION_RECIPE, rows=3000, seed=11)
    assert a.model.version == b.model.version


# ---- decision service (no database: in-memory adapters) --------------------------------------------------------------
class _Provider:
    def __init__(self, champion: LoadedModel, shadows: tuple[LoadedModel, ...] = ()) -> None:
        self._active = ActiveModels(champion, shadows)

    def active(self) -> ActiveModels:
        return self._active


class _MemoryRepo:
    def __init__(self) -> None:
        self.records: list[DecisionRecord] = []

    def save(self, record: DecisionRecord) -> tuple[int, bool]:
        self.records.append(record)
        return len(self.records), True


def _service(trained: list[training.Trained], *, shadows: bool = True) -> tuple[DecisionService, _MemoryRepo]:
    repo = _MemoryRepo()
    provider = _Provider(_loaded(trained[0]), (_loaded(trained[1]),) if shadows else ())
    return DecisionService(provider, repo, TemplateNoticeWriter()), repo


def test_decline_carries_reasons_notice_and_recourse(trained: list[training.Trained]) -> None:
    service, repo = _service(trained)
    _, record, _ = service.decide(risky_applicant())
    assert record.outcome == "decline"
    assert 1 <= len(record.reasons) <= 4 and all(r.contribution > 0 for r in record.reasons)
    assert record.notice and record.notice_source == "template"
    assert all(r.text in record.notice for r in record.reasons)
    assert repo.records == [record]


def test_approval_has_no_reasons_or_notice_and_shadows_are_scored(trained: list[training.Trained]) -> None:
    service, _ = _service(trained)
    _, record, _ = service.decide(good_applicant())
    assert record.outcome == "approve" and record.reasons == () and record.notice is None
    assert [s.model_version for s in record.shadows] == [trained[1].model.version]
    assert record.score == pd_to_score(record.pd)


def test_preview_persists_nothing(trained: list[training.Trained]) -> None:
    service, repo = _service(trained)
    scored, recourse = service.preview(risky_applicant())
    assert scored.outcome == "decline" and repo.records == []
    for option in recourse:
        assert option.resulting_pd <= scored.cutoff_pd


def test_recourse_really_flips_the_decision(trained: list[training.Trained]) -> None:
    """Apply the suggested change to the applicant: the champion must now approve."""
    champion = _loaded(trained[0])
    a = good_applicant(annual_income=45_000.0, debt_to_income=0.5, credit_utilization=0.85, loan_amount=24_000.0,
                       recent_inquiries_6m=2, credit_history_years=5.0, employment_years=3.0)  # fmt: skip
    scored = score_with(champion, a)
    if scored.outcome != "decline":
        pytest.skip("synthetic model approved this applicant")
    _, recourse = _service(trained)[0].preview(a)
    assert recourse, "a decline caused by actionable factors must have a path"
    changed = a.with_changes(**{c.feature: c.to_value for c in recourse[0].changes})
    assert score_with(champion, changed).outcome == "approve"


def test_decision_uses_the_stored_precision(trained: list[training.Trained]) -> None:
    scored = score_with(_loaded(trained[0]), risky_applicant())
    assert scored.pd == round(scored.pd, 7) and scored.cutoff_pd == round(scored.cutoff_pd, 6)


# ---- notices -----------------------------------------------------------------------------------------------------------
FACTS = NoticeFacts(
    score=512,
    reasons=(
        NoticeFact("debt_to_income", "Existing debt payments are high relative to income", 0.62, 0.22),
        NoticeFact("delinquencies_2y", "Delinquent payments on credit accounts in the last 2 years", 3, 0),
    ),
    recourse=(Recourse((Change("loan_amount", 25000.0, 9000.0),), 0.12),),
)


def test_template_notice_lists_reasons_and_actions() -> None:
    text, source = TemplateNoticeWriter().write(FACTS)
    assert source == "template" and "512" in text
    assert "Existing debt payments are high" in text and "lower the amount requested from 25,000 to about 9,000" in text
    assert "human review" in text


def _llm(reply: str | None, status: int = 200) -> OpenAICompatNoticeWriter:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        body = json.loads(request.content)
        assert "never" in body["messages"][0]["content"].lower() and "512" in body["messages"][1]["content"]
        if reply is None:
            return httpx.Response(status, json={})
        return httpx.Response(status, json={"choices": [{"message": {"content": reply}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatNoticeWriter("http://llm.test/v1", "k", "m", client=client)


GOOD_LLM = (
    "We could not approve your application. The main reasons: your existing debt payments are high relative to your "
    "income (0.62 vs 0.22 typical) and there were delinquent payments on your credit accounts in the last 2 years. "
    "Requesting a smaller amount, about 9,000, could change the outcome."
)


def test_llm_notice_is_used_when_it_passes_the_guardrail() -> None:
    text, source = _llm(GOOD_LLM).write(FACTS)
    assert source == "llm" and text == GOOD_LLM


@pytest.mark.parametrize(
    "reply",
    [
        GOOD_LLM + " We also noted your age.",  # protected attribute talk
        GOOD_LLM + " Our review covers a woman in your position.",
        GOOD_LLM.replace("9,000", "4,000"),  # invented number
        "We could not approve your application. Sorry.",  # reasons missing
    ],
)
def test_llm_notice_violating_the_guardrail_falls_back_to_the_template(reply: str) -> None:
    assert not validate_llm_text(reply, FACTS)
    _, source = _llm(reply).write(FACTS)
    assert source == "template"


@pytest.mark.parametrize("status,reply", [(500, None), (200, ""), (200, None)])
def test_llm_failure_falls_back_to_the_template(status: int, reply: str | None) -> None:
    _, source = _llm(reply, status).write(FACTS)
    assert source == "template"
