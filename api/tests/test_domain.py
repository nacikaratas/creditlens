from __future__ import annotations

import math

import numpy as np
import pytest

from creditlens.domain import fairness
from creditlens.domain.applicant import FEATURE_NAMES, Applicant, HomeOwnership, InvalidApplication, Purpose
from creditlens.domain.generator import generate, row_to_applicant
from creditlens.domain.reasons import MAX_REASONS, principal_reasons
from creditlens.domain.recourse import find_recourse
from creditlens.domain.scorecard import (
    BASE_ODDS,
    BASE_SCORE,
    POINTS_TO_DOUBLE_ODDS,
    Economics,
    decide,
    pd_to_score,
    score_to_pd,
)

from .helpers import good_applicant, risky_applicant


# ---- applicant ---------------------------------------------------------------------------------------------------------
def test_row_follows_feature_names_and_derives_loan_to_income() -> None:
    a = good_applicant(annual_income=100_000.0, loan_amount=25_000.0)
    row = dict(zip(FEATURE_NAMES, a.as_row(), strict=True))
    assert len(a.as_row()) == len(FEATURE_NAMES)
    assert row["loan_to_income"] == pytest.approx(0.25)
    assert row["loan_amount"] == 25_000.0


def test_protected_attributes_are_not_model_features() -> None:
    assert not {"gender", "age", "sex"} & set(FEATURE_NAMES)


@pytest.mark.parametrize(
    "field,value",
    [("annual_income", 0.0), ("debt_to_income", 3.5), ("credit_utilization", -0.1), ("loan_amount", -5.0),
     ("loan_term_months", 30), ("delinquencies_2y", -1), ("employment_years", -2.0)],
)  # fmt: skip
def test_invalid_applications_are_rejected(field: str, value: float) -> None:
    with pytest.raises(InvalidApplication):
        good_applicant(**{field: value})


def test_dict_roundtrip() -> None:
    a = risky_applicant()
    assert Applicant.from_dict(a.to_dict()) == a


# ---- scorecard ---------------------------------------------------------------------------------------------------------
def test_base_odds_map_to_base_score_and_pdo_doubles_odds() -> None:
    pd_base = 1 / (1 + BASE_ODDS)
    assert pd_to_score(pd_base) == BASE_SCORE
    assert pd_to_score(1 / (1 + 2 * BASE_ODDS)) == BASE_SCORE + round(POINTS_TO_DOUBLE_ODDS)


def test_score_is_monotone_decreasing_in_pd_and_clamped() -> None:
    scores = [pd_to_score(p) for p in (0.0001, 0.01, 0.05, 0.12, 0.3, 0.6, 0.95, 0.99999)]
    assert scores == sorted(scores, reverse=True)
    assert pd_to_score(0.0) == 850 and pd_to_score(1.0) == 300


def test_score_to_pd_roundtrip() -> None:
    for s in (450, 600, 720):
        assert pd_to_score(score_to_pd(s)) == s


def test_cutoff_is_break_even_pd() -> None:
    econ = Economics(profit_if_repaid=1.0, loss_if_default=6.0)
    cutoff = econ.cutoff
    assert cutoff == pytest.approx(1 / 7)
    expected_profit_at_cutoff = (1 - cutoff) * 1.0 - cutoff * 6.0
    assert expected_profit_at_cutoff == pytest.approx(0, abs=1e-12)
    assert decide(cutoff - 1e-6, cutoff) == "approve" and decide(cutoff + 1e-6, cutoff) == "decline"


# ---- reasons -----------------------------------------------------------------------------------------------------------
def test_reasons_are_the_risk_raising_features_largest_first_and_capped() -> None:
    contributions = {"debt_to_income": 0.9, "credit_utilization": 0.4, "annual_income": -0.5, "delinquencies_2y": 1.2,
                     "loan_amount": 0.1, "recent_inquiries_6m": 0.3, "open_accounts": 0.001}  # fmt: skip
    reasons = principal_reasons(contributions)
    assert [r.feature for r in reasons] == [
        "delinquencies_2y",
        "debt_to_income",
        "credit_utilization",
        "recent_inquiries_6m",
    ]
    assert len(reasons) == MAX_REASONS
    assert all(r.contribution > 0 for r in reasons)


def test_no_reasons_when_nothing_raises_risk() -> None:
    assert principal_reasons({"annual_income": -1.0, "debt_to_income": -0.2}) == []


# ---- recourse ----------------------------------------------------------------------------------------------------------
def _toy_pd(a: Applicant) -> float:
    return min(0.99, 0.05 + 0.25 * a.credit_utilization + 0.3 * a.loan_to_income)


def test_recourse_changes_only_actionable_features_and_reaches_the_cutoff() -> None:
    a = risky_applicant(credit_utilization=0.9, loan_amount=30_000.0, annual_income=60_000.0)
    cutoff = 1 / 7
    assert _toy_pd(a) > cutoff
    options = find_recourse(a, _toy_pd, cutoff)
    assert options
    for option in options:
        assert {c.feature for c in option.changes} <= {"loan_amount", "credit_utilization", "debt_to_income"}
        assert option.resulting_pd <= cutoff
        for c in option.changes:
            assert c.to_value < c.from_value


def test_recourse_is_empty_when_even_the_best_change_cannot_help() -> None:
    assert find_recourse(risky_applicant(), lambda _: 0.9, 1 / 7) == []


# ---- fairness ----------------------------------------------------------------------------------------------------------
def test_fairness_metrics_hand_computed() -> None:
    # group A: 100 people, 80 approved; group B: 100 people, 50 approved
    groups = ["A"] * 100 + ["B"] * 100
    approved = [True] * 80 + [False] * 20 + [True] * 50 + [False] * 50
    # defaults: A: 10 bad, all of them among the first 10 (approved); B: 20 bad, 5 approved
    defaulted = [1] * 10 + [0] * 90 + [1] * 5 + [0] * 45 + [1] * 15 + [0] * 35
    pd = [0.1] * 200
    rep = {r.group: r for r in fairness.group_report(groups, defaulted, pd, approved)}
    assert rep["A"].approval_rate == 0.8 and rep["B"].approval_rate == 0.5
    assert rep["B"].disparate_impact == pytest.approx(0.625) and rep["B"].flagged
    assert not rep["A"].flagged and rep["A"].disparate_impact == 1.0
    assert rep["A"].fpr == pytest.approx(1.0)  # all 10 bad were approved
    assert rep["B"].fpr == pytest.approx(0.25)
    assert rep["B"].tpr == pytest.approx(45 / 80)  # good in B: 45 approved of 80
    assert rep["A"].tpr == pytest.approx(70 / 90)
    assert rep["B"].equal_opportunity_gap == pytest.approx(45 / 80 - 70 / 90)
    assert rep["B"].calibration_ratio == pytest.approx(0.1 / 0.2)


def test_small_groups_are_never_flagged_and_length_mismatch_fails() -> None:
    rep = fairness.group_report(["A"] * 200 + ["B"] * 5, [0] * 205, [0.1] * 205, [True] * 200 + [False] * 5)
    assert not next(r for r in rep if r.group == "B").flagged
    with pytest.raises(ValueError):
        fairness.group_report(["A"], [0, 1], [0.1], [True])


def test_live_disparity_flags_low_ratio() -> None:
    rows = [
        {"attribute": "gender", "grp": "female", "n": 300, "approval_rate": 0.5},
        {"attribute": "gender", "grp": "male", "n": 300, "approval_rate": 0.75},
        {"attribute": "age_band", "grp": "50+", "n": 20, "approval_rate": 0.1},
        {"attribute": "age_band", "grp": "30-49", "n": 200, "approval_rate": 0.8},
    ]
    out = {(r["attribute"], r["grp"]): r for r in fairness.approval_disparity(rows)}
    assert out[("gender", "female")]["flagged"] is True
    assert out[("age_band", "50+")]["flagged"] is False  # too small to judge


# ---- generator ---------------------------------------------------------------------------------------------------------
def test_generator_is_deterministic_and_hits_target_default_rate() -> None:
    a, b = generate(3000, seed=1), generate(3000, seed=1)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)
    assert not np.array_equal(a.y, generate(3000, seed=2).y)
    assert abs(float(a.y.mean()) - 0.12) < 0.02


def test_generator_has_proxies_but_no_direct_gender_effect_on_default() -> None:
    ds = generate(20_000, seed=3)
    female = np.array([g == "female" for g in ds.gender])
    income = ds.x[:, FEATURE_NAMES.index("annual_income")]
    assert income[female].mean() < 0.95 * income[~female].mean()  # the proxy exists
    assert abs(ds.y[female].mean() - ds.y[~female].mean()) < 0.03  # but risk is similar by construction


def test_rows_roundtrip_to_valid_applicants() -> None:
    ds = generate(300, seed=5)
    for i in range(len(ds)):
        a = row_to_applicant(ds.x[i])
        assert a.loan_purpose in set(Purpose) and a.home_ownership in set(HomeOwnership)
        assert math.isclose(
            a.as_row()[FEATURE_NAMES.index("loan_to_income")],
            ds.x[i, FEATURE_NAMES.index("loan_to_income")],
            rel_tol=1e-3,
        )
