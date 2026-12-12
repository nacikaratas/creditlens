"""Counterfactual recourse: what could the applicant change to be approved?

Only *actionable* features are touched (never the credit history, income, delinquencies or protected attributes).
The search is a plain grid walk, so it stays correct for any model, including non-monotone ones.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from creditlens.domain.applicant import Applicant

PredictPd = Callable[[Applicant], float]
SAFETY_MARGIN = 0.005  # land clearly below the cutoff, not on it
STEPS = 60


@dataclass(frozen=True, slots=True)
class Change:
    feature: str
    from_value: float
    to_value: float


@dataclass(frozen=True, slots=True)
class Recourse:
    changes: tuple[Change, ...]
    resulting_pd: float


def _grid(start: float, stop: float, steps: int) -> list[float]:
    return [start + (stop - start) * i / steps for i in range(1, steps + 1)]


def _apply(applicant: Applicant, feature: str, value: float) -> Applicant:
    return applicant.with_changes(**{feature: value})


def _single(applicant: Applicant, predict: PredictPd, target: float, feature: str, floor: float) -> Recourse | None:
    start = float(getattr(applicant, feature))
    if start <= floor:
        return None
    for value in _grid(start, floor, STEPS):
        pd = predict(_apply(applicant, feature, value))
        if pd <= target:
            return Recourse((Change(feature, start, round(value, 2)),), pd)
    return None


def find_recourse(applicant: Applicant, predict: PredictPd, cutoff: float) -> list[Recourse]:
    """Cheapest single-feature options first; if none works, one combined option (smaller loan + lower utilization)."""
    target = cutoff - SAFETY_MARGIN
    options = [
        r
        for feature, floor in (
            ("loan_amount", applicant.loan_amount * 0.2),
            ("credit_utilization", 0.05),
            ("debt_to_income", 0.05),
        )
        if (r := _single(applicant, predict, target, feature, floor)) is not None
    ]
    if options:
        options.sort(key=lambda r: _relative_effort(r))
        return options
    return _combined(applicant, predict, target)


def _relative_effort(r: Recourse) -> float:
    return sum(abs(c.to_value - c.from_value) / max(abs(c.from_value), 1e-9) for c in r.changes)


def _combined(applicant: Applicant, predict: PredictPd, target: float) -> list[Recourse]:
    """Smaller loan + lower utilization + lower debt burden, moved together in proportion."""
    amount0, util0, dti0 = applicant.loan_amount, applicant.credit_utilization, applicant.debt_to_income
    for i in range(1, STEPS + 1):
        frac = i / STEPS
        amount = amount0 * (1 - 0.8 * frac)
        util = max(util0 * (1 - 0.9 * frac), 0.05)
        dti = max(dti0 * (1 - 0.8 * frac), 0.05)
        pd = predict(applicant.with_changes(loan_amount=amount, credit_utilization=util, debt_to_income=dti))
        if pd <= target:
            changes = [Change("loan_amount", amount0, round(amount, 2))]
            if util < util0:
                changes.append(Change("credit_utilization", util0, round(util, 3)))
            if dti < dti0:
                changes.append(Change("debt_to_income", dti0, round(dti, 3)))
            return [Recourse(tuple(changes), pd)]
    return []
