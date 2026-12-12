"""Group fairness metrics for a binary approve/decline policy.

Definitions (g = group, "good" = loan would be repaid):
  approval rate          P(approve | g)
  disparate impact ratio approval(g) / approval(reference group); the US "four-fifths rule" flags < 0.80
  equal opportunity gap  TPR(g) - TPR(reference), TPR = P(approve | good, g): do equally creditworthy people get
                         approved at equal rates?
  false approval gap     FPR(g) - FPR(reference), FPR = P(approve | bad, g)
  calibration ratio      mean predicted PD / observed default rate in g (1.0 = well calibrated for the group)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

FOUR_FIFTHS = 0.8
MIN_GROUP_SIZE = 100


@dataclass(frozen=True, slots=True)
class GroupStats:
    group: str
    n: int
    approval_rate: float
    default_rate_of_approved: float | None
    tpr: float | None  # approval rate among those who would repay
    fpr: float | None  # approval rate among those who would default
    mean_pd: float
    observed_default_rate: float
    calibration_ratio: float | None
    disparate_impact: float
    equal_opportunity_gap: float | None
    false_approval_gap: float | None
    flagged: bool


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def group_report(
    groups: Sequence[str], defaulted: Sequence[int], pd: Sequence[float], approved: Sequence[bool]
) -> list[GroupStats]:
    if not (len(groups) == len(defaulted) == len(pd) == len(approved)):
        raise ValueError("inputs must have the same length")
    raw: dict[str, dict[str, Any]] = {}
    for g, y, p, a in zip(groups, defaulted, pd, approved, strict=True):
        s = raw.setdefault(g, {"n": 0, "app": 0, "good": 0, "good_app": 0, "bad": 0, "bad_app": 0, "pd": 0.0})
        s["n"] += 1
        s["app"] += int(a)
        s["pd"] += p
        if y:
            s["bad"] += 1
            s["bad_app"] += int(a)
        else:
            s["good"] += 1
            s["good_app"] += int(a)
    eligible = {g: s for g, s in raw.items() if s["n"] >= MIN_GROUP_SIZE} or raw
    ref = max(eligible, key=lambda g: eligible[g]["app"] / eligible[g]["n"])
    ref_rate = raw[ref]["app"] / raw[ref]["n"]
    ref_tpr = _rate(raw[ref]["good_app"], raw[ref]["good"])
    ref_fpr = _rate(raw[ref]["bad_app"], raw[ref]["bad"])
    out: list[GroupStats] = []
    for g in sorted(raw):
        s = raw[g]
        rate = s["app"] / s["n"]
        tpr = _rate(s["good_app"], s["good"])
        fpr = _rate(s["bad_app"], s["bad"])
        observed = s["bad"] / s["n"]
        di = rate / ref_rate if ref_rate else 1.0
        out.append(
            GroupStats(
                group=g,
                n=s["n"],
                approval_rate=rate,
                default_rate_of_approved=_rate(s["bad_app"], s["app"]),
                tpr=tpr,
                fpr=fpr,
                mean_pd=s["pd"] / s["n"],
                observed_default_rate=observed,
                calibration_ratio=(s["pd"] / s["n"]) / observed if observed else None,
                disparate_impact=di,
                equal_opportunity_gap=None if tpr is None or ref_tpr is None else tpr - ref_tpr,
                false_approval_gap=None if fpr is None or ref_fpr is None else fpr - ref_fpr,
                flagged=s["n"] >= MIN_GROUP_SIZE and di < FOUR_FIFTHS,
            )
        )
    return out


def to_dicts(stats: Sequence[GroupStats]) -> list[dict[str, Any]]:
    return [asdict(s) for s in stats]


def approval_disparity(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the disparate-impact ratio to rows of {attribute, grp, n, approval_rate, ...} (reference = best group per attribute)."""
    by_attr: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_attr.setdefault(str(r["attribute"]), []).append(r)
    out: list[dict[str, Any]] = []
    for group_rows in by_attr.values():
        eligible = [r for r in group_rows if r["n"] >= MIN_GROUP_SIZE] or group_rows
        ref = max(float(r["approval_rate"]) for r in eligible)
        for r in group_rows:
            ratio = float(r["approval_rate"]) / ref if ref else 1.0
            out.append({**r, "disparate_impact": ratio, "flagged": r["n"] >= MIN_GROUP_SIZE and ratio < FOUR_FIFTHS})
    return out
