"""Probability of default -> familiar 300-850 score, and the approve/decline policy."""

from __future__ import annotations

import math
from dataclasses import dataclass

SCORE_MIN = 300
SCORE_MAX = 850
BASE_SCORE = 600  # the score at BASE_ODDS good:bad
BASE_ODDS = 20.0
POINTS_TO_DOUBLE_ODDS = 50.0  # every +50 points doubles the good:bad odds (industry-standard scorecard scaling)
PD_FLOOR = 1e-6


def pd_to_score(pd: float) -> int:
    p = min(max(pd, PD_FLOOR), 1 - PD_FLOOR)
    odds = (1 - p) / p
    factor = POINTS_TO_DOUBLE_ODDS / math.log(2)
    raw = BASE_SCORE + factor * (math.log(odds) - math.log(BASE_ODDS))
    return int(min(max(round(raw), SCORE_MIN), SCORE_MAX))


def score_to_pd(score: int) -> float:
    factor = POINTS_TO_DOUBLE_ODDS / math.log(2)
    odds = math.exp((score - BASE_SCORE) / factor + math.log(BASE_ODDS))
    return 1 / (1 + odds)


@dataclass(frozen=True, slots=True)
class Economics:
    """Unit economics of one loan. They determine the cutoff, so the policy is explainable to the business."""

    profit_if_repaid: float = 1.0  # interest margin on a loan that is repaid
    loss_if_default: float = 6.0  # loss on a defaulted loan (in the same units)

    @property
    def cutoff(self) -> float:
        """Approve when expected profit is positive: (1-p)*gain - p*loss > 0  <=>  p < gain / (gain + loss)."""
        return self.profit_if_repaid / (self.profit_if_repaid + self.loss_if_default)


def decide(pd: float, cutoff: float) -> str:
    return "approve" if pd <= cutoff else "decline"
