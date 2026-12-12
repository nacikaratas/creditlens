"""LightGBM probability-of-default model. SHAP values come from LightGBM's exact TreeSHAP (`pred_contrib=True`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from creditlens.domain.applicant import FEATURE_NAMES, MONOTONE, Applicant

FloatArray = npt.NDArray[np.float64]
SEED = 42
MAX_ROUNDS = 800
EARLY_STOPPING_ROUNDS = 40


@dataclass(frozen=True, slots=True)
class Recipe:
    """A reproducible way to train a model version."""

    name: str
    monotone: bool
    num_leaves: int
    learning_rate: float
    min_data_in_leaf: int

    def params(self) -> dict[str, Any]:
        return {
            "objective": "binary",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 2.0,
            "seed": SEED,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,
            "verbosity": -1,
            "monotone_constraints": [MONOTONE.get(f, 0) if self.monotone else 0 for f in FEATURE_NAMES],
            "monotone_constraints_method": "advanced",
        }


CHAMPION_RECIPE = Recipe("monotone", monotone=True, num_leaves=12, learning_rate=0.05, min_data_in_leaf=60)
CANDIDATE_RECIPE = Recipe("flexible", monotone=False, num_leaves=48, learning_rate=0.08, min_data_in_leaf=15)


class CreditModel:
    def __init__(self, booster: lgb.Booster, version: str) -> None:
        self._booster = booster
        self.version = version

    def predict_pd(self, applicant: Applicant) -> float:
        return float(self._booster.predict(np.asarray([applicant.as_row()], dtype=np.float64))[0])

    def predict_matrix(self, x: FloatArray) -> FloatArray:
        return np.asarray(self._booster.predict(x), dtype=np.float64)

    def contributions(self, applicant: Applicant) -> tuple[dict[str, float], float]:
        """(feature -> log-odds contribution, base value). base + sum(contributions) = raw margin = logit(PD)."""
        row = np.asarray([applicant.as_row()], dtype=np.float64)
        contrib = np.asarray(self._booster.predict(row, pred_contrib=True))[0]
        return {n: float(c) for n, c in zip(FEATURE_NAMES, contrib[:-1], strict=True)}, float(contrib[-1])

    def contributions_matrix(self, x: FloatArray) -> FloatArray:
        return np.asarray(self._booster.predict(x, pred_contrib=True), dtype=np.float64)

    def importance(self) -> dict[str, float]:
        gains = self._booster.feature_importance(importance_type="gain")
        total = float(sum(gains)) or 1.0
        return {n: float(g) / total for n, g in zip(FEATURE_NAMES, gains, strict=True)}

    def model_string(self) -> str:
        return str(self._booster.model_to_string())

    @staticmethod
    def from_string(text: str, version: str) -> CreditModel:
        return CreditModel(lgb.Booster(model_str=text), version)


def train_booster(
    recipe: Recipe, x_train: FloatArray, y_train: FloatArray, x_val: FloatArray, y_val: FloatArray
) -> lgb.Booster:
    names = list(FEATURE_NAMES)
    d_train = lgb.Dataset(x_train, label=y_train, feature_name=names)
    d_val = lgb.Dataset(x_val, label=y_val, reference=d_train)
    return lgb.train(
        recipe.params(),
        d_train,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[d_val],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
