"""Training pipeline: synthetic book -> model -> metrics, calibration, fairness audit -> model card."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

from creditlens.domain import fairness
from creditlens.domain.applicant import FEATURE_NAMES, MONOTONE
from creditlens.domain.generator import Dataset, generate
from creditlens.domain.scorecard import Economics, pd_to_score
from creditlens.infrastructure.credit_model import (
    CANDIDATE_RECIPE,
    CHAMPION_RECIPE,
    CreditModel,
    Recipe,
    train_booster,
)

FloatArray = npt.NDArray[np.float64]
MODEL_SUFFIX = ".model.txt"
CARD_SUFFIX = ".card.json"
DEFAULT_ROWS = 40_000
CALIBRATION_BINS = 10
SEED = 7

LIMITATIONS = [
    "Trained on a SYNTHETIC loan book with a known generating process; real portfolios are messier. Numbers describe the pipeline, not a real credit risk.",
    "Gender and age are never model inputs, but income, employment length and credit history act as proxies; the fairness audit measures the resulting gaps.",
    "No reject inference: the training data contains only the outcome of loans that were granted (here all applicants have an outcome).",
    "Probabilities are calibrated on the synthetic distribution; recalibrate on real data before any use.",
    "Fairness metrics describe disparity, they do not by themselves establish legality or business necessity.",
]


@dataclass(frozen=True, slots=True)
class Trained:
    model: CreditModel
    card: dict[str, Any]


def _split(ds: Dataset) -> tuple[slice, slice, slice]:
    n = len(ds)
    a, b = int(n * 0.6), int(n * 0.8)
    return slice(0, a), slice(a, b), slice(b, n)


def _ks(y: FloatArray, p: FloatArray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def _calibration(y: FloatArray, p: FloatArray) -> list[dict[str, float]]:
    order = np.argsort(p)
    rows: list[dict[str, float]] = []
    for chunk in np.array_split(order, CALIBRATION_BINS):
        rows.append(
            {"mean_predicted": float(p[chunk].mean()), "observed": float(y[chunk].mean()), "n": float(len(chunk))}
        )
    return rows


def _fairness(ds: Dataset, p: FloatArray, cutoff: float) -> dict[str, list[dict[str, Any]]]:
    approved = [bool(v) for v in (p <= cutoff)]
    y = [int(v) for v in ds.y]
    return {
        "gender": fairness.to_dicts(fairness.group_report(ds.gender, y, p.tolist(), approved)),
        "age_band": fairness.to_dicts(fairness.group_report(ds.age_band, y, p.tolist(), approved)),
    }


def build(recipe: Recipe, rows: int = DEFAULT_ROWS, seed: int = SEED) -> Trained:
    ds = generate(rows, seed)
    tr, va, te = _split(ds)
    booster = train_booster(recipe, ds.x[tr], ds.y[tr], ds.x[va], ds.y[va])
    digest = hashlib.sha256(booster.model_to_string().encode()).hexdigest()[:6]
    model = CreditModel(booster, f"{recipe.name}-{digest}")

    econ = Economics()
    cutoff = econ.cutoff
    p_test = model.predict_matrix(ds.x[te])
    y_test = ds.y[te]
    approved = p_test <= cutoff
    default_of_approved = float(y_test[approved].mean()) if approved.any() else 0.0
    profit_model = float(
        np.sum(np.where(approved, np.where(y_test == 1, -econ.loss_if_default, econ.profit_if_repaid), 0.0))
    )
    profit_all = float(np.sum(np.where(y_test == 1, -econ.loss_if_default, econ.profit_if_repaid)))
    approved_x = ds.x[te][approved]
    reference = {f: float(np.median(approved_x[:, i])) for i, f in enumerate(FEATURE_NAMES)}
    scores = [pd_to_score(float(v)) for v in p_test]

    test_ds = Dataset(x=ds.x[te], y=y_test, gender=ds.gender[te], age=ds.age[te])
    card: dict[str, Any] = {
        "version": model.version,
        "recipe": recipe.name,
        "intended_use": "Rank-order and price consumer instalment-loan applications; decisions are explained with principal reasons.",
        "out_of_scope": [
            "mortgages",
            "business lending",
            "any use on real applicants without recalibration and legal review",
        ],
        "training_data": {
            "source": "synthetic generator (creditlens.domain.generator)",
            "rows": {"train": len(ds.y[tr]), "validation": len(ds.y[va]), "test": len(y_test)},
            "default_rate": float(ds.y.mean()),
            "split": "60/20/20 random; early stopping on validation; every number below is from the held-out test split",
        },
        "features": list(FEATURE_NAMES),
        "monotone_constraints": {f: MONOTONE.get(f, 0) for f in FEATURE_NAMES} if recipe.monotone else {},
        "excluded_protected_attributes": ["gender", "age"],
        "metrics": {
            "roc_auc": float(roc_auc_score(y_test, p_test)),
            "ks": _ks(y_test, p_test),
            "gini": float(2 * roc_auc_score(y_test, p_test) - 1),
            "brier": float(brier_score_loss(y_test, p_test)),
            "log_loss": float(log_loss(y_test, p_test)),
            "calibration": _calibration(y_test, p_test),
            "score_min": int(min(scores)),
            "score_median": int(np.median(scores)),
            "score_max": int(max(scores)),
        },
        "policy": {
            "cutoff_pd": cutoff,
            "profit_if_repaid": econ.profit_if_repaid,
            "loss_if_default": econ.loss_if_default,
            "rule": "approve when expected profit is positive: PD <= gain / (gain + loss)",
            "approval_rate": float(approved.mean()),
            "default_rate_of_approved": default_of_approved,
            "profit_per_application": profit_model / len(y_test),
            "profit_per_application_approve_all": profit_all / len(y_test),
        },
        "fairness": _fairness(test_ds, p_test, cutoff),
        "feature_importance_gain": model.importance(),
        "reference_approved_median": reference,
        "limitations": LIMITATIONS,
    }
    return Trained(model, card)


def save(trained: Trained, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    v = trained.model.version
    # bytes, not write_text: Windows would translate newlines and corrupt the model file
    (directory / f"{v}{MODEL_SUFFIX}").write_bytes(trained.model.model_string().encode("utf-8"))
    (directory / f"{v}{CARD_SUFFIX}").write_bytes(json.dumps(trained.card, indent=2, sort_keys=True).encode("utf-8"))


def load_all(directory: Path) -> list[tuple[str, str, dict[str, Any]]]:
    """(version, model text, card) for every artifact in the directory, champion recipe first."""
    found = []
    for model_file in sorted(directory.glob(f"*{MODEL_SUFFIX}")):
        version = model_file.name[: -len(MODEL_SUFFIX)]
        card = json.loads((directory / f"{version}{CARD_SUFFIX}").read_text(encoding="utf-8"))
        found.append((version, model_file.read_bytes().decode("utf-8"), card))
    found.sort(key=lambda t: (t[2].get("recipe") != CHAMPION_RECIPE.name, t[0]))
    return found


def train_all(directory: Path, rows: int = DEFAULT_ROWS) -> list[Trained]:
    out = []
    for recipe in (CHAMPION_RECIPE, CANDIDATE_RECIPE):
        t = build(recipe, rows)
        save(t, directory)
        out.append(t)
    return out
