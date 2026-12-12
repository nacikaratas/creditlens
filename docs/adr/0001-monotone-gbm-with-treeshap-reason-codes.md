# ADR 0001: A monotone gradient-boosted model with exact TreeSHAP as the reason-code engine

Status: accepted

## Context
Credit decisions must be explainable twice: to the *regulator/model-risk team* (is the model sane?) and to the *declined applicant*
(what were the principal reasons? ECOA / Regulation B requires up to four). The classic answer is a logistic-regression scorecard
(transparent, but weaker on interactions). A black-box model scores better but cannot, by itself, say why.

## Decision
* Champion = **LightGBM with monotone constraints** on the eight features where direction is unambiguous (more income, tenure and
  history never raise risk; more debt, utilisation, delinquencies, inquiries and loan-to-income never lower it).
* Explanations = LightGBM's **exact TreeSHAP** (`predict(pred_contrib=True)`), not a surrogate model or LIME. SHAP values are in log-odds,
  and `base + sum(contributions) = logit(PD)` holds exactly (asserted in a test), so the reasons add up to the score.
* **Principal reasons** are the (at most four) features whose contribution raised risk by more than 0.02 log-odds, most influential first.
* An unconstrained "flexible" model is trained alongside as the **challenger**; it runs in shadow (ADR 0002) instead of replacing the champion.

## Consequences
+ A declined applicant never sees a reason that contradicts common sense ("your *higher* income hurt you"): constraints make that impossible,
  and a parametrised test sweeps every constrained feature across its range for every sampled row.
+ No extra dependency: `pred_contrib` ships with LightGBM (the `shap` package pulls numba/llvmlite).
+ Cost: the constraints give up a little accuracy. Measured on the held-out test set: ROC AUC 0.737 (monotone) vs 0.731 (flexible),
  so on this data the constraints cost nothing; on real data expect a small price, which is the explicit trade for explainability.
- SHAP explains the *model*, not causality. "Credit utilisation raised your risk" is a statement about the score, which is what the law asks for.
- Categorical features (purpose, housing) are ordinal-coded and unconstrained; a production system would use native categoricals.
