# ADR 0002: Model registry in PostgreSQL; challengers run in shadow before promotion

Status: accepted

## Context
A new model should not decide on real applicants before we know how it behaves on real traffic. We also need to answer, years later,
"which model produced decision 4711, and what did it see?" (model-risk management, SR 11-7 style).

## Decision
* Model artefacts and model cards live in the **`model_versions` table** (text of the LightGBM model + card JSON), not on a volume.
  Any replica can load any version; a rollback is a row update, not a deploy.
* **Exactly one champion** is enforced by the database: `CREATE UNIQUE INDEX one_champion ON model_versions ((true)) WHERE status = 'champion'`.
  `promote()` also takes an advisory lock so concurrent promotions serialise instead of failing; the index is the backstop if someone bypasses the code.
* Every application is scored by the champion (the decision) **and by every shadow model** (stored in `shadow_scores`, never shown to the applicant).
  After a promotion the former champion automatically becomes a shadow, so a rollback candidate keeps accumulating comparable evidence.
* `GET /v1/shadow` compares the models *on the same applications* in one SQL query: agreement, newly approved/declined, approval rate and
  PD difference (mean and p95 via `percentile_cont`).
* Decisions record `model_version`, `cutoff_pd`, the SHAP contributions and the reasons, and are **append-only** (trigger), so they stay reproducible.
* Replicas cache the registry for a few seconds (`REGISTRY_TTL_SECONDS`); a promotion is visible everywhere within that window.

## Alternatives considered
* MLflow / S3 registry: more features, but another service and another place where "which model is live?" can disagree with the database.
* Canary by traffic percentage: needs outcome labels to judge, which arrive months later in lending; shadow scoring gives an answer on day one.

## Consequences
+ Promotion is atomic and auditable; a test hammers it from 12 threads and always ends with exactly one champion and no errors.
- Scoring N shadow models multiplies inference cost by N+1 (tree-ensemble inference on one row is cheap, but it is not free); fine for a handful of challengers.
- The model text sits in a `text` column (about 0.5 MB per version): trivial for dozens of versions, wrong for hundreds.
