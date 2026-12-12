# ADR 0003: Protected attributes are kept out of the model and out of the scoring tables, but still audited

Status: accepted

## Context
"Fairness through unawareness" (just drop gender and age) does not work when other features are proxies for them. But collecting protected
attributes to *measure* fairness while also feeding them to the model is worse. We need to measure disparity without enabling it.

## Decision
* `gender` and `age` are **not in `FEATURE_NAMES`** (asserted in a test) and not in the `applications` table the serving path reads.
  They live in `audit_attributes`, a separate table written alongside the decision. A reporting role could be granted that table alone.
* `age_band` is a **generated column** (`GENERATED ALWAYS AS ... STORED`), so every report buckets identically.
* Fairness is measured twice with the same definitions (`domain/fairness.py`): on the held-out test set when the model is trained (stored in the model
  card) and on **live decisions** via SQL (`/v1/fairness/live`). Metrics: approval rate, disparate-impact ratio (four-fifths rule), equal-opportunity
  gap, false-approval gap, calibration ratio per group. Groups under 100 applicants are never flagged (too noisy).
* The synthetic data deliberately contains proxies (lower income for women, shorter histories for the young) and no direct effect of gender or age on default.

## Result (champion, held-out test set)
| attribute | group | approval | disparate impact |
|---|---|---|---|
| gender | female / male | 71.9% / 76.2% | 0.94 (ok) |
| age band | 18-29 | 58.5% | **0.72, below the four-fifths line** |

The audit finds exactly what the generator planted: removing the attribute does not remove the disparity.

## Consequences
+ The report is evidence, not a verdict. A flagged group triggers a review of *business necessity* and *less discriminatory alternatives*;
  the code intentionally does not auto-"fix" it (post-hoc group thresholds would themselves be disparate treatment).
- Collecting age and gender is itself regulated (ECOA restricts it for most lending). In a real deployment these fields come from a
  separately governed source (e.g. testing/monitoring sample or inferred proxies such as BISG), not the application form.
