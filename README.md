# creditlens

[![CI](https://github.com/nacikaratas/creditlens/actions/workflows/ci.yml/badge.svg)](https://github.com/nacikaratas/creditlens/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-TreeSHAP-2E8B57)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A credit-scoring service that can answer "why?": every decision ships with SHAP-based principal reasons, an adverse-action notice, a "what would change this" recourse, a fairness audit, and a model registry where challengers run in shadow before they are allowed to decide.**

> Part of the *Ledgerline* series (day 12 of 15): the risk side of a fictional company's finance and ERP backend. The loan book is **synthetic**; no real customer data is used anywhere.

| Live explanation of a decline | Fairness audit |
|---|---|
| ![apply](docs/screenshots/01-apply-decline-shap-recourse.png) | ![fairness](docs/screenshots/06-fairness-audit.png) |

More: [stored decision + adverse action notice](docs/screenshots/02-adverse-action-notice.png) · [approval](docs/screenshots/03-apply-approved.png) · [decisions](docs/screenshots/04-decisions.png) · [registry and shadow comparison](docs/screenshots/05-model-registry-shadow.png) · [model card](docs/screenshots/07-model-card.png) · [Swagger UI](docs/screenshots/08-swagger-ui.png)

## What it does

* **Scores** a loan application: probability of default (PD) from a LightGBM model, mapped to a familiar 300-850 score (+50 points doubles the good:bad odds).
* **Decides** with an economic rule, not a magic number: approve when expected profit is positive, `PD <= gain / (gain + loss)` (here 1/7 = 14.3%).
* **Explains** with exact **TreeSHAP**: the features that pushed risk up become the (at most four) *principal reasons*, as ECOA / Regulation B requires. `base + sum(SHAP) = logit(PD)` is asserted in a test.
* **Writes the adverse-action notice**: deterministic template by default; any OpenAI-compatible LLM (Gemini, Groq, Ollama) can phrase it instead, but its output is **validated** (no protected-attribute talk, no numbers that are not in the facts, every reason present) and falls back to the template otherwise.
* **Recourse**: a counterfactual search over *actionable* features only (loan amount, utilisation, debt burden) returns the smallest change that flips the decision, e.g. "loan 24,000 → 10,880 + utilisation 0.85 → 0.33 + DTI 0.50 → 0.23".
* **Fairness audit**: approval rate, disparate-impact ratio (four-fifths rule), equal-opportunity gap, false-approval gap and calibration per group, for the held-out test set *and* for live decisions. Gender and age are never model inputs, and the audit shows why that alone is not enough.
* **Model registry with shadow scoring**: the database guarantees exactly one champion. Challengers score every application too (hidden from the applicant); a SQL report compares them with the champion on the same applications. Promotion is atomic, and the old champion keeps shadow-scoring as a rollback candidate.
* **Monotone constraints**: income, tenure and history can never *raise* risk; debt, utilisation, delinquencies, inquiries and loan-to-income can never *lower* it. Tested by sweeping every constrained feature.
* **Model card** per version: metrics (AUC, KS, Gini, Brier, calibration deciles), policy economics, fairness, feature importance, limitations.
* **Immutable audit trail**: decisions, notices and shadow scores are append-only (database triggers); a decline without 1-4 reasons cannot be stored.

## Architecture

```mermaid
flowchart LR
    UI[Next.js console] -->|REST| API[FastAPI interface]
    API --> UC[DecisionService<br/>use case]
    UC --> DOM[domain<br/>scorecard, reasons, recourse, fairness]
    UC -->|port| MP[ModelProvider]
    UC -->|port| REPO[DecisionRepository]
    UC -->|port| NW[NoticeWriter]
    MP --> PG[(PostgreSQL 16)]
    REPO --> PG
    NW --> TPL[Template writer]
    NW --> LLM[OpenAI-compatible LLM<br/>validated, template fallback]
    PG --- REG[model_versions<br/>one champion by index]
    PG --- DEC[decisions, notices, shadow_scores<br/>append-only]
    PG --- AUD[audit_attributes<br/>gender, age: never scored]
    TRAIN[train CLI<br/>synthetic book, LightGBM, model card] -->|bootstrap| REG
```

Layers: `domain` (pure Python: no framework, no I/O) → `application` (use case + ports) → `infrastructure` (LightGBM, PostgreSQL, notice writers) → `interface` (HTTP). `composition.py` is the only place that knows every concrete class.

## Tech stack

Python 3.11 · FastAPI · pydantic v2 · LightGBM (monotone constraints, TreeSHAP) · scikit-learn metrics · PostgreSQL 16 (psycopg 3, plain SQL migrations) · Next.js 15 / React 19 · Docker Compose · GitHub Actions · pytest + Testcontainers · ruff + `mypy --strict`.

## Quick start

```powershell
docker compose up --build
```

* Console: http://localhost:3004 · API docs: http://localhost:8000/docs
* The API image trains both models at build time (a few seconds), so the stack is self-contained. On first start the first model becomes champion and the other a shadow.
* Click **Simulate 300 applicants** on the *Models & shadow* tab to fill the monitoring screens.

Without Docker for the API: `cd api && pip install -r requirements-dev.txt && python -m creditlens train --out models`, then `DATABASE_URL=postgresql://... python -m creditlens serve`.

### Optional: let an LLM phrase the notices

```powershell
$env:NOTICE_WRITER="openai"; $env:LLM_API_KEY="<key>"; $env:LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"; docker compose up -d api
```

Gemini (free tier), Groq and a local Ollama (`http://host.docker.internal:11434/v1`) all speak this API. No key is ever committed; without one the template is used.

## API examples

```bash
# Decide (idempotent on external_ref; audit fields are for fairness reporting only)
curl -s localhost:8000/v1/applications -H 'content-type: application/json' -d '{
  "annual_income": 45000, "employment_years": 3, "credit_history_years": 5, "debt_to_income": 0.5,
  "credit_utilization": 0.85, "delinquencies_2y": 0, "recent_inquiries_6m": 2, "open_accounts": 5,
  "loan_amount": 24000, "loan_term_months": 48, "loan_purpose": "debt_consolidation", "home_ownership": "rent",
  "external_ref": "app-1001", "audit_gender": "female", "audit_age": 34 }'
# -> outcome, score, pd, contributions (SHAP), reasons, notice {text, source, recourse}, shadows[...]

# What-if, nothing stored
curl -s localhost:8000/v1/preview -H 'content-type: application/json' -d '{ ...same fields... }'

# Registry and monitoring
curl -s localhost:8000/v1/models
curl -s -X POST localhost:8000/v1/models/<version>/promote
curl -s localhost:8000/v1/shadow
curl -s localhost:8000/v1/fairness/live
curl -s localhost:8000/v1/model-card
```

## Results (synthetic loan book, held-out 20% test split, 8,000 applicants)

| | champion `monotone` | challenger `flexible` |
|---|---|---|
| ROC AUC / KS | 0.737 / 0.366 | 0.731 / 0.369 |
| Brier | 0.0951 | 0.0957 |
| Approval rate at PD <= 14.3% | 74.0% | 75.2% |
| Default rate of approved (all applicants: 12.0%) | 7.1% | 7.3% |
| Profit / application (approve-all: 0.160) | 0.370 | 0.366 |

Calibration by decile stays within about 3 points of observed. In shadow on 1,500 simulated applicants the challenger agrees with the champion on
93.5% of decisions (45 newly declined, 52 newly approved, p95 |ΔPD| = 5.9 points): evidence to promote *or not* before it decides anything.
The constraints cost nothing measurable here (0.737 vs 0.731 AUC); on real data expect a small price. **These numbers describe the pipeline on synthetic data, not real credit risk.**

Fairness on the test set: women 71.9% vs men 76.2% approval (disparate impact 0.94, ok); age 18-29 at 58.5% vs 81.3% for 50+ (**0.72, below the four-fifths line**), even though age is not a model input: short credit history and tenure are proxies. The report states the gap; it does not pretend to know whether it is justified.

## Tests

```powershell
cd api
python -m venv .venv ; .venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -m "not integration"   # 53 unit tests, no Docker
.venv\Scripts\python -m pytest -m integration          # 35 tests against real PostgreSQL 16 (Testcontainers, needs Docker)
```

88 tests; domain + application coverage 100%, whole package 94%. Highlights: SHAP additivity; a monotonicity sweep per constrained feature; hand-computed fairness metrics;
LLM guardrail cases (protected attribute, invented number, missing reason, HTTP failure); every database invariant has a test that tries to break it; 12 threads promoting models
concurrently always leave exactly one champion; recourse is applied to the applicant and the champion then approves; idempotent replays; determinism of generator and training.

## Project structure

```
api/creditlens/
  domain/          applicant, scorecard, reasons, recourse, fairness, synthetic generator (pure Python)
  application/     DecisionService (use case), ports, errors
  infrastructure/  credit_model (LightGBM + TreeSHAP), training (card + audit), pg (store, registry), notices (template, LLM + guardrail), migrate
  interface/       FastAPI app
  composition.py   wiring
api/tests/         unit + Testcontainers integration tests
api/tools/         explain_report.py (EXPLAIN evidence)
db/migrations/     versioned SQL
web/               Next.js console + Playwright screenshot script
docs/              ADRs, database design, EXPLAIN output, screenshots
```

## Engineering decisions

* [ADR 0001](docs/adr/0001-monotone-gbm-with-treeshap-reason-codes.md): monotone gradient boosting with exact TreeSHAP as the reason-code engine
* [ADR 0002](docs/adr/0002-model-registry-in-postgres-with-shadow-scoring.md): model registry in PostgreSQL, challengers in shadow before promotion
* [ADR 0003](docs/adr/0003-protected-attributes-outside-the-model.md): protected attributes outside the model and the scoring tables, but audited
* [Database design](docs/database.md): ER diagram, invariants, index rationale, EXPLAIN ANALYZE

## Roadmap

* Reject inference and outcome labels fed back, so shadow comparison can also report realised default rates.
* Fairness mitigation experiments (threshold optimisation, adversarial debiasing) with the disparity/accuracy trade-off reported, never applied silently.
* Native categorical features; PSI/CSI drift monitors on live inputs; scheduled retraining job.
* Per-applicant counterfactuals with causal constraints (income cannot be changed overnight).
* Auth and per-role access to `audit_attributes`.
* Live demo: deploy guide below.

### Deploy a free demo (no account is created by this repo)
1. Database: create a free Neon project, copy its connection string.
2. API: Render or Koyeb free web service from `api/Dockerfile` (build context = repo root); set `DATABASE_URL`, `CORS_ORIGINS` to the web URL.
3. Web: Vercel project with root `web`, env `NEXT_PUBLIC_API_URL` = the API URL.

## License

MIT, see [LICENSE](LICENSE).

---

## 🇹🇷 Türkçe Özet

**creditlens**, kredi başvurularını skorlayan ve her kararı *açıklayabilen* bir servistir. LightGBM ile temerrüt olasılığı (PD) hesaplanır, 300-850 skoruna çevrilir; onay kuralı kâr/zarar ekonomisinden gelir (PD ≤ 1/7). Her karar için **TreeSHAP** ile en fazla 4 "ana ret nedeni", ret mektubu (şablon veya doğrulanmış LLM metni) ve "neyi değiştirirsen onaylanırsın" önerisi (counterfactual recourse) üretilir. Cinsiyet ve yaş modele girmez ama **adalet denetimi** ile ölçülür: yaş grubu 18-29 için onay oranı oranı 0,72 çıkar (dörtte beş kuralının altında), çünkü kısa kredi geçmişi vekil (proxy) görevi görür. PostgreSQL tarafında tek şampiyon model (kısmi unique index), değiştirilemez karar kayıtları (trigger), ret için 1-4 neden zorunluluğu (CHECK) ve **shadow scoring** ile model terfi mekanizması vardır. Veri sentetiktir. Çalıştırmak için `docker compose up --build`, arayüz `http://localhost:3004`.
