from __future__ import annotations

from typing import Annotated, Any, Literal, cast

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from creditlens.application.errors import Conflict, NoChampion, NotFound
from creditlens.composition import Container
from creditlens.domain.applicant import (
    ALLOWED_TERMS,
    Applicant,
    AuditProfile,
    Gender,
    HomeOwnership,
    InvalidApplication,
    Purpose,
)
from creditlens.domain.generator import generate, row_to_applicant

MAX_SIMULATION = 2000


class ApplicantIn(BaseModel):
    annual_income: float = Field(gt=0, le=10_000_000, examples=[48000])
    employment_years: float = Field(ge=0, le=60, examples=[4.5])
    credit_history_years: float = Field(ge=0, le=80, examples=[7])
    debt_to_income: float = Field(ge=0, le=3, examples=[0.32])
    credit_utilization: float = Field(ge=0, le=1.5, examples=[0.45])
    delinquencies_2y: int = Field(ge=0, le=50, examples=[0])
    recent_inquiries_6m: int = Field(ge=0, le=50, examples=[1])
    open_accounts: int = Field(ge=0, le=100, examples=[6])
    loan_amount: float = Field(gt=0, le=10_000_000, examples=[12000])
    loan_term_months: Literal[12, 24, 36, 48, 60, 72] = 36
    loan_purpose: Purpose
    home_ownership: HomeOwnership

    def to_domain(self) -> Applicant:
        return Applicant(**self.model_dump(include=set(ApplicantIn.model_fields)))


class ApplicationIn(ApplicantIn):
    external_ref: str | None = Field(
        default=None, max_length=64, description="idempotency key: replays return the first decision"
    )
    audit_gender: Gender | None = Field(
        default=None, description="for fairness reporting only; never used by the model"
    )
    audit_age: int | None = Field(
        default=None, ge=18, le=100, description="for fairness reporting only; never used by the model"
    )

    def audit(self) -> AuditProfile | None:
        if self.audit_gender is None or self.audit_age is None:
            return None
        return AuditProfile(self.audit_gender, self.audit_age)


class PreviewIn(ApplicantIn):
    pass


class SimulateIn(BaseModel):
    count: int = Field(default=200, ge=1, le=MAX_SIMULATION)
    seed: int = Field(default=2026, description="same seed = same applicants")


class StatusIn(BaseModel):
    status: Literal["candidate", "shadow", "retired"]


def _contribs(row: dict[str, Any]) -> list[dict[str, Any]]:
    items = sorted(row["contributions"].items(), key=lambda kv: -abs(kv[1]))
    return [{"feature": k, "log_odds": round(v, 4)} for k, v in items]


def decision_out(row: dict[str, Any]) -> dict[str, Any]:
    applicant = {
        k: row[k]
        for k in (
            "annual_income", "employment_years", "credit_history_years", "debt_to_income", "credit_utilization",
            "delinquencies_2y", "recent_inquiries_6m", "open_accounts", "loan_amount", "loan_term_months",
            "loan_purpose", "home_ownership",
        )
    }  # fmt: skip
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "external_ref": row["external_ref"],
        "outcome": row["outcome"],
        "pd": row["pd"],
        "score": row["score"],
        "cutoff_pd": row["cutoff_pd"],
        "model_version": row["model_version"],
        "base_log_odds": row["base_log_odds"],
        "contributions": _contribs(row),
        "reasons": row["reasons"],
        "notice": None
        if row["notice"] is None
        else {"text": row["notice"], "source": row["notice_source"], "recourse": row["recourse"]},
        "shadows": row.get("shadows", []),
        "applicant": applicant,
    }


def create_app(container: Container) -> FastAPI:
    app = FastAPI(
        title="creditlens",
        version="1.0.0",
        description="Explainable credit scoring: LightGBM + TreeSHAP reason codes, fairness audit, model registry with shadow scoring.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=container.settings.cors_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    service, store = container.service, container.store

    @app.exception_handler(InvalidApplication)
    async def _invalid(_: Request, exc: InvalidApplication) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(NotFound)
    async def _not_found(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"not found: {exc}"})

    @app.exception_handler(Conflict)
    async def _conflict(_: Request, exc: Conflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(NoChampion)
    async def _no_champion(_: Request, exc: NoChampion) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/applications", status_code=201, tags=["decisions"])
    def apply(body: ApplicationIn) -> JSONResponse:
        decision_id, _, created = service.decide(body.to_domain(), body.audit(), body.external_ref)
        out = decision_out(store.get_decision(decision_id))
        return JSONResponse(status_code=201 if created else 200, content=_jsonable(out))

    @app.post("/v1/preview", tags=["decisions"], summary="What-if: score without storing anything")
    def preview(body: PreviewIn) -> dict[str, Any]:
        scored, recourse = service.preview(body.to_domain())
        return {
            "model_version": scored.version,
            "outcome": scored.outcome,
            "pd": scored.pd,
            "score": scored.score,
            "cutoff_pd": scored.cutoff_pd,
            "base_log_odds": scored.base_log_odds,
            "contributions": [
                {"feature": k, "log_odds": round(v, 4)}
                for k, v in sorted(scored.contributions.items(), key=lambda kv: -abs(kv[1]))
            ],
            "reasons": [{"feature": r.feature, "text": r.text, "contribution": r.contribution} for r in scored.reasons],
            "recourse": [
                {
                    "changes": [{"feature": c.feature, "from": c.from_value, "to": c.to_value} for c in r.changes],
                    "resulting_pd": r.resulting_pd,
                }
                for r in recourse
            ],
        }

    @app.get("/v1/applications", tags=["decisions"])
    def list_applications(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        outcome: Literal["approve", "decline"] | None = None,
    ) -> list[dict[str, Any]]:
        return [_jsonable(decision_out(r)) for r in store.list_decisions(limit=limit, outcome=outcome)]

    @app.get("/v1/applications/{decision_id}", tags=["decisions"])
    def get_application(decision_id: int) -> dict[str, Any]:
        return _jsonable(decision_out(store.get_decision(decision_id)))

    @app.get("/v1/models", tags=["registry"])
    def models() -> list[dict[str, Any]]:
        return [_jsonable(m) for m in store.list_models()]

    @app.post("/v1/models/{version}/promote", tags=["registry"], summary="Make this version the champion")
    def promote(version: str) -> dict[str, Any]:
        previous = store.promote(version)
        container.provider.invalidate()
        return {"champion": version, "previous_champion": previous}

    @app.post("/v1/models/{version}/status", tags=["registry"])
    def set_status(version: str, body: StatusIn) -> dict[str, str]:
        store.set_status(version, body.status)
        container.provider.invalidate()
        return {"version": version, "status": body.status}

    @app.get("/v1/models/{version}/card", tags=["registry"])
    def card(version: str) -> dict[str, Any]:
        return store.model_card(version)

    @app.get("/v1/model-card", tags=["registry"], summary="Model card of the current champion")
    def champion_card() -> dict[str, Any]:
        return store.model_card(None)

    @app.get("/v1/shadow", tags=["monitoring"], summary="Shadow models vs the champion on the same applications")
    def shadow(version: str | None = None) -> list[dict[str, Any]]:
        return store.shadow_comparison(version)

    @app.get("/v1/fairness/live", tags=["monitoring"], summary="Approval parity of the decisions actually made")
    def fairness_live() -> list[dict[str, Any]]:
        return store.live_fairness()

    @app.get("/v1/stats", tags=["monitoring"])
    def stats() -> dict[str, Any]:
        return store.stats()

    @app.post("/v1/simulate", tags=["demo"], summary="Decide a batch of synthetic applicants")
    def simulate(body: SimulateIn) -> dict[str, Any]:
        ds = generate(body.count, body.seed)
        approved = declined = 0
        for i in range(len(ds)):
            applicant = row_to_applicant(np.asarray(ds.x[i]))
            audit = AuditProfile(Gender(ds.gender[i]), int(ds.age[i]))
            _, record, _ = service.decide(applicant, audit, f"sim-{body.seed}-{i}")
            approved += record.outcome == "approve"
            declined += record.outcome == "decline"
        return {"decided": body.count, "approved": approved, "declined": declined}

    @app.get("/v1/options", tags=["meta"])
    def options() -> dict[str, Any]:
        return {
            "loan_term_months": list(ALLOWED_TERMS),
            "loan_purpose": [p.value for p in Purpose],
            "home_ownership": [h.value for h in HomeOwnership],
        }

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return app


def _jsonable(value: dict[str, Any]) -> dict[str, Any]:
    """datetimes and Decimals out of psycopg rows -> JSON-safe."""
    return cast(dict[str, Any], jsonable_encoder(value))
