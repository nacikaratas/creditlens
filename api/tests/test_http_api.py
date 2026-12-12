from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from creditlens.composition import Container, build
from creditlens.config import Settings
from creditlens.interface.api import create_app

pytestmark = pytest.mark.integration

GOOD: dict[str, Any] = {
    "annual_income": 90000, "employment_years": 9, "credit_history_years": 14, "debt_to_income": 0.15,
    "credit_utilization": 0.15, "delinquencies_2y": 0, "recent_inquiries_6m": 0, "open_accounts": 6,
    "loan_amount": 8000, "loan_term_months": 36, "loan_purpose": "home_improvement", "home_ownership": "own",
}  # fmt: skip
RISKY: dict[str, Any] = {
    **GOOD, "annual_income": 22000, "employment_years": 0.8, "credit_history_years": 1.5, "debt_to_income": 0.62,
    "credit_utilization": 0.92, "delinquencies_2y": 3, "recent_inquiries_6m": 5, "open_accounts": 2,
    "loan_amount": 25000, "loan_term_months": 60, "loan_purpose": "business", "home_ownership": "rent",
}  # fmt: skip


@pytest.fixture
def client(dsn: str, artifacts: Path) -> Iterator[TestClient]:
    settings = Settings(database_url=dsn, model_path=artifacts, registry_ttl_seconds=0)
    container: Container = build(settings)
    with TestClient(create_app(container)) as c:
        yield c
    container.close()


def test_health_and_docs(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    spec = client.get("/openapi.json").json()
    assert "/v1/applications" in spec["paths"] and "/v1/models/{version}/promote" in spec["paths"]


def test_approval_and_decline_responses(client: TestClient) -> None:
    ok = client.post("/v1/applications", json=GOOD)
    assert ok.status_code == 201
    body = ok.json()
    assert body["outcome"] == "approve" and body["notice"] is None and body["reasons"] == []
    assert 300 <= body["score"] <= 850 and body["contributions"][0]["feature"]
    bad = client.post("/v1/applications", json=RISKY).json()
    assert bad["outcome"] == "decline" and bad["score"] < body["score"]
    assert 1 <= len(bad["reasons"]) <= 4 and bad["notice"]["text"] and bad["notice"]["source"] == "template"
    assert len(bad["shadows"]) == 1
    # contributions are sorted by absolute impact
    impacts = [abs(c["log_odds"]) for c in bad["contributions"]]
    assert impacts == sorted(impacts, reverse=True)


def test_replaying_an_external_ref_returns_the_first_decision(client: TestClient) -> None:
    first = client.post("/v1/applications", json={**GOOD, "external_ref": "abc"})
    second = client.post("/v1/applications", json={**RISKY, "external_ref": "abc"})
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["id"] == second.json()["id"] and second.json()["outcome"] == "approve"


def test_preview_does_not_store_and_offers_recourse(client: TestClient) -> None:
    moderate = {**GOOD, "annual_income": 45000, "debt_to_income": 0.5, "credit_utilization": 0.85, "loan_amount": 24000,
                "recent_inquiries_6m": 2, "credit_history_years": 5, "employment_years": 3}  # fmt: skip
    out = client.post("/v1/preview", json=moderate).json()
    assert out["outcome"] == "decline" and out["recourse"] and out["reasons"]
    fixed = {**moderate}
    for c in out["recourse"][0]["changes"]:
        fixed[c["feature"]] = c["to"]
    assert client.post("/v1/preview", json=fixed).json()["outcome"] == "approve"
    assert client.get("/v1/applications").json() == []


@pytest.mark.parametrize(
    "patch",
    [
        {"annual_income": -1},
        {"loan_term_months": 30},
        {"loan_purpose": "yacht"},
        {"credit_utilization": 5},
        {"audit_age": 12},
    ],
)
def test_invalid_input_is_a_422(client: TestClient, patch: dict[str, Any]) -> None:
    assert client.post("/v1/applications", json={**GOOD, **patch}).status_code == 422


def test_unknown_resources_are_404(client: TestClient) -> None:
    assert client.get("/v1/applications/12345").status_code == 404
    assert client.post("/v1/models/ghost/promote").status_code == 404
    assert client.get("/v1/models/ghost/card").status_code == 404


def test_listing_filters_and_detail(client: TestClient) -> None:
    a = client.post("/v1/applications", json=GOOD).json()["id"]
    client.post("/v1/applications", json=RISKY)
    declined = client.get("/v1/applications", params={"outcome": "decline"}).json()
    assert [d["outcome"] for d in declined] == ["decline"]
    assert client.get(f"/v1/applications/{a}").json()["applicant"]["annual_income"] == 90000
    assert client.get("/v1/applications", params={"limit": 0}).status_code == 422


def test_promotion_switches_the_model_used_for_new_decisions(client: TestClient) -> None:
    before = client.post("/v1/applications", json=GOOD).json()
    shadow = before["shadows"][0]["model_version"]
    promoted = client.post(f"/v1/models/{shadow}/promote").json()
    assert promoted == {"champion": shadow, "previous_champion": before["model_version"]}
    after = client.post("/v1/applications", json=GOOD).json()
    assert after["model_version"] == shadow and after["shadows"][0]["model_version"] == before["model_version"]
    models = {m["version"]: m["status"] for m in client.get("/v1/models").json()}
    assert models[shadow] == "champion" and models[before["model_version"]] == "shadow"
    assert client.get("/v1/model-card").json()["version"] == shadow
    assert client.post(f"/v1/models/{shadow}/status", json={"status": "retired"}).status_code == 409


def test_simulation_feeds_shadow_and_fairness_reports(client: TestClient) -> None:
    out = client.post("/v1/simulate", json={"count": 150, "seed": 5}).json()
    assert out["decided"] == 150 and out["approved"] + out["declined"] == 150 and out["approved"] > 0 < out["declined"]
    assert client.post("/v1/simulate", json={"count": 150, "seed": 5}).json()["decided"] == 150  # replay: idempotent
    assert client.get("/v1/stats").json()["total"] == 150
    shadow = client.get("/v1/shadow").json()
    assert shadow[0]["n"] == 150 and 0.5 < shadow[0]["agreement"] <= 1
    fairness = client.get("/v1/fairness/live").json()
    assert {r["attribute"] for r in fairness} == {"gender", "age_band"}
    assert sum(r["n"] for r in fairness if r["attribute"] == "gender") == 150
    assert client.post("/v1/simulate", json={"count": 99999}).status_code == 422


def test_model_card_endpoint(client: TestClient) -> None:
    card = client.get("/v1/model-card").json()
    assert card["status"] == "champion" and card["metrics"]["roc_auc"] > 0.68 and card["fairness"]["gender"]
