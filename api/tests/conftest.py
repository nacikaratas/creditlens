from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from testcontainers.postgres import PostgresContainer

from creditlens.infrastructure import training
from creditlens.infrastructure.credit_model import CANDIDATE_RECIPE, CHAMPION_RECIPE
from creditlens.infrastructure.migrate import migrate
from creditlens.infrastructure.pg import PgStore

# Ryuk (the reaper sidecar) cannot publish its port on some Docker Desktop setups; fixtures stop their own containers.
os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")

SMALL_ROWS = 8_000


@pytest.fixture(scope="session")
def trained() -> list[training.Trained]:
    """Real models from the real pipeline on a smaller synthetic book (a couple of seconds)."""
    return [training.build(r, rows=SMALL_ROWS) for r in (CHAMPION_RECIPE, CANDIDATE_RECIPE)]


@pytest.fixture(scope="session")
def artifacts(trained: list[training.Trained], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("models")
    for t in trained:
        training.save(t, out)
    return out


@pytest.fixture(scope="session")
def dsn() -> Iterator[str]:
    with PostgresContainer("postgres:16-alpine", username="postgres", password="postgres", dbname="creditlens") as pg:
        url = pg.get_connection_url().replace("postgresql+psycopg2://", "postgresql://")
        migrate(url)
        yield url


@pytest.fixture(autouse=True)
def _clean_db(request: pytest.FixtureRequest) -> None:
    if "dsn" not in request.fixturenames:
        return
    url: str = request.getfixturevalue("dsn")
    with psycopg.connect(url, autocommit=True) as conn:
        # triggers forbid DELETE row by row; TRUNCATE is a statement-level reset used only by the test harness
        conn.execute(
            "TRUNCATE shadow_scores, adverse_notices, decisions, audit_attributes, applications, model_versions RESTART IDENTITY CASCADE"
        )


@pytest.fixture
def store(dsn: str) -> Iterator[PgStore]:
    s = PgStore(dsn)
    yield s
    s.close()


@pytest.fixture
def seeded(store: PgStore, artifacts: Path) -> PgStore:
    """Registry with the trained champion and the candidate as shadow."""
    assert store.bootstrap(training.load_all(artifacts))
    return store
