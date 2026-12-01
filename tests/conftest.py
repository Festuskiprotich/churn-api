import os

# Point db.py at the test database BEFORE app.db is imported.
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg2://churn:churn@localhost:5434/churn_test")
os.environ["API_KEYS"] = "test-key-1,test-key-2"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000"   # effectively off for tests

import pytest
from fastapi.testclient import TestClient

from app.db import Base, engine
from app.main import app


@pytest.fixture(scope="session", autouse=True)
def _setup_db():
    """Create tables in the test DB once per session, drop at the end."""
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def auth_headers():
    return {"X-API-Key": "test-key-1"}
