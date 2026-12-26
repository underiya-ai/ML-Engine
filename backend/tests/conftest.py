"""
Test setup.
- A separate test database (TEST_DATABASE_URL): schema reset + Alembic migrations once per session.
- Deterministic fakes replace the LLM planner nodes (no API calls, no cost).
"""

import io
import os
import tempfile
import uuid
from pathlib import Path

import pytest

os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://postgres@127.0.0.1:54329/aml_test"
)
os.environ["SECRET_KEY"] = "test-secret-key-that-is-long-enough-1234567890"
# Short root: model files sit deep in the tree and Windows paths stop at 260 characters
_short_temp = min((d for d in (Path.home() / "AppData" / "Local" / "Temp", Path(tempfile.gettempdir())) if d.is_dir()),
                  key=lambda d: len(str(d)))
os.environ["STORAGE_ROOT"] = tempfile.mkdtemp(prefix="aml-", dir=_short_temp)
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["TRAINING_BUDGET_CAP_SECONDS"] = "3"  # training tests stay fast
os.environ["RUN_JOBS_INLINE"] = "true"  # jobs run inside the request; worker tests switch it off
os.environ["SIGNUP_MODE"] = "open"   # Phase 9 tests switch it to approval / closed
os.environ["MALWARE_SCAN"] = "off"   # Phase 9 tests use a fake scanner

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.db.session import get_engine  # noqa: E402

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def database():
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    command.upgrade(cfg, "head")
    yield


# ---------------------------------------------------------------------------
# Fake LLM planners
# ---------------------------------------------------------------------------

def fake_summary(state):
    profile = state["profile_state"]
    return {"summary_state": {
        "dataset_summary": f"{profile['rows']} rows, {profile['columns']} columns",
        "data_quality_summary": "ok", "numerical_features_summary": "n", "categorical_features_summary": "c",
        "missing_value_insights": [], "outlier_insights": [], "distribution_insights": [],
        "correlation_insights": [], "important_findings": [], "cleaning_recommendations": [],
    }}


def fake_column_identifier(state):
    profile = state["profile_state"]
    columns = []
    for name in profile["column_names"]:
        if name.lower().endswith("id"):
            role = "identifier"
        elif name in profile["numerical_columns"]:
            role = "numerical_feature"
        else:
            role = "categorical_feature"
        columns.append({"column": name, "role": role, "confidence": "high", "reason": "test"})
    return {"column_identifier_state": {"columns": columns, "important_warnings": [], "summary": "test roles"}}


def fake_cleaning_plan(state):
    profile = state["profile_state"]
    removed = state.get("selected_columns_to_remove") or []
    actions = [{"column": c, "action": "drop_column", "reason": "user", "method": None, "value": None} for c in removed]
    for column, missing in profile["missing_values"].items():
        if missing and column not in removed:
            method = "median" if column in profile["numerical_columns"] else "mode"
            actions.append({"column": column, "action": "fill_missing", "reason": "missing", "method": method,
                            "value": None})
    return {"cleaning_plan": {"actions": actions, "important_warnings": [], "summary": "test cleaning"}}


def _roles(state, role):
    removed = set(state.get("selected_columns_to_remove") or [])
    return [c["column"] for c in state["column_identifier_state"]["columns"]
            if c["role"] == role and c["column"] not in removed]


def fake_categorical_plan(state):
    actions = [{"column": c, "method": "one_hot", "reason": "test"} for c in _roles(state, "categorical_feature")]
    return {"categorical_encoding_plan": {"actions": actions, "summary": "test encoding", "warnings": []}}


def fake_scaling_plan(state):
    actions = [{"column": c, "method": "standard", "reason": "test"} for c in _roles(state, "numerical_feature")]
    return {"scaling_plan": {"actions": actions, "summary": "test scaling", "warnings": []}}


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    import app.agents.summary_agent as summary_module
    import app.workflows.tabular_prep as graph_module
    from app.workflows import runtime

    monkeypatch.setattr(graph_module, "summary_agent", fake_summary)
    monkeypatch.setattr(graph_module, "column_identifier_node", fake_column_identifier)
    monkeypatch.setattr(graph_module, "cleaning_plan_agent", fake_cleaning_plan)
    monkeypatch.setattr(graph_module, "categorical_handle_plan_node", fake_categorical_plan)
    monkeypatch.setattr(graph_module, "scaled_plan_node", fake_scaling_plan)
    monkeypatch.setattr(summary_module, "summary_agent", fake_summary)

    # Phase 3 agents call llm.complete_json: by default it is "not configured", so every agent
    # uses its deterministic fallback. Tests that need LLM answers install a FakeLLM.
    from app.core import llm

    def no_llm(prompt, model_cls, preferred="groq", sleep=None):
        raise llm.LLMNotConfigured("LLM disabled in tests")

    monkeypatch.setattr(llm, "complete_json", no_llm)

    runtime.shutdown()  # rebuild the graph with the fakes
    yield
    runtime.shutdown()


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


CSV = (
    "PassengerId,Age,Fare,Sex,Embarked,Survived\n"
    "1,22,7.25,male,S,0\n"
    "2,38,71.28,female,C,1\n"
    "3,,7.92,female,S,1\n"
    "4,35,53.1,female,,1\n"
    "5,35,8.05,male,S,0\n"
    "6,,8.46,male,Q,0\n"
    "7,54,51.86,male,S,0\n"
    "8,2,21.07,male,S,0\n"
)


class Account:
    def __init__(self, client: TestClient, token: str, user: dict):
        self.client = client
        self.token = token
        self.user = user
        me = client.get("/api/v1/auth/me", headers=self.headers()).json()
        self.org_id = me["memberships"][0]["organization_id"]

    def headers(self, org_id: str | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.token}"}
        if org_id:
            headers["X-Organization-ID"] = org_id
        return headers

    def upload(self, content: str = CSV, name: str = "titanic.csv", org_id: str | None = None):
        return self.client.post(
            "/api/v1/datasets/upload",
            headers=self.headers(org_id),
            files={"file": (name, io.BytesIO(content.encode()), "text/csv")},
        )


@pytest.fixture
def register(client):
    def _register(email: str | None = None, password: str = "correct-horse-42", name: str = "Test User") -> Account:
        email = email or f"user-{uuid.uuid4().hex[:8]}@example.com"
        response = client.post("/api/v1/auth/register", json={"email": email, "password": password, "full_name": name})
        assert response.status_code == 201, response.text
        body = response.json()
        return Account(client, body["access_token"], body["user"])

    return _register
