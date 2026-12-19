import hashlib

import pandas as pd
from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.models import AuditLog
from app.workflows import runtime

from tests.helpers import approve_plans


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_pipeline_pauses_survives_restart_and_completes(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    original = next(p for p in get_settings().storage_root.rglob("original.csv") if dataset_id in str(p))
    original_hash = _sha(original)

    started = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers())
    assert started.status_code == 201
    run = started.json()
    assert run["status"] == "awaiting_approval"
    assert {c["column"] for c in run["interrupt"]["columns"]} >= {"PassengerId", "Age", "Sex"}

    # --- "Server restart": close the graph and checkpointer pool, build new ones ---
    runtime.shutdown()

    unknown = client.post(f"/api/v1/workflows/{run['id']}/resume",
                          json={"selected_columns_to_remove": ["NotAColumn"]}, headers=alice.headers())
    assert unknown.status_code == 400

    resumed = client.post(f"/api/v1/workflows/{run['id']}/resume",
                          json={"selected_columns_to_remove": ["PassengerId"]}, headers=alice.headers())
    assert resumed.status_code == 200, resumed.text
    done = approve_plans(client, alice, resumed.json())
    assert done["status"] == "completed", done["error"]
    assert done["type"] == "ml_workflow" and done["modality"] == "tabular"
    assert done["review"]["columns_to_remove"] == ["PassengerId"]
    assert done["artifacts"] == ["cleaned", "encoded", "scaled"]
    assert "path" not in str(done["stages"]) and "_file_path" not in str(done)  # server paths never leak

    scaled = client.get(f"/api/v1/workflows/{run['id']}/artifacts/scaled", headers=alice.headers())
    assert scaled.status_code == 200
    df = pd.read_csv(pd.io.common.StringIO(scaled.text))
    assert "PassengerId" not in df.columns
    assert {"Sex_female", "Sex_male"} <= set(df.columns)
    assert df["Age"].isna().sum() == 0

    # Cannot be approved twice
    again = client.post(f"/api/v1/workflows/{run['id']}/resume",
                        json={"selected_columns_to_remove": []}, headers=alice.headers())
    assert again.status_code == 409

    # The original file never changed
    assert _sha(original) == original_hash

    listed = client.get(f"/api/v1/workflows?dataset_id={dataset_id}", headers=alice.headers()).json()
    assert listed["total"] == 1 and listed["items"][0]["status"] == "completed"

    with get_sessionmaker()() as db:
        actions = set(db.scalars(select(AuditLog.action).where(AuditLog.resource_id == run["id"])).all())
        decided = db.scalars(select(AuditLog.action).where(AuditLog.action == "approval.approved",
                                                           AuditLog.details["workflow_id"].astext == run["id"])).all()
    assert "workflow.start" in actions
    assert len(decided) == 5  # review + cleaning + encoding + scaling + training


def test_failed_node_marks_workflow_failed(client, register, monkeypatch):
    import dataclasses

    import app.agents.tabular.graph as tabular_graph

    def boom(state):
        raise RuntimeError("quality report unavailable")

    broken = dataclasses.replace(tabular_graph.SPECS["data_quality"], analyze=boom)
    monkeypatch.setitem(tabular_graph.SPECS, "data_quality", broken)

    alice = register()
    dataset_id = alice.upload().json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers()).json()
    assert run["status"] == "failed"
    assert "quality report unavailable" in run["error"]
    failed = [r for r in run["agent_runs"] if r["status"] == "failed"]
    assert [r["agent"] for r in failed] == ["data_quality"]


def test_llm_outage_uses_recorded_fallbacks(client, register):
    """No LLM (the default in tests): the workflow still completes and says so honestly."""
    alice = register()
    dataset_id = alice.upload().json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers()).json()
    done = approve_plans(client, alice, client.post(f"/api/v1/workflows/{run['id']}/resume",
                                                    json={"selected_columns_to_remove": []},
                                                    headers=alice.headers()).json())
    assert done["status"] == "completed", done["error"]

    runs = {r["agent"]: r for r in done["agent_runs"]}
    for agent in ("data_profiler", "column_roles", "missing_values", "outliers", "encoding", "scaling"):
        assert runs[agent]["source"] == "fallback", agent
        assert "LLM disabled" in runs[agent]["fallback_reason"]
    for step in ("modality_router", "data_quality", "data_cleaning", "cleaning_executor", "final_report"):
        assert runs[step]["source"] == "rules", step
    assert done["report"]["fallback_agents"] and done["report"]["llm_agents"] == []
