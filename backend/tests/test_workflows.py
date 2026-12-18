import hashlib

import pandas as pd
from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.models import AuditLog
from app.workflows import runtime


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
    done = resumed.json()
    assert done["status"] == "completed", done["error"]
    assert done["selected_columns_to_remove"] == ["PassengerId"]
    assert done["artifacts"] == ["cleaned", "encoded", "scaled"]
    assert "cleaned_file_path" not in done["cleaning_state"]  # server paths never leak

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
    assert {"workflow.start", "workflow.approve"} <= actions


def test_failed_node_marks_workflow_failed(client, register, monkeypatch):
    import app.workflows.tabular_prep as graph_module

    def boom(state):
        raise RuntimeError("LLM provider down")

    monkeypatch.setattr(graph_module, "summary_agent", boom)
    runtime.shutdown()

    alice = register()
    dataset_id = alice.upload().json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers()).json()
    assert run["status"] == "failed"
    assert "LLM provider down" in run["error"]
