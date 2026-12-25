"""
Phase 3 orchestrator end to end (API): routing, the target flow at review, a hostile LLM
that tries to change the target, agent run history and legacy Phase 1-2 runs.
"""

import io
import uuid

import pandas as pd
import pytest
from sqlalchemy import select

from app.core import llm
from app.db.session import get_sessionmaker
from app.models import Dataset, DatasetVersion, Workflow
from app.services import versions
from app.services import workflows as workflow_service
from app.services.storage import dataset_prefix, get_storage

from tests.helpers import approve_plans


@pytest.fixture
def fake_answers(monkeypatch):
    """Fake LLM answers by output model name; models without an answer behave as 'not configured'."""
    answers: dict = {}

    def fake(prompt, model_cls, preferred="groq", sleep=None):
        if model_cls.__name__ not in answers:
            raise llm.LLMNotConfigured("no fake answer")
        return llm.LLMResult(model_cls.model_validate(answers[model_cls.__name__]), "fake", "fake-model", 1)

    monkeypatch.setattr(llm, "complete_json", fake)
    return answers


def _start(alice, client, csv=None, name="data.csv", **body):
    dataset_id = (alice.upload(csv, name=name) if csv else alice.upload()).json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, **body}, headers=alice.headers())
    return dataset_id, response


class _Done:
    """Response-like wrapper: the snapshot after the review AND every plan gate was approved."""

    def __init__(self, response, client, alice):
        self.status_code, self.text = response.status_code, response.text
        self._json = response.json()
        if response.status_code == 200:
            self._json = approve_plans(client, alice, self._json)

    def json(self):
        return self._json


def _resume(client, alice, run_id, **body):
    response = client.post(f"/api/v1/workflows/{run_id}/resume", json={"selected_columns_to_remove": [], **body},
                           headers=alice.headers())
    return _Done(response, client, alice)


# ---------------------------------------------------------------------------

def test_target_proposed_then_confirmed_or_changed(client, register):
    alice = register()
    _, started = _start(alice, client)
    run = started.json()
    assert run["status"] == "awaiting_approval" and run["current_step"] == "human_review"

    target = run["interrupt"]["target"]
    assert target["current"] == "Survived" and target["source"] == "agent"   # name-based fallback
    assert "PassengerId" not in target["allowed"]                            # identifiers cannot be targets
    assert {"column": "PassengerId", "reason": "role: identifier"} in run["interrupt"]["suggested_removals"]

    bad = _resume(client, alice, run["id"], target_column="PassengerId")
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_target"
    removed = _resume(client, alice, run["id"], selected_columns_to_remove=["Survived"])
    assert removed.status_code == 400 and removed.json()["error"]["code"] == "target_removed"

    done = _resume(client, alice, run["id"], target_column="Embarked", selected_columns_to_remove=["PassengerId"]).json()
    assert done["status"] == "completed", done["error"]
    assert done["target_column"] == "Embarked" and done["target_source"] == "user"
    assert done["review"]["problem_type"] == "classification" and done["review"]["target_changed_by_user"]
    assert done["report"]["target_column"] == "Embarked"


def test_unknown_target_at_start_is_rejected(client, register):
    alice = register()
    _, response = _start(alice, client, target_column="Nope")
    assert response.status_code == 400 and response.json()["error"]["code"] == "unknown_target"


def test_hostile_llm_cannot_touch_the_target(client, register, fake_answers):
    """The LLM tries to fill, transform, encode and scale the target: every attempt is rejected and recorded."""
    csv = ("Id,Age,Fare,Sex,Survived\n" + "".join(
        f"{i},{20 + i % 30},{2000 if i % 20 == 0 else 7 + (i * 13) % 90}.5,{'male' if i % 3 else 'female'},"
        f"{'' if i == 5 else i % 2}\n"
        for i in range(1, 61)))
    fake_answers["ColumnRoles"] = {"columns": [{"column": "Survived", "role": "identifier"}]}
    fake_answers["MissingValuePlan"] = {"actions": [{"column": "Survived", "strategy": "median"},
                                                    {"column": "Age", "strategy": "drop_rows"}]}
    fake_answers["OutlierPlan"] = {"actions": [{"column": "Survived", "treatment": "log1p"}]}
    fake_answers["EncodingPlan"] = {"actions": [{"column": "Survived", "method": "one_hot"},
                                                {"column": "Sex", "method": "one_hot"}]}
    fake_answers["ScalingPlan"] = {"actions": [{"column": "Survived", "method": "standard"},
                                               {"column": "Fare", "method": "robust"}]}

    alice = register()
    _, started = _start(alice, client, csv, target_column="Survived")
    run = started.json()
    done = _resume(client, alice, run["id"], selected_columns_to_remove=["Id"]).json()
    assert done["status"] == "completed", done["error"]

    agents = done["agents"]
    roles = {c["column"]: c["role"] for c in agents["column_roles"]["output"]["columns"]}
    assert roles["Survived"] == "target"
    for name in ("missing_values", "outliers", "encoding", "scaling"):
        assert any("target" in r["reason"] or "Survived" in str(r["item"]) for r in agents[name]["rejected"]), name
    assert {"column": "Survived", "strategy": "drop_rows"} in [
        {k: a[k] for k in ("column", "strategy")} for a in agents["missing_values"]["output"]["actions"]]

    scaled = client.get(f"/api/v1/workflows/{run['id']}/artifacts/scaled", headers=alice.headers())
    df = pd.read_csv(io.StringIO(scaled.text))
    assert len(df) == 59                                    # only the unlabelled row was dropped
    assert set(df["Survived"].unique()) == {0, 1}           # target values untouched
    assert {"Sex_female", "Sex_male"} <= set(df.columns) and "Id" not in df.columns
    assert done["report"]["llm_agents"] == ["column_roles", "encoding", "missing_values", "outliers", "scaling"]


def test_agent_runs_are_recorded_in_order(client, register):
    alice = register()
    _, started = _start(alice, client, target_column="Survived")
    run = started.json()
    _resume(client, alice, run["id"])
    runs = client.get(f"/api/v1/workflows/{run['id']}/agents", headers=alice.headers()).json()
    names = [r["agent"] for r in runs]

    assert names[:5] == ["modality_router", "data_profiler", "data_quality", "column_roles", "problem_identification"]
    assert names.index("human_review") < names.index("data_cleaning")
    assert {"missing_values", "outliers"} <= set(names[names.index("human_review"):names.index("data_cleaning")])
    assert names[-1] == "final_report"
    assert all(r["status"] == "succeeded" and r["duration_ms"] is not None for r in runs)
    problem = next(r for r in runs if r["agent"] == "problem_identification")
    assert problem["source"] == "rules" and problem["output"]["problem_type"] == "classification"


def test_time_series_is_detected_and_reported(client, register):
    csv = "Date,Sales,Store\n" + "".join(
        f"2026-01-{d:02d},{100 + d * 3},{'A' if d % 2 else 'B'}\n" for d in range(1, 31))
    alice = register()
    _, started = _start(alice, client, csv)
    run = started.json()
    assert run["modality"] == "time_series" and run["current_step"] == "approve_ts_review"
    assert "tabular" in run["routing"]["suggestions"]
    assert any("daily" in e for e in run["routing"]["evidence"]["time_series"])


def test_image_names_without_images_stop_with_advice(client, register):
    csv = "image,label\n" + "".join(f"img_{i:03d}.jpg,{'cat' if i % 2 else 'dog'}\n" for i in range(30))
    alice = register()
    dataset_id, started = _start(alice, client, csv)
    run = started.json()
    assert run["status"] == "unsupported" and run["modality"] == "image"
    assert "Upload a ZIP of the images" in run["report"]["message"]
    versions_list = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert len(versions_list) == 1  # nothing was changed


def test_legacy_runs_still_view_and_resume(client, register):
    """A Phase 1-2 run (type tabular_prep) keeps using its old graph."""
    alice = register()
    dataset_id = alice.upload().json()["id"]

    with get_sessionmaker()() as db:
        dataset = db.get(Dataset, uuid.UUID(dataset_id))
        version = db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id))
        workflow = Workflow(id=uuid.uuid4(), organization_id=dataset.organization_id,
                            workspace_id=dataset.workspace_id, dataset_id=dataset.id,
                            dataset_version_id=version.id, type="tabular_prep", status="running")
        db.add(workflow)
        db.commit()
        output_dir = get_storage().path(
            f"{dataset_prefix(dataset.organization_id, dataset.workspace_id, dataset.id)}/workflows/{workflow.id}")
        output_dir.mkdir(parents=True, exist_ok=True)
        workflow_service._run(db, workflow, {
            "file_path": str(versions.path_of(version)), "file_encoding": version.encoding,
            "output_dir": str(output_dir), "profile_state": {}, "summary_state": {}, "column_identifier_state": {},
            "cleaning_plan": {}, "cleaning_state": {}, "categorical_encoding_plan": {}, "scaling_plan": {},
        })
        workflow_id = str(workflow.id)

    view = client.get(f"/api/v1/workflows/{workflow_id}", headers=alice.headers()).json()
    assert view["type"] == "tabular_prep" and view["status"] == "awaiting_approval"
    assert view["column_identifier"] is not None

    done = _resume(client, alice, workflow_id, selected_columns_to_remove=["PassengerId"]).json()
    assert done["status"] == "completed", done["error"]
    assert done["selected_columns_to_remove"] == ["PassengerId"]
    assert done["artifacts"] == ["cleaned", "encoded", "scaled"]


def test_outputs_are_visible_while_paused_and_after_a_failure(client, register, monkeypatch):
    """A paused or failed subgraph has not handed its state to the parent yet; the API still shows it."""
    import dataclasses

    import app.agents.tabular.graph as tabular_graph

    alice = register()
    dataset_id, started = _start(alice, client, target_column="Survived")
    run = started.json()
    assert {"data_profiler", "data_quality", "column_roles", "problem_identification"} <= set(run["agents"])
    assert run["target_column"] == "Survived"

    def boom(state):
        raise RuntimeError("scaler crashed")

    monkeypatch.setitem(tabular_graph.SPECS, "scaling", dataclasses.replace(tabular_graph.SPECS["scaling"], analyze=boom))
    failed = _resume(client, alice, run["id"]).json()
    assert failed["status"] == "failed" and "scaler crashed" in failed["error"]
    assert [v["stage"] for v in failed["output_versions"]] == ["cleaned", "encoded"]  # finished stages kept
    assert failed["review"]["target_column"] == "Survived" and "encoding" in failed["agents"]


def test_storage_root_too_long_for_windows_paths(monkeypatch):
    from pathlib import Path

    from app.services import storage

    monkeypatch.setattr(storage, "long_paths_enabled", lambda: False)
    storage.check_path_budget(Path("C:/aml-storage"))  # a short root is fine
    with pytest.raises(RuntimeError, match="STORAGE_ROOT is too long"):
        storage.check_path_budget(Path("C:/") / ("x" * 80))
