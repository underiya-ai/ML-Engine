"""
Phase 6: model registry, stages, model card, export, inference (JSON + CSV), API keys,
integrity checks, tenant isolation and MLflow tracking.
"""

import io

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.ml import inference

from tests.test_training import _csv, _train, _until_training


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


def _with_dates(csv: str) -> str:
    df = pd.read_csv(io.StringIO(csv))
    start = pd.Timestamp("2020-01-01")
    df["Joined"] = [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in
                    np.random.default_rng(3).integers(0, 1500, len(df))]
    return df.to_csv(index=False)


def _trained(client, user, csv=None, target="Survived", models=("logistic_regression", "decision_tree")):
    snap = _until_training(client, user, csv or _csv(), target)
    done = _train(client, user, snap, models=list(models), budget_minutes=1, cv_folds=3)
    assert done["status"] == "completed", done["error"]
    return done


def _register(client, user, run_id, algorithm="logistic_regression", name="churn", expect=201):
    response = client.post("/api/v1/models", json={"workflow_id": run_id, "algorithm": algorithm, "name": name},
                           headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()


def _records(n=3):
    df = pd.read_csv(io.StringIO(_csv(rows=20, seed=11))).drop(columns=["Survived", "PassengerId"])
    return df.head(n).replace({np.nan: None}).to_dict(orient="records")


def _stage(client, user, model_id, version, stage, expect=200):
    response = client.post(f"/api/v1/models/{model_id}/versions/{version}/stage", json={"stage": stage},
                           headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()


# ---------------------------------------------------------------------------

def test_register_versions_card_and_download(client, register):
    alice = register()
    run = _trained(client, alice)
    board = {m["algorithm"]: m for m in client.get(f"/api/v1/workflows/{run['id']}/models",
                                                   headers=alice.headers()).json()}
    first = _register(client, alice, run["id"])
    assert first["model"]["name"] == "churn" and first["version"]["version"] == 1
    assert first["version"]["cv_mean"] == board["logistic_regression"]["cv_mean"]  # same numbers, not recomputed
    assert first["version"]["stage"] == "none" and "artifact_key" not in first["version"]

    second = _register(client, alice, run["id"], algorithm="decision_tree")
    assert second["version"]["version"] == 2 and second["model"]["id"] == first["model"]["id"]
    again = _register(client, alice, run["id"], expect=409)
    assert again["error"]["code"] == "already_registered"
    untrained = _register(client, alice, run["id"], algorithm="svm", name="other", expect=400)
    assert untrained["error"]["code"] == "not_trained"

    model_id = first["model"]["id"]
    detail = client.get(f"/api/v1/models/{model_id}", headers=alice.headers()).json()
    assert [v["version"] for v in detail["versions"]] == [2, 1]

    card = client.get(f"/api/v1/models/{model_id}/versions/1/card", headers=alice.headers()).json()
    names = {c["name"] for c in card["input_schema"]}
    assert {"Pclass", "Sex", "Age", "Fare", "Embarked"} <= names and "Survived" not in names
    assert "PassengerId" not in names
    assert card["classes"] == ["0", "1"] and card["target"] == "Survived"
    assert card["library_versions"]["scikit-learn"] and len(card["sha256"]) == 64
    assert card["example_record"]["Sex"] in ("male", "female")

    download = client.get(f"/api/v1/models/{model_id}/versions/1/download", headers=alice.headers())
    assert download.status_code == 200 and download.content[:1]
    assert "churn-v1.joblib" in download.headers["content-disposition"]


def test_predict_json_validates_input(client, register):
    alice = register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]

    no_prod = client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records()},
                          headers=alice.headers())
    assert no_prod.status_code == 409 and no_prod.json()["error"]["code"] == "no_production_version"

    records = _records()
    records[0]["extra"] = "ignored"
    out = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": records},
                      headers=alice.headers())
    assert out.status_code == 200, out.text
    body = out.json()
    assert body["version"] == 1 and body["rows"] == 3 and body["ignored_columns"] == ["extra"]
    for row in body["predictions"]:
        assert row["prediction"] in (0, 1)
        assert abs(sum(row["probabilities"].values()) - 1) < 1e-6

    missing = client.post(f"/api/v1/models/{model_id}/predict?version=1",
                          json={"records": [{"Sex": "male"}]}, headers=alice.headers())
    assert missing.status_code == 400 and missing.json()["error"]["code"] == "invalid_input"
    assert {d["column"] for d in missing.json()["error"]["details"]} >= {"Age", "Fare"}

    bad = [dict(records[0], Age="old")]
    wrong = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": bad},
                        headers=alice.headers())
    assert wrong.status_code == 400
    assert wrong.json()["error"]["details"][0] == {"column": "Age", "problem": "not a number", "rows": [0],
                                                   "values": ["old"]}

    gaps = [dict(records[0], Age=None, Embarked=None)]   # missing values go through the fitted imputers
    assert client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": gaps},
                       headers=alice.headers()).status_code == 200

    usage = client.get(f"/api/v1/models/{model_id}/usage", headers=alice.headers()).json()
    assert usage["versions"][0]["requests"] == 2 and usage["versions"][0]["rows"] == 4


def test_stages_one_production_and_roles(client, register):
    alice = register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]
    _register(client, alice, run["id"], algorithm="decision_tree")

    member = register()
    client.post(f"/api/v1/organizations/{alice.org_id}/members",
                json={"email": member.user["email"], "role": "member"}, headers=alice.headers())
    member_headers = member.headers(alice.org_id)
    staged = client.post(f"/api/v1/models/{model_id}/versions/1/stage", json={"stage": "staging"},
                         headers=member_headers)
    assert staged.status_code == 200
    denied = client.post(f"/api/v1/models/{model_id}/versions/1/stage", json={"stage": "production"},
                         headers=member_headers)
    assert denied.status_code == 403

    _stage(client, alice, model_id, 1, "production")
    swap = _stage(client, alice, model_id, 2, "production")
    assert swap["archived_versions"] == [1]
    stages = {v["version"]: v["stage"] for v in swap["model"]["versions"]}
    assert stages == {1: "archived", 2: "production"} and swap["model"]["production_version"] == 2

    out = client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records(1)}, headers=alice.headers())
    assert out.status_code == 200 and out.json()["version"] == 2
    archived = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": _records(1)},
                           headers=alice.headers())
    assert archived.status_code == 409 and archived.json()["error"]["code"] == "version_archived"
    # the member predicts with their own login too
    assert client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records(1)},
                       headers=member_headers).status_code == 200


def test_api_keys_and_tenant_isolation(client, register):
    alice, bob = register(), register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]
    _stage(client, alice, model_id, 1, "production")

    created = client.post("/api/v1/api-keys", json={"name": "crm"}, headers=alice.headers())
    assert created.status_code == 201
    key = created.json()["key"]
    assert key.startswith("aml_")
    listed = client.get("/api/v1/api-keys", headers=alice.headers()).json()
    assert listed[0]["prefix"] == key[:12] and "key" not in listed[0] and "key_hash" not in listed[0]

    out = client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records(2)},
                      headers={"X-API-Key": key})
    assert out.status_code == 200 and len(out.json()["predictions"]) == 2
    assert client.get("/api/v1/api-keys", headers=alice.headers()).json()[0]["last_used_at"]

    # bob cannot see or call alice's model, neither with his login nor with his own key
    assert client.get(f"/api/v1/models/{model_id}", headers=bob.headers()).status_code == 404
    bob_key = client.post("/api/v1/api-keys", json={"name": "b"}, headers=bob.headers()).json()["key"]
    assert client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records(1)},
                       headers={"X-API-Key": bob_key}).status_code == 404
    # a key only predicts: it cannot read the registry
    assert client.get("/api/v1/models", headers={"X-API-Key": key}).status_code == 401

    client.delete(f"/api/v1/api-keys/{created.json()['id']}", headers=alice.headers())
    revoked = client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records(1)},
                          headers={"X-API-Key": key})
    assert revoked.status_code == 401
    assert client.post(f"/api/v1/models/{model_id}/predict", json={"records": _records(1)},
                       headers={"X-API-Key": "aml_not-a-real-key"}).status_code == 401


def test_tampered_model_file_is_not_loaded(client, register):
    alice = register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]
    from app.db.session import get_sessionmaker
    from app.models import ModelVersion
    from app.services.storage import get_storage

    with get_sessionmaker()() as db:
        key = db.query(ModelVersion).filter(ModelVersion.model_id == model_id).one().artifact_key
    path = get_storage().path(key)
    path.write_bytes(path.read_bytes() + b"tampered")
    out = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": _records(1)},
                      headers=alice.headers())
    assert out.status_code == 409 and out.json()["error"]["code"] == "model_integrity"


def test_batch_csv_prediction(client, register):
    alice = register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]
    csv = pd.read_csv(io.StringIO(_csv(rows=30, seed=5))).drop(columns=["Survived"]).to_csv(index=False)
    out = client.post(f"/api/v1/models/{model_id}/predict-file?version=1",
                      files={"file": ("new.csv", io.BytesIO(csv.encode()), "text/csv")}, headers=alice.headers())
    assert out.status_code == 200, out.text
    result = pd.read_csv(io.StringIO(out.text))
    assert len(result) == 30 and {"PassengerId", "prediction", "probability_0", "probability_1"} <= set(result)
    assert out.headers["x-rows"] == "30"


def test_regression_and_engineered_features_at_inference(client, register):
    alice = register()
    snap = _until_training(client, alice, _with_dates(_csv(regression=True)), "Spend")
    done = _train(client, alice, snap, models=["ridge"], budget_minutes=1, cv_folds=3)
    assert done["status"] == "completed", done["error"]
    model_id = _register(client, alice, done["id"], algorithm="ridge", name="spend")["model"]["id"]
    card = client.get(f"/api/v1/models/{model_id}/versions/1/card", headers=alice.headers()).json()
    names = [c["name"] for c in card["input_schema"]]
    engineered = [a for a in card["engineered_features"] if a["op"] == "date_parts"]
    assert engineered and "Joined" in names
    assert not any(n.startswith("Joined_") for n in names)            # recomputed, not asked from the caller
    assert any(f.startswith("Joined_") for f in card["model_features"])

    record = dict(card["example_record"], Joined="2023-05-01")
    out = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": [record]},
                      headers=alice.headers())
    assert out.status_code == 200, out.text
    assert isinstance(out.json()["predictions"][0]["prediction"], float)


def test_mlflow_tracking_logs_every_trained_model(client, register, monkeypatch, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    get_settings.cache_clear()
    try:
        alice = register()
        assert client.get("/api/v1/tracking/status", headers=alice.headers()).json()["enabled"] is True
        run = _trained(client, alice)
        board = client.get(f"/api/v1/workflows/{run['id']}/models", headers=alice.headers()).json()
        version = _register(client, alice, run["id"])["version"]
        assert version["mlflow_run_id"]

        from mlflow.tracking import MlflowClient
        mlflow = MlflowClient(tracking_uri=uri)
        logged = mlflow.get_run(version["mlflow_run_id"])
        best = next(m for m in board if m["algorithm"] == "logistic_regression")
        assert logged.data.metrics[f"cv_{best['metric']}"] == pytest.approx(best["cv_mean"])
        assert logged.data.tags["aml.workflow_id"] == run["id"]
        assert "mlflow.parentRunId" in logged.data.tags
        assert [a.path for a in mlflow.list_artifacts(logged.info.run_id, "model")]
    finally:
        monkeypatch.delenv("MLFLOW_TRACKING_URI")
        get_settings.cache_clear()


def test_tracking_failure_does_not_fail_training(client, register, monkeypatch):
    from app.services import tracking

    monkeypatch.setattr(tracking, "enabled", lambda: True)

    def broken(**kwargs):
        raise ConnectionError("mlflow server down")

    monkeypatch.setattr(tracking, "log_workflow", broken)
    alice = register()
    run = _trained(client, alice)
    events = client.get(f"/api/v1/workflows/{run['id']}/events", headers=alice.headers()).json()
    items = events["items"] if isinstance(events, dict) else events
    assert any("MLflow tracking failed" in e["message"] for e in items)
