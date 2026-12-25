"""API keys for one model, and "use this model as an API" in one step from a training run."""

import pytest

from app.ml import inference

from tests.test_registry import _records, _register, _stage, _trained


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


def _quick(client, user, run_id, algorithm="logistic_regression", name="churn", expect=201, headers=None, **extra):
    response = client.post("/api/v1/models/quick-api",
                           json={"workflow_id": run_id, "algorithm": algorithm, "name": name, **extra},
                           headers=headers or user.headers())
    assert response.status_code == expect, response.text
    return response.json()


def _call(client, endpoint, key, records):
    return client.post(endpoint, json={"records": records}, headers={"X-API-Key": key})


def test_quick_api_registers_promotes_and_gives_a_model_key(client, register):
    alice = register()
    run = _trained(client, alice)

    first = _quick(client, alice, run["id"], key_name="crm system", expires_days=30)
    assert first["version"] == 1 and not first["reused_registration"]
    assert first["input_kind"] == "records" and first["model"]["production_version"] == 1
    assert first["key"]["key"].startswith("aml_") and first["key"]["model_name"] == "churn"
    assert first["key"]["name"] == "crm system" and first["key"]["expires_at"]
    assert first["endpoint"] == f"/api/v1/models/{first['model']['id']}/predict"
    assert set(first["example_record"]) == set(_records(1)[0])

    # The example from the response is a valid request, with no version: the production one
    out = _call(client, first["endpoint"], first["key"]["key"], [first["example_record"]])
    assert out.status_code == 200, out.text
    assert out.json()["version"] == 1 and len(out.json()["predictions"]) == 1

    # Pressing it again reuses the registration and only makes a new key
    again = _quick(client, alice, run["id"])
    assert again["reused_registration"] and again["version"] == 1
    assert again["key"]["key"] != first["key"]["key"] and again["key"]["name"] == "churn API"

    # Another algorithm under the same name: version 2 becomes production; the old key follows it
    other = _quick(client, alice, run["id"], algorithm="decision_tree")
    assert other["version"] == 2 and other["model"]["id"] == first["model"]["id"]
    out = _call(client, first["endpoint"], first["key"]["key"], _records(2))
    assert out.status_code == 200 and out.json()["version"] == 2


def test_model_key_calls_only_its_model(client, register):
    alice, bob = register(), register()
    run = _trained(client, alice)
    churn = _register(client, alice, run["id"], name="churn")["model"]["id"]
    tree = _register(client, alice, run["id"], algorithm="decision_tree", name="tree")["model"]["id"]
    _stage(client, alice, churn, 1, "production")
    _stage(client, alice, tree, 1, "production")

    scoped = client.post("/api/v1/api-keys", json={"name": "only churn", "model_id": churn}, headers=alice.headers())
    assert scoped.status_code == 201, scoped.text
    key = scoped.json()["key"]
    workspace = client.post("/api/v1/api-keys", json={"name": "all"}, headers=alice.headers()).json()["key"]

    assert _call(client, f"/api/v1/models/{churn}/predict", key, _records(1)).status_code == 200
    denied = _call(client, f"/api/v1/models/{tree}/predict", key, _records(1))
    assert denied.status_code == 403 and "another model" in denied.json()["error"]["message"]
    batch = client.post(f"/api/v1/models/{tree}/predict-file", headers={"X-API-Key": key},
                        files={"file": ("x.csv", b"Age,Fare\n1,2\n", "text/csv")})
    assert batch.status_code == 403                       # every predict endpoint checks it
    # A workspace key (made before or without a model) still calls every model
    assert _call(client, f"/api/v1/models/{tree}/predict", workspace, _records(1)).status_code == 200

    listed = {k["name"]: k for k in client.get("/api/v1/api-keys", headers=alice.headers()).json()}
    assert listed["only churn"]["model_id"] == churn and listed["only churn"]["model_name"] == "churn"
    assert listed["all"]["model_id"] is None and listed["all"]["model_name"] is None

    # A model of another workspace cannot be chosen
    assert client.post("/api/v1/api-keys", json={"name": "x", "model_id": churn},
                       headers=bob.headers()).status_code == 404


def test_quick_api_is_for_admins(client, register):
    alice = register()
    run = _trained(client, alice)
    member = register()
    client.post(f"/api/v1/organizations/{alice.org_id}/members",
                json={"email": member.user["email"], "role": "member"}, headers=alice.headers())
    _quick(client, member, run["id"], expect=403, headers=member.headers(alice.org_id))
    # Another organisation cannot use alice's run
    _quick(client, register(), run["id"], expect=404)
