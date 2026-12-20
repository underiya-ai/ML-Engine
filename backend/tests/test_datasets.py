import io

from app.core.config import get_settings


def test_upload_rejects_non_csv(client, register):
    alice = register()
    response = client.post("/api/v1/datasets/upload", headers=alice.headers(),
                           files={"file": ("evil.exe", io.BytesIO(b"MZ"), "application/octet-stream")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_file_type"


def test_upload_stores_under_uuid_key(client, register):
    alice = register()
    response = alice.upload(name="CON.csv")  # a Windows reserved name must work too
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "CON.csv"
    assert body["columns"] == 6

    files = list(get_settings().storage_root.rglob("original.csv"))
    assert any(body["id"] in str(f) for f in files)


def test_preview_and_eda(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]

    preview = client.get(f"/api/v1/datasets/{dataset_id}/preview?rows=3", headers=alice.headers()).json()
    assert preview["columns"][0] == "PassengerId" and len(preview["rows"]) == 3

    eda = client.get(f"/api/v1/datasets/{dataset_id}/eda?target=Survived", headers=alice.headers()).json()
    assert eda["overview"]["rows"] == 8
    assert eda["target"]["problem_type"] == "classification"

    dataset = client.get(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).json()
    assert dataset["rows"] == 8

    bad_target = client.get(f"/api/v1/datasets/{dataset_id}/eda?target=nope", headers=alice.headers())
    assert bad_target.status_code == 400


def test_insights_use_summary_agent(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    response = client.post(f"/api/v1/datasets/{dataset_id}/insights", headers=alice.headers())
    assert response.status_code == 200
    assert response.json()["result"]["summary"]["dataset_summary"] == "8 rows, 6 columns"


def test_insights_fit_the_kind_of_data(client, register, monkeypatch):
    """Two different datasets must not get the same insights: the agent is told the real name
    and the detected kind (here a network), and the result carries the deterministic facts."""
    import random

    import app.agents.summary_agent as summary_module
    from tests.conftest import fake_summary

    seen = []
    monkeypatch.setattr(summary_module, "summary_agent", lambda state: (seen.append(state), fake_summary(state))[1])
    rng = random.Random(0)
    rows = ["sender_id,receiver_id,amount"] + [
        f"u{rng.randrange(40)},u{rng.randrange(40)},{rng.randint(1, 500)}" for _ in range(400)]
    alice = register()
    graph_id = alice.upload("\n".join(rows) + "\n", name="payments.csv").json()["id"]
    table_id = alice.upload().json()["id"]

    graph = client.post(f"/api/v1/datasets/{graph_id}/insights", headers=alice.headers()).json()["result"]
    table = client.post(f"/api/v1/datasets/{table_id}/insights", headers=alice.headers()).json()["result"]

    assert graph["data_kind"]["kind"] == "graph"
    network = graph["data_kind"]["facts"]["network"]
    assert (network["source_column"], network["target_column"], network["links"]) == ("sender_id", "receiver_id", 400)
    assert table["data_kind"]["kind"] != "graph"
    assert seen[0]["dataset_name"].startswith("payments.csv") and seen[0]["data_kind"]["kind"] == "graph"
    assert seen[0]["profile_state"]["dataset_name"] == "payments.csv"      # not the stored original.csv
    assert "column_kinds" not in seen[0]["data_kind"]


def test_delete_removes_files(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    assert client.delete(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).status_code == 204
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).status_code == 404
    assert not any(dataset_id in str(p) for p in get_settings().storage_root.rglob("*"))
