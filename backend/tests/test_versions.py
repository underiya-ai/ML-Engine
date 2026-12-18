import hashlib
import io

import pandas as pd

from tests.conftest import CSV

from tests.helpers import approve_plans


def _versions(client, account, dataset_id):
    response = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=account.headers())
    assert response.status_code == 200, response.text
    return response.json()


def test_upload_creates_v1_with_hash_encoding_and_schema(client, register):
    alice = register()
    body = alice.upload().json()

    assert body["latest_version"] == 1
    v1 = body["version"]
    assert v1["version"] == 1 and v1["label"] == "original" and v1["source"] == "upload"
    assert v1["format"] == "csv" and v1["encoding"] == "utf-8"
    assert v1["sha256"] == hashlib.sha256(CSV.encode()).hexdigest()
    assert [c["name"] for c in v1["schema"]][:2] == ["PassengerId", "Age"]
    assert body["duplicate_of"] is None

    assert [v["version"] for v in _versions(client, alice, body["id"])] == [1]


def test_cp1252_csv_from_excel_is_accepted(client, register):
    """CSVs saved by Excel on Windows are often not UTF-8: 'café' is one byte (0xE9) in cp1252."""
    alice = register()
    content = "city,price\ncafé,10\nnaïve,20\n".encode("cp1252")
    response = client.post("/api/v1/datasets/upload", headers=alice.headers(),
                           files={"file": ("excel.csv", io.BytesIO(content), "text/csv")})
    assert response.status_code == 201, response.text
    assert response.json()["version"]["encoding"] in ("cp1252", "windows-1252")

    preview = client.get(f"/api/v1/datasets/{response.json()['id']}/versions/1/preview",
                         headers=alice.headers()).json()
    assert preview["rows"][0][0] == "café"


def test_duplicate_upload_is_flagged_but_allowed(client, register):
    alice = register()
    first = alice.upload().json()
    second = alice.upload(name="copy.csv")
    assert second.status_code == 201
    assert second.json()["duplicate_of"] == {"dataset_id": first["id"], "version": 1}


def test_pipeline_stages_become_versions_with_lineage(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    original_sha = _versions(client, alice, dataset_id)[0]["sha256"]

    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=alice.headers()).json()
    assert run["input_version"] == 1 and run["output_versions"] == []
    done = approve_plans(client, alice, client.post(f"/api/v1/workflows/{run['id']}/resume",
                                                    json={"selected_columns_to_remove": ["PassengerId"]},
                                                    headers=alice.headers()).json())
    assert done["status"] == "completed"
    assert [(o["stage"], o["version"]) for o in done["output_versions"]] == [("cleaned", 2), ("encoded", 3), ("scaled", 4)]

    versions = _versions(client, alice, dataset_id)
    by_number = {v["version"]: v for v in versions}
    assert [v["label"] for v in versions] == ["original", "cleaned", "encoded", "scaled"]
    assert by_number[2]["parent_version_id"] == by_number[1]["id"]
    assert by_number[3]["parent_version_id"] == by_number[2]["id"]
    assert by_number[4]["parent_version_id"] == by_number[3]["id"]
    assert all(by_number[n]["format"] == "parquet" and by_number[n]["created_by_workflow_id"] == run["id"]
               for n in (2, 3, 4))
    assert by_number[1]["sha256"] == original_sha  # the original never changes

    dataset = client.get(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).json()
    assert dataset["latest_version"] == 4

    diff = client.get(f"/api/v1/datasets/{dataset_id}/versions/compare?a=1&b=2", headers=alice.headers()).json()
    assert diff["removed_columns"] == ["PassengerId"]

    csv = client.get(f"/api/v1/datasets/{dataset_id}/versions/4/download?format=csv", headers=alice.headers())
    assert csv.status_code == 200 and "PassengerId" not in csv.text.splitlines()[0]
    parquet = client.get(f"/api/v1/datasets/{dataset_id}/versions/4/download?format=parquet", headers=alice.headers())
    assert parquet.status_code == 200
    assert len(pd.read_parquet(io.BytesIO(parquet.content))) == 8

    # A new workflow on an older version
    rerun = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, "version": 2},
                        headers=alice.headers()).json()
    assert rerun["input_version"] == 2


def test_versions_are_tenant_isolated(client, register):
    alice, bob = register(), register()
    dataset_id = alice.upload().json()["id"]
    for path in ("versions", "versions/1", "versions/1/download", "profile", "quality"):
        assert client.get(f"/api/v1/datasets/{dataset_id}/{path}", headers=bob.headers()).status_code == 404


def test_unknown_version_is_404(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    assert client.get(f"/api/v1/datasets/{dataset_id}/versions/9", headers=alice.headers()).status_code == 404
    assert client.get(f"/api/v1/datasets/{dataset_id}/profile?version=9", headers=alice.headers()).status_code == 404
