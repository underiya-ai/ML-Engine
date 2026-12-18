import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import update
from sqlalchemy.orm import Session

from app.db.session import get_engine
from app.models import DatasetProfile, DatasetVersion


def _count_calls(monkeypatch, module, name):
    calls = []
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)
    return calls


def _v1_id(dataset_id: str) -> uuid.UUID:
    with Session(get_engine()) as db:
        return db.query(DatasetVersion.id).filter_by(dataset_id=uuid.UUID(dataset_id), version=1).scalar()


def test_eda_is_computed_once_and_saved(client, register, monkeypatch):
    import app.services.eda as eda_module

    calls = _count_calls(monkeypatch, eda_module, "run_eda_df")
    alice = register()
    dataset_id = alice.upload().json()["id"]

    first = client.get(f"/api/v1/datasets/{dataset_id}/profile?target=Survived", headers=alice.headers())
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["status"] == "completed" and body["version"] == 1 and body["target"] == "Survived"
    assert body["result"]["overview"]["rows"] == 8

    again = client.get(f"/api/v1/datasets/{dataset_id}/profile?target=Survived", headers=alice.headers()).json()
    assert again["id"] == body["id"]
    assert len(calls) == 1  # second time from the DB, not recomputed

    # A different target is a different analysis
    client.get(f"/api/v1/datasets/{dataset_id}/profile", headers=alice.headers())
    assert len(calls) == 2

    # The exact row count is stored on the dataset and the version
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=alice.headers()).json()["rows"] == 8
    assert client.get(f"/api/v1/datasets/{dataset_id}/versions/1", headers=alice.headers()).json()["rows"] == 8


def test_refresh_recomputes(client, register, monkeypatch):
    import app.services.eda as eda_module

    calls = _count_calls(monkeypatch, eda_module, "run_eda_df")
    alice = register()
    dataset_id = alice.upload().json()["id"]
    client.get(f"/api/v1/datasets/{dataset_id}/profile", headers=alice.headers())
    refreshed = client.post(f"/api/v1/datasets/{dataset_id}/versions/1/refresh", json={"kind": "eda"},
                            headers=alice.headers())
    assert refreshed.status_code == 200 and refreshed.json()["status"] == "completed"
    assert len(calls) == 2


def _insert_profile(version_id: uuid.UUID, status: str, age: timedelta) -> None:
    with Session(get_engine()) as db:
        org_id = db.get(DatasetVersion, version_id).organization_id
        profile = DatasetProfile(organization_id=org_id, dataset_version_id=version_id, kind="eda",
                                 target_column="", analyzer_version=1, status=status)
        db.add(profile)
        db.flush()
        db.execute(update(DatasetProfile).where(DatasetProfile.id == profile.id)
                   .values(updated_at=datetime.now(timezone.utc) - age))
        db.commit()


def test_running_profile_returns_409_until_stale(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    version_id = _v1_id(dataset_id)

    _insert_profile(version_id, "running", timedelta(seconds=5))  # someone else is computing right now
    busy = client.get(f"/api/v1/datasets/{dataset_id}/profile", headers=alice.headers())
    assert busy.status_code == 409
    assert busy.json()["error"]["code"] == "profile_in_progress"

    with Session(get_engine()) as db:  # the process died: the running row is 20 minutes old
        db.execute(update(DatasetProfile).where(DatasetProfile.dataset_version_id == version_id)
                   .values(updated_at=datetime.now(timezone.utc) - timedelta(minutes=20)))
        db.commit()
    recovered = client.get(f"/api/v1/datasets/{dataset_id}/profile", headers=alice.headers())
    assert recovered.status_code == 200 and recovered.json()["status"] == "completed"


def test_failed_profile_is_retried(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    _insert_profile(_v1_id(dataset_id), "failed", timedelta(seconds=1))
    response = client.get(f"/api/v1/datasets/{dataset_id}/profile", headers=alice.headers())
    assert response.status_code == 200 and response.json()["status"] == "completed"


def test_unknown_target_is_rejected_without_saving(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    response = client.get(f"/api/v1/datasets/{dataset_id}/quality?target=nope", headers=alice.headers())
    assert response.status_code == 400 and response.json()["error"]["code"] == "unknown_target"
    with Session(get_engine()) as db:
        assert db.query(DatasetProfile).filter_by(dataset_version_id=_v1_id(dataset_id)).count() == 0


def test_quality_endpoint_and_score_formula(client, register):
    alice = register()
    dataset_id = alice.upload().json()["id"]
    body = client.get(f"/api/v1/datasets/{dataset_id}/quality?target=Survived", headers=alice.headers()).json()
    report = body["result"]

    rules = {(f["rule"], f["column"]) for f in report["findings"]}
    assert ("missing_values", "Age") in rules  # 2/8 missing
    assert ("identifier_column", "PassengerId") in rules
    s = report["summary"]
    assert report["score"] == max(0, 100 - 15 * s["critical"] - 5 * s["warning"])


def test_report_is_saved_as_artifact(client, register, monkeypatch):
    import app.services.profile_report as report_module

    def fake_report(file_path, output_path, title=None, encoding=None):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(f"<html>{title}</html>", encoding="utf-8")
        return output_path

    monkeypatch.setattr(report_module, "generate_profile_report", fake_report)
    alice = register()
    dataset_id = alice.upload().json()["id"]
    response = client.get(f"/api/v1/datasets/{dataset_id}/report", headers=alice.headers())
    assert response.status_code == 200 and "titanic.csv (v1)" in response.text
