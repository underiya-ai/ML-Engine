"""
Phase 9 go-live: sign-up approval, password reset and invites by email, usage limits,
job queues and worker heartbeats, profiles on a worker, the Defender scan and drift reports.
"""

import io
import uuid
import re
import subprocess
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select, update

from app import worker
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.jobs import queue, signals
from app.ml import inference
from app.models import DatasetProfile, Job, User, Workflow
from app.services import accounts, email, malware, monitoring
import pandas as pd
import numpy as np

from tests.test_registry import _records, _register, _stage, _trained


@pytest.fixture(autouse=True)
def clean():
    email.OUTBOX.clear()
    inference.clear_cache()
    yield
    email.OUTBOX.clear()
    signals.SHUTDOWN.clear()


def _admin(user) -> None:
    with get_sessionmaker()() as db:
        accounts.make_platform_admin(db, user.user["email"])
        db.commit()


def _token(mail: dict) -> str:
    return re.search(r"token=([\w-]+)", mail["body"]).group(1)


def _login(client, email_, password="correct-horse-42"):
    return client.post("/api/v1/auth/login", json={"email": email_, "password": password})


# ---- sign-up approval ----------------------------------------------------------------------------

def test_signup_waits_for_platform_admin_approval(client, register, monkeypatch):
    boss, other = register(), register()
    _admin(boss)
    monkeypatch.setattr(get_settings(), "signup_mode", "approval")
    assert client.get("/api/v1/auth/config").json() == {"signup_mode": "approval", "email_enabled": True}

    new = client.post("/api/v1/auth/register",
                      json={"email": "Newbie@Example.com", "password": "correct-horse-42", "full_name": "New"})
    assert new.status_code == 202 and new.json()["status"] == "pending"
    assert "access_token" not in new.json() and "aml_refresh" not in new.cookies
    assert any(m["to"] == boss.user["email"] and "newbie@example.com" in m["subject"] for m in email.OUTBOX)

    # The right password says "waiting"; a wrong one says nothing about the account
    waiting = _login(client, "newbie@example.com")
    assert waiting.status_code == 403 and waiting.json()["error"]["code"] == "approval_pending"
    assert _login(client, "newbie@example.com", "wrong-password-1").status_code == 401

    # Only the platform admin sees and decides
    assert client.get("/api/v1/admin/accounts", headers=other.headers()).status_code == 403
    pending = client.get("/api/v1/admin/accounts?status=pending", headers=boss.headers()).json()
    target = next(a for a in pending if a["email"] == "newbie@example.com")
    assert client.post(f"/api/v1/admin/accounts/{target['id']}/approve", headers=other.headers()).status_code == 403
    ok = client.post(f"/api/v1/admin/accounts/{target['id']}/approve", headers=boss.headers())
    assert ok.status_code == 200 and ok.json()["approval_status"] == "approved"
    assert any(m["to"] == "newbie@example.com" and "approved" in m["subject"] for m in email.OUTBOX)
    assert _login(client, "newbie@example.com").status_code == 200

    # Rejecting ends the sessions: the refresh cookie stops working
    client.post(f"/api/v1/admin/accounts/{target['id']}/reject", headers=boss.headers())
    assert client.post("/api/v1/auth/refresh").status_code == 401
    rejected = _login(client, "newbie@example.com")
    assert rejected.status_code == 403 and rejected.json()["error"]["code"] == "approval_rejected"
    # An admin cannot reject themselves
    me = client.get("/api/v1/auth/me", headers=boss.headers()).json()["user"]
    assert me["is_platform_admin"] is True
    assert client.post(f"/api/v1/admin/accounts/{me['id']}/reject", headers=boss.headers()).status_code == 400


def test_closed_signup_and_the_system_page(client, register, monkeypatch):
    boss, plain = register(), register()
    _admin(boss)
    monkeypatch.setattr(get_settings(), "signup_mode", "closed")
    closed = client.post("/api/v1/auth/register",
                         json={"email": "late@example.com", "password": "correct-horse-42", "full_name": "Late"})
    assert closed.status_code == 403 and closed.json()["error"]["code"] == "signup_closed"

    status = client.get("/api/v1/admin/system", headers=boss.headers())
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["disk"]["free_bytes"] > 0 and body["database_bytes"] > 0
    assert body["settings"]["signup_mode"] == "closed"
    assert any(o["id"] == boss.org_id for o in body["organizations"])
    assert client.get("/api/v1/admin/system", headers=plain.headers()).status_code == 403


# ---- password reset ------------------------------------------------------------------------------

def test_password_reset_by_email(client, register):
    alice = register()
    # Same answer for an unknown email, and no mail
    unknown = client.post("/api/v1/auth/forgot-password", json={"email": "nobody@example.com"})
    assert unknown.status_code == 202 and email.OUTBOX == []

    sent = client.post("/api/v1/auth/forgot-password", json={"email": alice.user["email"].upper()})
    assert sent.status_code == 202 and sent.json() == unknown.json()
    mail, = email.OUTBOX
    assert mail["to"] == alice.user["email"] and "/reset-password?token=" in mail["body"]
    assert mail["body"].startswith("Someone asked") and get_settings().public_base_url in mail["body"]
    token = _token(mail)

    weak = client.post("/api/v1/auth/reset-password", json={"token": token, "password": "onlyletters"})
    assert weak.status_code == 422
    assert client.post("/api/v1/auth/reset-password",
                       json={"token": token, "password": "brand-new-pass-7"}).status_code == 204
    # Once only, the old password is gone, every session ends
    again = client.post("/api/v1/auth/reset-password", json={"token": token, "password": "another-pass-8"})
    assert again.status_code == 400 and again.json()["error"]["code"] == "invalid_token"
    assert _login(client, alice.user["email"]).status_code == 401
    assert client.post("/api/v1/auth/refresh").status_code == 401
    assert _login(client, alice.user["email"], "brand-new-pass-7").status_code == 200

    # A newer link replaces the older one; an expired link fails
    client.post("/api/v1/auth/forgot-password", json={"email": alice.user["email"]})
    client.post("/api/v1/auth/forgot-password", json={"email": alice.user["email"]})
    older, newer = _token(email.OUTBOX[-2]), _token(email.OUTBOX[-1])
    assert client.post("/api/v1/auth/reset-password",
                       json={"token": older, "password": "older-link-pass-1"}).status_code == 400
    with get_sessionmaker()() as db:
        from app.models import AccountToken
        db.execute(update(AccountToken).where(AccountToken.token_hash == accounts._hash(newer))
                   .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1)))
        db.commit()
    assert client.post("/api/v1/auth/reset-password",
                       json={"token": newer, "password": "expired-pass-12"}).status_code == 400


# ---- invites -------------------------------------------------------------------------------------

def test_invites_create_approved_accounts_and_join_existing_ones(client, register, monkeypatch):
    owner, bob, stranger = register(), register(), register()
    monkeypatch.setattr(get_settings(), "signup_mode", "closed")   # invites work even when sign-up is closed
    org = owner.org_id
    sent = client.post(f"/api/v1/organizations/{org}/invites", json={"email": "Ravi@Example.com", "role": "member"},
                       headers=owner.headers())
    assert sent.status_code == 201, sent.text
    mail, = email.OUTBOX
    assert mail["to"] == "ravi@example.com" and "as member" in mail["body"]
    token = _token(mail)
    assert len(client.get(f"/api/v1/organizations/{org}/invites", headers=owner.headers()).json()) == 1

    info = client.get(f"/api/v1/auth/invites/{token}").json()
    assert info == {"email": "ravi@example.com", "organization_name": info["organization_name"], "role": "member",
                    "has_account": False}
    weak = client.post("/api/v1/auth/invites/accept", json={"token": token, "password": "short", "full_name": "Ravi"})
    assert weak.status_code == 400
    accepted = client.post("/api/v1/auth/invites/accept",
                           json={"token": token, "password": "ravi-secret-77", "full_name": "Ravi"})
    assert accepted.status_code == 200, accepted.text
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {accepted.json()['access_token']}"}).json()
    assert [(m["organization_id"], m["role"]) for m in me["memberships"]] == [(org, "member")]
    assert client.post("/api/v1/auth/invites/accept",
                       json={"token": token, "password": "ravi-secret-77", "full_name": "Ravi"}).status_code == 400

    # An existing account joins with its own password; the wrong password is refused
    client.post(f"/api/v1/organizations/{org}/invites", json={"email": bob.user["email"], "role": "viewer"},
                headers=owner.headers())
    token = _token(email.OUTBOX[-1])
    assert client.get(f"/api/v1/auth/invites/{token}").json()["has_account"] is True
    wrong = client.post("/api/v1/auth/invites/accept", json={"token": token, "password": "not-bobs-pass-1"})
    assert wrong.status_code == 400 and wrong.json()["error"]["code"] == "wrong_password"
    assert client.post("/api/v1/auth/invites/accept",
                       json={"token": token, "password": "correct-horse-42"}).status_code == 200
    roles = {m["organization_id"]: m["role"] for m in
             client.get("/api/v1/auth/me", headers=bob.headers()).json()["memberships"]}
    assert roles[org] == "viewer"

    # Members, other organizations and existing members are refused
    again = client.post(f"/api/v1/organizations/{org}/invites", json={"email": bob.user["email"], "role": "member"},
                        headers=owner.headers())
    assert again.status_code == 409
    assert client.post(f"/api/v1/organizations/{org}/invites", json={"email": "x@example.com", "role": "member"},
                       headers=bob.headers(org)).status_code == 403
    assert client.post(f"/api/v1/organizations/{org}/invites", json={"email": "x@example.com", "role": "member"},
                       headers=stranger.headers()).status_code == 404


def test_invites_need_smtp_outside_tests(client, register, monkeypatch):
    owner = register()
    monkeypatch.setattr(get_settings(), "environment", "production")
    monkeypatch.setattr(get_settings(), "smtp_host", None)
    refused = client.post(f"/api/v1/organizations/{owner.org_id}/invites",
                          json={"email": "a@example.com", "role": "member"}, headers=owner.headers())
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "email_not_configured"


# ---- limits --------------------------------------------------------------------------------------

def test_storage_and_daily_run_limits(client, register, monkeypatch):
    alice = register()
    assert alice.upload().status_code == 201
    used = client.get("/api/v1/usage", headers=alice.headers()).json()
    assert used["storage"]["used_bytes"] > 0 and used["runs_today"]["used"] == 0

    monkeypatch.setattr(get_settings(), "org_storage_limit_gb", used["storage"]["used_bytes"] / 1024 ** 3)
    full = alice.upload()
    assert full.status_code == 413 and full.json()["error"]["code"] == "storage_quota"
    monkeypatch.setattr(get_settings(), "org_storage_limit_gb", 5.0)

    dataset = alice.upload().json()["id"]
    monkeypatch.setattr(get_settings(), "org_max_runs_per_day", 1)
    first = client.post("/api/v1/workflows", json={"dataset_id": dataset}, headers=alice.headers())
    assert first.status_code == 201
    second = client.post("/api/v1/workflows", json={"dataset_id": dataset}, headers=alice.headers())
    assert second.status_code == 429 and second.json()["error"]["code"] == "daily_run_limit"
    assert int(second.headers["Retry-After"]) > 3000
    # Another organization has its own count
    bob = register()
    other = bob.upload().json()["id"]
    assert client.post("/api/v1/workflows", json={"dataset_id": other}, headers=bob.headers()).status_code == 201


def test_api_key_rate_limit(client, register, monkeypatch):
    alice = register()
    run = _trained(client, alice)
    model = _register(client, alice, run["id"])
    _stage(client, alice, model["model"]["id"], 1, "production")
    key = client.post("/api/v1/api-keys", json={"name": "crm"}, headers=alice.headers()).json()["key"]
    monkeypatch.setattr(get_settings(), "api_key_per_minute", 2)
    url = f"/api/v1/models/{model['model']['id']}/predict"
    for _ in range(2):
        assert client.post(url, json={"records": _records(1)}, headers={"X-API-Key": key}).status_code == 200
    limited = client.post(url, json={"records": _records(1)}, headers={"X-API-Key": key})
    assert limited.status_code == 429 and limited.json()["error"]["code"] == "api_key_rate_limit"
    assert 1 <= int(limited.headers["Retry-After"]) <= 61
    # Signed-in users are not counted against a key
    assert client.post(url, json={"records": _records(1)}, headers=alice.headers()).status_code == 200


# ---- queue ---------------------------------------------------------------------------------------

@pytest.fixture
def queued_mode(monkeypatch):
    monkeypatch.setattr(get_settings(), "run_jobs_inline", False)
    yield


def _start(client, user):
    dataset_id = user.upload().json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, "target_column": "Survived"},
                           headers=user.headers())
    assert response.status_code == 201, response.text
    return uuid.UUID(response.json()["id"])


def _clear_queue():
    with get_sessionmaker()() as db:  # jobs left by other tests must not be claimed here
        db.execute(update(Job).where(Job.status.in_(("queued", "running"))).values(status="cancelled"))
        db.commit()


def test_one_running_job_per_organization_and_queues(client, register, queued_mode):
    _clear_queue()
    alice, bob = register(), register()
    a1, a2 = _start(client, alice), _start(client, alice)
    b1 = _start(client, bob)
    with get_sessionmaker()() as db:
        first = queue.claim(db, "w1")
    assert first.workflow_id == a1
    with get_sessionmaker()() as db:
        second = queue.claim(db, "w2")        # alice already runs one: bob's job goes first
    assert second.workflow_id == b1
    with get_sessionmaker()() as db:
        assert queue.claim(db, "w3") is None  # alice's second job waits its turn
    queue.finish(first.id, "succeeded")
    with get_sessionmaker()() as db:
        third = queue.claim(db, "w3")
    assert third.workflow_id == a2
    for job in (second, third):
        queue.finish(job.id, "succeeded")

    # A remote-only worker never takes CPU work; profile jobs go before training
    a3 = _start(client, alice)
    with get_sessionmaker()() as db:
        assert queue.claim(db, "remote-w", queues=("remote",)) is None
        db.execute(update(Job).where(Job.workflow_id == a3, Job.status == "queued").values(queue="remote"))
        db.commit()
    with get_sessionmaker()() as db:
        assert queue.claim(db, "cpu-w", queues=("default",)) is None
    with get_sessionmaker()() as db:
        remote = queue.claim(db, "remote-w", queues=("remote",))
    assert remote.workflow_id == a3
    queue.finish(remote.id, "succeeded")


def test_worker_heartbeat_row(client, register, queued_mode):
    beat = worker.WorkerHeartbeat("test-host:1", "remote")
    beat.start()
    boss = register()
    _admin(boss)
    workers = client.get("/api/v1/admin/system", headers=boss.headers()).json()["workers"]
    row = next(w for w in workers if w["worker_id"] == "test-host:1")
    assert row["alive"] is True and row["queue"] == "remote"
    beat.stop()
    workers = client.get("/api/v1/admin/system", headers=boss.headers()).json()["workers"]
    assert all(w["worker_id"] != "test-host:1" for w in workers)


def test_big_dataset_profile_runs_on_a_worker(client, register, queued_mode, monkeypatch):
    _clear_queue()
    alice = register()
    dataset = alice.upload().json()["id"]
    monkeypatch.setattr(get_settings(), "profile_inline_max_mb", 0)    # every file counts as big
    first = client.get(f"/api/v1/datasets/{dataset}/profile", headers=alice.headers())
    assert first.status_code == 200 and first.json()["status"] == "running" and first.json()["result"] is None
    again = client.get(f"/api/v1/datasets/{dataset}/profile", headers=alice.headers())
    assert again.json()["status"] == "running"              # no second job, no 409
    with get_sessionmaker()() as db:
        jobs = db.scalars(select(Job).where(Job.kind == "profile", Job.status == "queued")).all()
    assert len(jobs) == 1 and jobs[0].priority < 100
    assert worker.run_once("test-worker") is True
    done = client.get(f"/api/v1/datasets/{dataset}/profile", headers=alice.headers()).json()
    assert done["status"] == "completed" and done["result"]["overview"]["rows"] == 8
    with get_sessionmaker()() as db:
        assert db.get(Job, jobs[0].id).status == "succeeded"
    # AI insights stay in the request
    assert not worker.run_once("test-worker")


# ---- malware scan --------------------------------------------------------------------------------

class _FakeDefender:
    def __init__(self, code):
        self.code, self.calls = code, []

    def __call__(self, exe, target):
        self.calls.append(target)
        if isinstance(self.code, Exception):
            raise self.code
        return self.code


def test_upload_scan(client, register, monkeypatch, tmp_path):
    alice = register()
    exe = tmp_path / "MpCmdRun.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(get_settings(), "defender_path", exe)
    monkeypatch.setattr(get_settings(), "malware_scan", "required")

    clean = _FakeDefender(0)
    monkeypatch.setattr(malware, "_run", clean)
    assert alice.upload().status_code == 201 and len(clean.calls) == 1

    monkeypatch.setattr(malware, "_run", _FakeDefender(2))
    refused = alice.upload(name="bad.csv")
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "malware_found"
    names = [d["name"] for d in client.get("/api/v1/datasets", headers=alice.headers()).json()["items"]]
    assert "bad.csv" not in names

    # The scanner fails: required refuses, auto lets it through
    monkeypatch.setattr(malware, "_run", _FakeDefender(subprocess.TimeoutExpired("x", 1)))
    unavailable = alice.upload(name="later.csv")
    assert unavailable.status_code == 503 and unavailable.json()["error"]["code"] == "scan_unavailable"
    monkeypatch.setattr(get_settings(), "malware_scan", "auto")
    assert alice.upload(name="later.csv").status_code == 201
    monkeypatch.setattr(get_settings(), "defender_path", tmp_path / "missing.exe")
    assert malware.scan(exe).status == "not_scanned"
    monkeypatch.setattr(get_settings(), "malware_scan", "required")
    with pytest.raises(malware.ScanUnavailable):
        malware.scan(exe)


# ---- drift ---------------------------------------------------------------------------------------

def test_drift_statistics():
    rng = np.random.default_rng(0)
    schema = [{"name": "x", "kind": "number"}, {"name": "c", "kind": "text"}, {"name": "note", "kind": "text"}]
    ref = pd.DataFrame({"x": rng.normal(0, 1, 500), "c": rng.choice(["a", "b"], 500),
                        "note": [f"free text {i}" for i in range(500)]})
    same = pd.DataFrame({"x": rng.normal(0, 1, 400), "c": rng.choice(["a", "b"], 400),
                         "note": [f"other {i}" for i in range(400)]})
    moved = pd.DataFrame({"x": rng.normal(2, 1, 400), "c": rng.choice(["a", "b", "z"], 400, p=[.2, .2, .6]),
                          "note": ["x"] * 400})
    quiet = monitoring.compare(ref, same, schema)
    assert quiet["dataset_drift"] is False and quiet["compared_columns"] == 2
    assert quiet["skipped"][0]["column"] == "note"
    loud = monitoring.compare(ref, moved, schema)
    assert loud["dataset_drift"] is True and loud["drifted_columns"] == 2
    cat = next(c for c in loud["columns"] if c["column"] == "c")
    assert cat["test"].startswith("Chi-square") and cat["new_categories"] == ["z"]
    # Bigger references switch to distances, like Evidently
    big = pd.concat([ref] * 4, ignore_index=True)
    assert monitoring.compare(big, moved, schema)["columns"][0]["test"].startswith(("Wasserstein", "Jensen"))
    with pytest.raises(Exception):
        monitoring.compare(ref, same.head(5), schema)


def test_drift_report_with_kept_prediction_rows(client, register):
    alice = register()
    run = _trained(client, alice)
    model = _register(client, alice, run["id"])
    _stage(client, alice, model["model"]["id"], 1, "production")
    url = f"/api/v1/models/{model['model']['id']}"

    nothing = client.get(f"{url}/drift?source=predictions", headers=alice.headers())
    assert nothing.status_code == 400 and nothing.json()["error"]["code"] == "too_few_rows"

    # Kept only after an admin allows it; switching off forgets them
    ws = client.get("/api/v1/workspaces", headers=alice.headers()).json()["items"][0]["id"]
    client.post(f"{url}/predict", json={"records": _records(20)}, headers=alice.headers())
    assert client.get(f"{url}/drift?source=dataset&dataset_id={run['dataset_id']}",
                      headers=alice.headers()).json()["kept_prediction_rows"] == 0
    client.patch(f"/api/v1/workspaces/{ws}", json={"log_prediction_inputs": True}, headers=alice.headers())
    for _ in range(2):  # _records gives at most 20 rows
        client.post(f"{url}/predict", json={"records": _records(20)}, headers=alice.headers())
    report = client.get(f"{url}/drift?source=predictions", headers=alice.headers())
    assert report.status_code == 200, report.text
    body = report.json()
    assert body["current"]["kind"] == "predictions" and body["current_rows"] == 40
    assert body["compared_columns"] >= 1 and "dataset_drift" in body

    # The training data against itself: nothing drifts. The latest version is the scaled one: it does.
    same = client.get(f"{url}/drift?source=dataset&dataset_id={run['dataset_id']}&dataset_version=1",
                      headers=alice.headers()).json()
    assert same["drifted_columns"] == 0 and same["current"]["kind"] == "dataset"
    scaled = client.get(f"{url}/drift?source=dataset&dataset_id={run['dataset_id']}", headers=alice.headers()).json()
    assert scaled["current"]["version"] > 1 and scaled["drifted_columns"] > 0

    client.patch(f"/api/v1/workspaces/{ws}", json={"log_prediction_inputs": False}, headers=alice.headers())
    assert client.get(f"{url}/drift?source=predictions", headers=alice.headers()).status_code == 400
    # Another organization cannot read it
    assert client.get(f"{url}/drift?source=dataset&dataset_id={run['dataset_id']}",
                      headers=register().headers()).status_code == 404
