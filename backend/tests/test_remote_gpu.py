"""
Phase 7R: training on a remote GPU (Kaggle), with an offline fake of Kaggle.

The fake really runs our training template (on this CPU, in a separate process, with the uploaded
files mounted like /kaggle/input), so these tests check the real round trip: what is uploaded
(never test labels or test edges), that the returned weights load into the server's model and are
scored here, the three locks (workspace switch, the approver's own account, consent), errors with
advice, Stop, cleanup of the user's Kaggle account, and continuing after a crash. Units: the
token is encrypted and never returned or logged, the Kaggle library never loads in the server
process, and its helper process gets only the user's credentials and an empty home.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from app.agents.graph import training as graph_training
from app.api.v1 import connections as connections_api
from app.core.config import get_settings
from app.jobs.signals import JobStopped
from app.ml.graph import remote as GR
from app.services.remote_gpu import kaggle as kaggle_provider, runner
from app.services.remote_gpu.fake import FakeProvider
from app.services.remote_gpu.provider import Credentials, RemoteError
from app.services.remote_gpu.secrets import protect, redact, unprotect

from tests.test_graph import _decide, _edges, _people, _start, _upload

ALICE_TOKEN = "KGAT_fake_token_alice"


@pytest.fixture
def fake(monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(graph_training, "get_provider", lambda: provider)
    monkeypatch.setattr(connections_api, "get_provider", lambda: provider)
    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    return provider


def _workspace(client, user) -> str:
    return client.get("/api/v1/workspaces", headers=user.headers()).json()["items"][0]["id"]


def _allow_remote(client, user):
    response = client.patch(f"/api/v1/workspaces/{_workspace(client, user)}", json={"remote_compute": True},
                            headers=user.headers())
    assert response.status_code == 200 and response.json()["remote_compute"] is True


def _connect(client, user, token=ALICE_TOKEN, expect=200):
    response = client.put("/api/v1/me/connections/kaggle", json={"token": token}, headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()


def _to_training_gate(client, user, task="node"):
    if task == "node":
        _upload(user, _people(), "people.csv")
        snap = _start(client, user, _upload(user, _edges(), "transfers.csv"))
        snap = _decide(client, user, snap)
    else:
        snap = _start(client, user, _upload(user, _edges(), "transfers.csv"))
        snap = _decide(client, user, snap, plan={"task": "link_prediction", "time": "created_at"})
    snap = _decide(client, user, snap)
    assert snap["interrupt"]["kind"] == "graph_training_plan"
    return snap


def _candidates(client, user, workflow_id) -> dict:
    rows = client.get(f"/api/v1/workflows/{workflow_id}/models", headers=user.headers()).json()
    return {r["algorithm"]: r for r in (rows["items"] if isinstance(rows, dict) else rows)}


# --- units ----------------------------------------------------------------------------

def test_token_is_encrypted_and_redacted():
    sealed = protect(ALICE_TOKEN)
    assert ALICE_TOKEN.encode() not in sealed and unprotect(sealed) == ALICE_TOKEN
    text = redact(f"401 for token {ALICE_TOKEN} and key=0123456789abcdef0123456789abcdef", ALICE_TOKEN)
    assert ALICE_TOKEN not in text and "0123456789abcdef0123456789abcdef" not in text
    assert ALICE_TOKEN not in repr(Credentials(kind="api_token", token=ALICE_TOKEN))


def test_kaggle_library_only_runs_in_an_isolated_helper(tmp_path, monkeypatch):
    from app.main import app  # noqa: F401 - the whole server is loaded

    assert "kaggle" not in sys.modules
    monkeypatch.setenv("SOME_SERVER_SECRET", "must-not-leak")
    env = kaggle_provider.isolated_env(Credentials(kind="api_token", token=ALICE_TOKEN), tmp_path)
    assert env["KAGGLE_API_TOKEN"] == ALICE_TOKEN and "SOME_SERVER_SECRET" not in env
    assert "DATABASE_URL" not in env and "SECRET_KEY" not in env and "GROQ_API_KEY" not in env
    assert env["USERPROFILE"] == str(tmp_path) and env["KAGGLE_CONFIG_DIR"].startswith(str(tmp_path))
    legacy = kaggle_provider.isolated_env(Credentials(kind="legacy_key", token="k" * 32, username="alice"), tmp_path)
    assert legacy["KAGGLE_USERNAME"] == "alice" and "KAGGLE_API_TOKEN" not in legacy


def test_kaggle_gets_short_paths_for_deep_storage_folders(tmp_path, monkeypatch):
    """Kaggle names an upload state file after the full path of every uploaded file, inside TEMP.
    With our deep storage folders (org / workspace / dataset ids) that passed the 260-character
    Windows limit and every real upload failed. The helper must give Kaggle a short relative path."""
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("kaggle_helper_under_test", kaggle_provider.HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    deep = tmp_path / ("a" * 36) / ("b" * 36) / "datasets" / ("c" * 20) / "gpu" / "sage" / "u"
    deep.mkdir(parents=True)
    (deep / "a_rows.npy").write_bytes(b"x")
    seen = {}

    class Api:
        def dataset_create_new(self, folder, **kwargs):
            seen.update(folder=folder, cwd=os.getcwd(), files=sorted(os.listdir(folder)))
            return type("R", (), {"error": None})()

    monkeypatch.chdir(tmp_path)   # restored after the test: the helper changes directory
    helper.dataset_create(Api(), "alice", {"folder": str(deep), "slug": "mle-x", "title": "mle x"})
    assert seen["folder"] == "u" and Path(seen["cwd"]) == deep.parent
    assert "a_rows.npy" in seen["files"] and "dataset-metadata.json" in seen["files"]
    # What Kaggle 2.2.5 builds: TEMP / ".kaggle-uploads" / path-with-separators-replaced + ".json"
    temp = get_settings().storage_root / "rt" / ("e" * 10)
    state = temp / ".kaggle-uploads" / (os.path.join(seen["folder"], "a_rows.npy").replace(os.path.sep, "_") + ".json")
    old = Path(r"D:\Autonomous_ML_Platform\backend\storage\remote_tmp") / ("f" * 32) / ".kaggle-uploads" / (
        str(deep / "a_rows.npy").replace(os.path.sep, "_").replace(":", "_") + ".json")
    assert len(str(state)) < 200 and len(str(old)) > 260    # before: over the limit, now: short


def test_dataset_and_run_never_share_a_name(monkeypatch):
    """Kaggle answered 409 Conflict when the notebook was saved with the same slug and title as
    the dataset it reads, so the dataset gets its own name."""
    calls = []
    monkeypatch.setattr(kaggle_provider.KaggleProvider, "_call",
                        lambda self, creds, cmd, **args: calls.append((cmd, args)) or {"ref": "alice/x"})
    creds = Credentials(kind="api_token", token=ALICE_TOKEN)
    for run in ("mle-99d4a8bf-graph-sage-5a77", "mle-" + "a" * 44 + "-x"):
        kaggle_provider.KaggleProvider().upload(creds, Path("u"), run)
        cmd, args = calls[-1]
        assert cmd == "dataset_create" and args["slug"] != run and args["title"] != run.replace("-", " ")
        assert kaggle_provider.SLUG.match(args["slug"]) and len(args["slug"]) <= 50
    assert calls[0][1]["slug"] == "mle-99d4a8bf-graph-sage-5a77-data"


def test_notebook_reference_is_always_owner_slug(monkeypatch):
    """Kaggle answers a push with the URL path ('/code/owner/slug'); status, logs, output and
    delete accept only 'owner/slug'. Every status check failed with 'Kernel must be specified in
    the form of {username}/{kernel-slug}', and the notebook could not be deleted."""
    ref = kaggle_provider.kernel_ref
    assert ref("/code/alice/mle-fed10f6d-graph-gcn-1695") == "alice/mle-fed10f6d-graph-gcn-1695"
    assert ref("https://www.kaggle.com/code/alice/mle-x1/edit?x=1") == "alice/mle-x1"
    assert ref("alice/mle-x1") == "alice/mle-x1"
    assert ref(None, "alice/mle-x1") == "alice/mle-x1" and ref("/code/", "alice/mle-x1") == "alice/mle-x1"
    with pytest.raises(RemoteError):
        ref("not a ref")

    calls = []

    def fake_call(self, creds, cmd, **args):
        calls.append((cmd, args))
        return {"ref": "/code/alice/mle-run1", "own_ref": "alice/mle-run1", "status": "running"}

    monkeypatch.setattr(kaggle_provider.KaggleProvider, "_call", fake_call)
    provider, creds = kaggle_provider.KaggleProvider(), Credentials(kind="api_token", token=ALICE_TOKEN)
    sub = provider.submit(creds, Path("c"), "mle-run1", "train.py", ["alice/mle-run1-data"], 300)
    assert sub.kernel_ref == "alice/mle-run1"
    provider.status(creds, "/code/alice/mle-run1")        # a reference saved before this fix
    provider.delete_kernel(creds, "/code/alice/mle-run1")
    assert [args["ref"] for cmd, args in calls[1:]] == ["alice/mle-run1", "alice/mle-run1"]


def test_kaggle_reason_is_kept_in_the_error():
    import importlib.util

    spec = importlib.util.spec_from_file_location("kaggle_helper_reason", kaggle_provider.HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    error = RuntimeError("409 Client Error: Conflict")
    error.response = type("R", (), {"text": '{"message": "Notebook   slug already in use"}'})()
    assert helper._response_text(error) == '{"message": "Notebook slug already in use"}'
    assert helper._response_text(RuntimeError("no response")) == ""


def _job(tmp_path, state, stop=lambda: None, events=None):
    upload = tmp_path / "upload"
    upload.mkdir(exist_ok=True)
    (upload / "config.json").write_text("{}")
    script = tmp_path / "train.py"
    script.write_text("import os, pathlib\n"
                      "pathlib.Path(os.environ['MLE_OUTPUT_DIR'], 'weights.npz').write_bytes(b'x')\n")
    saved = []
    job = runner.RemoteJob(slug="mle-test-run-01", upload_dir=upload, script=script, output_dir=tmp_path / "out",
                           run_seconds=300, on_event=lambda m, **k: (events if events is not None else []).append(m),
                           should_stop=stop, save_state=saved.append, state=state)
    return job, saved


def test_runner_continues_a_running_job_after_a_crash(tmp_path, fake):
    """A killed worker leaves the saved state of a started run (no cleanup ran); the retry polls
    that run instead of uploading and starting again."""
    creds = Credentials(kind="api_token", token=ALICE_TOKEN)
    job, _ = _job(tmp_path, {})
    dataset = fake.upload(creds, job.upload_dir, job.slug)
    code = tmp_path / "code"
    code.mkdir()
    (code / "train.py").write_text(job.script.read_text())
    sub = fake.submit(creds, code, job.slug, "train.py", [dataset], 300)
    state = {"slug": job.slug, "dataset_ref": dataset, "dataset_ready": True, "kernel_ref": sub.kernel_ref,
             "started_at": __import__("time").time()}
    uploads, submits = len(fake.uploads), len(fake.runs)
    retry, _ = _job(tmp_path, dict(state))
    files = runner.run(fake, creds, retry)
    assert [f.name for f in files] == ["weights.npz"]
    assert len(fake.uploads) == uploads and len(fake.runs) == submits      # nothing uploaded or started twice
    assert state["kernel_ref"] in fake.deleted and state["dataset_ref"] in fake.deleted


def test_stop_deletes_the_run_and_the_data(tmp_path, fake):
    fake.hang = True
    creds = Credentials(kind="api_token", token=ALICE_TOKEN)
    job, _ = _job(tmp_path, {}, stop=lambda: "stopped by user" if fake.runs else None)
    with pytest.raises(JobStopped):
        runner.run(fake, creds, job)
    assert len(fake.deleted) == 2 and all(ref.startswith("alice-k/") for ref in fake.deleted)


def test_errors_come_back_with_advice_and_cleanup(tmp_path, fake):
    fake.fail = {"submit": "quota"}
    job, saved = _job(tmp_path, {})
    with pytest.raises(runner.RemoteFailed) as caught:
        runner.run(fake, Credentials(kind="api_token", token=ALICE_TOKEN), job)
    assert caught.value.kind == "quota" and "GPU" in caught.value.message
    assert saved[-1]["dataset_ref"] is None and len(fake.deleted) == 1    # the uploaded data was removed


# --- API end to end -------------------------------------------------------------------

def test_connecting_an_account(client, register, fake):
    alice = register()
    assert client.get("/api/v1/me/connections", headers=alice.headers()).json()[0]["connected"] is False
    error = _connect(client, alice, token="KGAT_not_a_real_token_x", expect=400)
    assert error["error"]["code"] == "kaggle_auth" and "KGAT_not_a_real_token_x" not in str(error)
    out = _connect(client, alice)
    assert out["connected"] and out["username"] == "alice-k" and out["gpu_hours_left"] == 29.5
    listed = client.get("/api/v1/me/connections", headers=alice.headers())
    assert ALICE_TOKEN not in listed.text and listed.json()[0]["username"] == "alice-k"

    from sqlalchemy import select
    from app.db.session import get_sessionmaker
    from app.models import AuditLog, ComputeConnection

    with get_sessionmaker()() as db:
        row = db.scalar(select(ComputeConnection).where(ComputeConnection.external_username == "alice-k")
                        .order_by(ComputeConnection.created_at.desc()))
        assert ALICE_TOKEN.encode() not in row.token_encrypted
        logged = db.scalars(select(AuditLog.details).where(AuditLog.action.like("connection.kaggle%"))).all()
        assert logged and ALICE_TOKEN not in str(logged)

    # personal: another member of the organization does not see or use it
    bob = register()
    client.post(f"/api/v1/organizations/{alice.org_id}/members", json={"email": bob.user["email"], "role": "member"},
                headers=alice.headers())
    seen = client.get("/api/v1/me/connections", headers=bob.headers(org_id=alice.org_id)).json()
    assert seen[0]["connected"] is False
    denied = client.patch(f"/api/v1/workspaces/{_workspace(client, alice)}", json={"remote_compute": True},
                          headers=bob.headers(org_id=alice.org_id))
    assert denied.status_code == 403
    assert client.delete("/api/v1/me/connections/kaggle", headers=alice.headers()).status_code == 204


def test_the_three_locks(client, register, fake):
    alice = register()
    snap = _to_training_gate(client, alice)
    remote = snap["interrupt"]["remote"]
    assert remote["workspace_enabled"] is False and "graph_sage" in remote["capable"]
    plan = {"models": ["graph_label_propagation", "graph_sage"], "budget_minutes": 1,
            "where": {"graph_sage": "kaggle"}, "remote_consent": True}
    error = _decide(client, alice, snap, expect=400, plan=plan)                      # 1. workspace switch
    assert "where" in {d["column"] for d in error["error"]["details"]}
    _allow_remote(client, alice)
    error = _decide(client, alice, snap, expect=400, plan={**plan, "remote_consent": False})  # 3. consent
    assert "remote_consent" in {d["column"] for d in error["error"]["details"]}
    error = _decide(client, alice, snap, expect=400, plan={**plan, "where": {"graph_label_propagation": "kaggle"}})
    assert "where.graph_label_propagation" in {d["column"] for d in error["error"]["details"]}
    error = _decide(client, alice, snap, expect=400, plan=plan)                      # 2. own account
    assert error["error"]["code"] == "remote_not_connected"
    assert not fake.uploads


def test_node_gnn_trained_on_the_fake_gpu_and_scored_here(client, register, fake, monkeypatch):
    alice = register()
    _allow_remote(client, alice)
    _connect(client, alice)
    tasks = []
    original = GR.node_package
    monkeypatch.setattr(GR, "node_package", lambda task, *a: (tasks.append(task), original(task, *a))[1])
    snap = _to_training_gate(client, alice)
    done = _decide(client, alice, snap, plan={"models": ["graph_label_propagation", "graph_sage"],
                                              "budget_minutes": 1, "where": {"graph_sage": "kaggle"},
                                              "remote_consent": True})
    assert done["status"] == "completed", done["error"]

    # Uploaded: only training-node labels; the holdout never leaves the server
    (folder,) = fake.uploads.values()
    task = tasks[0]
    sent = set(np.load(folder / "train_idx.npy")) | set(np.load(folder / "val_idx.npy"))
    assert sent <= set(task.train_idx) and not sent & set(task.test_idx)
    assert {p.name for p in folder.iterdir()} == {"config.json", "x.npy", "a_rows.npy", "a_cols.npy", "a_vals.npy",
                                                  "train_idx.npy", "train_y.npy", "val_idx.npy", "val_y.npy"}
    assert all(ref in fake.deleted for ref in list(fake.uploads) + list(fake.runs))   # account cleaned up

    board = {r["algorithm"]: r for r in done["report"]["evaluation"]["leaderboard"]}
    assert board["graph_sage"]["holdout"]["accuracy"] > 0.5
    rows = _candidates(client, alice, done["id"])
    sage = rows["graph_sage"]
    assert sage["params"]["where"] == "kaggle" and sage["params"]["device"] == "cpu"
    result = sage["details"]["remote"]["result"]
    assert result["rescored_here"] and len(result["sha256"]) == 64
    assert set(sage["details"]["remote"]) == {"result"}        # Kaggle refs of the approver stay on the server


def test_link_gnn_never_sees_test_edges(client, register, fake, monkeypatch):
    alice = register()
    _allow_remote(client, alice)
    _connect(client, alice)
    tasks = []
    original = GR.link_package
    monkeypatch.setattr(GR, "link_package", lambda task, *a: (tasks.append(task), original(task, *a))[1])
    snap = _to_training_gate(client, alice, task="link")
    done = _decide(client, alice, snap, plan={"models": ["graph_adamic_adar", "graph_link_sage"], "budget_minutes": 1,
                                              "where": {"graph_link_sage": "kaggle"}, "remote_consent": True})
    assert done["status"] == "completed", done["error"]
    (folder,) = fake.uploads.values()
    task = tasks[0]
    # the same edge, in its stored direction (the graph is directed: u->v and v->u are different links)
    tests = {tuple(p) for p in task.test_pairs[task.test_y == 1].tolist()}
    sent = {tuple(p) for name in ("train_pos", "val_pos") for p in np.load(folder / f"{name}.npy").tolist()}
    assert tests and not tests & sent
    sage = _candidates(client, alice, done["id"])["graph_link_sage"]
    assert sage["status"] == "trained", sage["reason"]
    board = {r["algorithm"]: r for r in done["report"]["evaluation"]["leaderboard"]}
    assert board["graph_link_sage"]["holdout"]["average_precision"] > 0


def test_tampered_weights_are_refused(client, register, fake):
    alice = register()
    _allow_remote(client, alice)
    _connect(client, alice)

    def tamper(out: Path):
        np.savez(out / "weights.npz", s1=np.zeros((3, 3), dtype=np.float32))

    fake.tamper = tamper
    snap = _to_training_gate(client, alice)
    done = _decide(client, alice, snap, plan={"models": ["graph_label_propagation", "graph_sage"],
                                              "budget_minutes": 1, "where": {"graph_sage": "kaggle"},
                                              "remote_consent": True})
    assert done["status"] == "completed", done["error"]       # the other model still wins
    sage = _candidates(client, alice, done["id"])["graph_sage"]
    assert sage["status"] == "failed" and "refused" in sage["reason"]
    assert "graph_sage" not in {r["algorithm"] for r in done["report"]["evaluation"]["leaderboard"]}


def test_runner_reports_each_step_for_the_live_status(tmp_path, fake):
    """Every step is saved with the time it began; the leaderboard shows it, never the refs."""
    from app.services.models import _public_details
    creds = Credentials(kind="api_token", token=ALICE_TOKEN)
    job, saved = _job(tmp_path, {})
    runner.run(fake, creds, job)
    phases = [s["phase"] for s in saved if "phase" in s]
    seen = list(dict.fromkeys(phases))
    assert seen[:3] == ["uploading", "preparing", "starting"] and seen[-1] == "downloading"
    assert all(isinstance(s.get("phase_at"), float) for s in saved if "phase" in s)

    live = _public_details({"remote": {"slug": "mle-x", "job": {**saved[-1], "phase": "queued"}}})
    assert live["remote"]["progress"]["phase"] == "queued"
    assert "kernel_ref" not in str(live) and "dataset_ref" not in str(live) and "mle-x" not in str(live)
    done = _public_details({"remote": {"job": saved[-1], "result": {"device": "T4"}}})
    assert done["remote"] == {"result": {"device": "T4"}}
