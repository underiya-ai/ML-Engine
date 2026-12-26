"""
Phase 10: hyperparameter search away from this server. The portable search, the checks on what
comes back (raw choices replayed through the search space), the runner API (token, claim, data,
progress, Stop, finish) and the whole path for "My computer" and "Kaggle CPU".
"""

import io
import json
import threading
import time
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.ml import search
from app.models import ComputeRunner, RunnerTask
from app.services import runner_bundle, runners
from app.services.remote_gpu.fake import FakeProvider


def _data(rows=120, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows),
                      "c": rng.choice(["x", "y", "z"], rows)})
    y = pd.Series((X["a"] + rng.normal(0, 0.5, rows) > 0).astype(int))
    return SimpleNamespace(problem_type="classification", X_train=X, y_train=y, classes=[0, 1], numeric=["a", "b"],
                           categorical={"c": "one_hot"}, new_features=[], seed=3)


def _spec(models=("logistic_regression", "decision_tree"), budget=3, hyperparams=None):
    return search.make_spec(_data(), {}, list(models), "accuracy", 3, budget, hyperparams or {})


def test_search_runs_from_files_and_results_are_rebuilt_here(tmp_path):
    spec = _spec(hyperparams={"decision_tree": {"max_depth": {"mode": "range", "low": 2, "high": 4}}})
    search.write_inputs(tmp_path, _data(), spec)
    assert set(pd.read_parquet(tmp_path / "train.parquet").columns) == {"a", "b", "c", search.TARGET}
    seen = []
    results = search.run(tmp_path, 1, lambda *a, **k: None, seen.append, lambda: None)
    assert {r["algorithm"] for r in results} == {"logistic_regression", "decision_tree"} and seen
    json.dumps(results)                                            # what a runner sends is plain JSON
    for item in results:
        result = search.check_result(spec, item)
        assert result.status == "trained" and result.best is not None
        if item["raw"]:
            assert result.params                                   # rebuilt here from the raw choices
    tree = next(r for r in results if r["algorithm"] == "decision_tree")
    if tree["raw"]:
        assert 2 <= search.check_result(spec, tree).params["max_depth"] <= 4


def test_returned_choices_outside_the_search_space_are_refused():
    spec = _spec(hyperparams={"decision_tree": {"max_depth": {"mode": "range", "low": 2, "high": 4}}})
    good = {"algorithm": "decision_tree", "status": "trained", "best": 0.8, "baseline": 0.7, "best_std": 0.01,
            "trials": 3, "seconds": 1.0, "raw": None}
    assert search.check_result(spec, good).params == {}            # the baseline fit: defaults
    tree_raw = dict(search.check_result(spec, {**good, "raw": _raw_for(spec, "decision_tree")}).raw)

    bad = [
        {**good, "algorithm": "xgboost"},                          # not in the approved plan
        {**good, "status": "great"},
        {**good, "best": float("nan")},
        {**good, "best": None},
        {**good, "trials": -1},
        {**good, "raw": {**tree_raw, "max_depth": 40}},            # outside the user's range
        {**good, "raw": {**tree_raw, "n_jobs": 64}},               # a parameter the space never asks for
        {**good, "raw": {k: v for k, v in tree_raw.items() if k != "max_depth"}},
        {**good, "raw": {**tree_raw, "max_depth": "4"}},
        "not an object",
    ]
    for item in bad:
        with pytest.raises(ValueError):
            search.check_result(spec, item)


def _raw_for(spec, algorithm):
    """A valid set of raw choices: what Optuna would suggest at the low end of every range."""
    from app.ml import hyperparams as H
    from app.ml.models import ALGORITHMS

    class Low:
        def __init__(self):
            self.params = {}

        def suggest_int(self, name, low, high, step=1, log=False):
            self.params[name] = low
            return low

        def suggest_float(self, name, low, high, *, step=None, log=False):
            self.params[name] = low
            return low

        def suggest_categorical(self, name, choices):
            self.params[name] = choices[0]
            return choices[0]

    trial = Low()
    ALGORITHMS[algorithm].space(H.OverrideTrial(trial, spec["plan"]["hyperparams"].get(algorithm)), spec["problem_type"])
    return trial.params


def test_runner_zip_holds_the_program_and_the_same_search_code():
    data = runner_bundle.build_zip("https://ml.example.com")
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert {"MLEngineRunner/mlengine_runner.py", "MLEngineRunner/setup.ps1", "MLEngineRunner/requirements.txt",
            "MLEngineRunner/runner.json", "MLEngineRunner/code/app/ml/search.py"} <= names
    z = zipfile.ZipFile(io.BytesIO(data))
    assert json.loads(z.read("MLEngineRunner/runner.json")) == {"server": "https://ml.example.com"}
    assert "scikit-learn==" in z.read("MLEngineRunner/requirements.txt").decode()
    assert not any(n.endswith((".env", ".pyc")) or "secret" in n.lower() for n in names)


# --- the runner API --------------------------------------------------------------------------------

def _runner(client, user, name="Home laptop"):
    response = client.post("/api/v1/runners", json={"name": name}, headers=user.headers())
    assert response.status_code == 201, response.text
    return response.json()


def _as_runner(token):
    return {"X-Runner-Token": token}


def _task(user_email, tmp_path, workflow_id=None):
    """A queued task of the user's organization, as a training would create it."""
    from sqlalchemy import select
    from app.models import OrganizationMember, User, Workflow

    with get_sessionmaker()() as db:
        user = db.scalar(select(User).where(User.email == user_email))
        member = db.scalar(select(OrganizationMember).where(OrganizationMember.user_id == user.id))
        workflow = db.scalar(select(Workflow).where(Workflow.organization_id == member.organization_id))
        folder = Path(get_settings().storage_root) / "runner-test" / uuid.uuid4().hex[:8]
        spec = _spec()
        search.write_inputs(folder, _data(), spec)
        key = folder.resolve().relative_to(Path(get_settings().storage_root).resolve()).as_posix()
        task = runners.get_or_create_task(db, organization_id=member.organization_id, workflow_id=workflow.id,
                                          user_id=user.id, target="test", spec=spec, data_key=key)
        db.commit()
        return task.id


def test_runner_token_claim_progress_stop_and_finish(client, register, tmp_path):
    from tests.test_training import _csv, _until_training

    alice, bob = register(), register()
    _until_training(client, alice, _csv(), "Survived")              # alice has a workflow to attach a task to
    created = _runner(client, alice)
    token = created["token"]
    assert token.startswith("mlr_") and created["runner"]["online"] is False
    listed = client.get("/api/v1/runners", headers=alice.headers()).json()
    assert [r["name"] for r in listed] == ["Home laptop"] and "token" not in listed[0]
    assert client.get("/api/v1/runners", headers=bob.headers()).json() == []

    assert client.post("/api/v1/runner/claim", headers=_as_runner("mlr_wrong")).status_code == 401
    hello = client.post("/api/v1/runner/hello", json={"info": {"cpus": 8, "python": "3.12.1", "evil": "x" * 9999}},
                        headers=_as_runner(token)).json()
    assert hello["online"] and hello["info"] == {"cpus": 8, "python": "3.12.1"}
    assert client.post("/api/v1/runner/claim", headers=_as_runner(token)).status_code == 204

    task_id = _task(alice.user["email"], tmp_path)
    bob_token = _runner(client, bob)["token"]
    assert client.post("/api/v1/runner/claim", headers=_as_runner(bob_token)).status_code == 204   # not bob's
    claimed = client.post("/api/v1/runner/claim", headers=_as_runner(token)).json()
    assert claimed["id"] == str(task_id) and claimed["spec"]["plan"]["models"]
    assert client.get(f"/api/v1/runner/tasks/{task_id}/data", headers=_as_runner(bob_token)).status_code == 404
    data = client.get(f"/api/v1/runner/tasks/{task_id}/data", headers=_as_runner(token))
    assert data.status_code == 200 and len(pd.read_parquet(io.BytesIO(data.content))) == 120

    progress = client.post(f"/api/v1/runner/tasks/{task_id}/progress", headers=_as_runner(token),
                           json={"lines": [{"message": "trial 1"}], "results": [{"algorithm": "decision_tree"}]})
    assert progress.json() == {"cancel": False}
    with get_sessionmaker()() as db:
        db.get(RunnerTask, task_id).cancel_requested = True
        db.commit()
    assert client.post(f"/api/v1/runner/tasks/{task_id}/progress", headers=_as_runner(token),
                       json={"lines": []}).json() == {"cancel": True}
    finish = client.post(f"/api/v1/runner/tasks/{task_id}/finish", headers=_as_runner(token),
                         json={"results": [], "error": "stopped by the user"})
    assert finish.status_code == 200
    with get_sessionmaker()() as db:
        task = db.get(RunnerTask, task_id)
        assert task.status == "failed" and task.error == "stopped by the user"

    assert client.delete(f"/api/v1/runners/{created['runner']['id']}", headers=bob.headers()).status_code == 404
    assert client.delete(f"/api/v1/runners/{created['runner']['id']}", headers=alice.headers()).status_code == 204
    assert client.post("/api/v1/runner/claim", headers=_as_runner(token)).status_code == 401
    with get_sessionmaker()() as db:
        stored = db.get(ComputeRunner, uuid.UUID(created["runner"]["id"]))
        assert stored.token_hash != token and token not in json.dumps(stored.info)


def test_a_silent_runner_gives_its_task_back(client, register, tmp_path, monkeypatch):
    from tests.test_training import _csv, _until_training

    alice = register()
    _until_training(client, alice, _csv(), "Survived")
    token = _runner(client, alice)["token"]
    task_id = _task(alice.user["email"], tmp_path)
    assert client.post("/api/v1/runner/claim", headers=_as_runner(token)).status_code == 200
    monkeypatch.setattr(runners, "STALE_SECONDS", 0)
    time.sleep(0.05)
    again = client.post("/api/v1/runner/claim", headers=_as_runner(token)).json()
    assert again["id"] == str(task_id)                             # re-queued, then claimed again
    with get_sessionmaker()() as db:
        assert db.get(RunnerTask, task_id).attempts == 2


# --- the whole path ----------------------------------------------------------------------------------

def _fake_runner(token, stop):
    """What the runner program does, through the same service functions as the HTTP routes."""
    from app.ml import search as portable

    def loop():
        while not stop.is_set():
            with get_sessionmaker()() as db:
                runner = runners.authenticate(db, token)
                task = runners.claim(db, runner)
                db.commit()
                if task is None:
                    time.sleep(0.05)
                    continue
                task_id, spec, path = task.id, task.spec, runners.data_file(task)
            work = Path(get_settings().storage_root) / "fake-runner" / str(task_id)
            work.mkdir(parents=True, exist_ok=True)
            (work / portable.SPEC_FILE).write_text(json.dumps(spec), encoding="utf-8")
            (work / portable.DATA_FILE).write_bytes(path.read_bytes())
            results = portable.run(work, 1, lambda *a, **k: None, lambda r: None, lambda: None)
            with get_sessionmaker()() as db:
                runner = runners.authenticate(db, token)
                runners.finish(db, runners.task_of(db, runner, task_id), results, None)
                db.commit()
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def test_my_computer_searches_and_the_server_scores(client, register, monkeypatch):
    from app.agents.tabular import away
    from tests.test_remote_gpu import _allow_remote
    from tests.test_training import _csv, _models, _train, _until_training

    monkeypatch.setattr(away, "POLL_SECONDS", 0.05)
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    remote = snap["interrupt"]["remote"]
    assert [o["value"] for o in remote["options"]] == ["local", "kaggle"] and remote["workspace_enabled"] is False
    plan = {"models": ["logistic_regression", "decision_tree"], "budget_minutes": 1, "cv_folds": 3,
            "metric": "accuracy", "where": {"decision_tree": "local"}}
    off = _train(client, alice, snap, expect=400, **plan)
    assert any("Remote GPU" in d["reason"] or "admin" in d["reason"] for d in off["error"]["details"])
    _allow_remote(client, alice)
    no_runner = _train(client, alice, snap, expect=400, **plan)
    assert no_runner["error"]["code"] == "no_runner"

    token = _runner(client, alice)["token"]
    stop = threading.Event()
    _fake_runner(token, stop)
    try:
        done = _train(client, alice, snap, **plan)
    finally:
        stop.set()
    assert done["status"] == "completed", done.get("error")
    board = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    tree = board["decision_tree"]
    assert tree["status"] == "trained" and tree["details"]["away"]["where"] == "local"
    assert tree["cv_mean"] is not None and tree["test_metrics"].get("accuracy") is not None   # scored here
    assert board["logistic_regression"]["status"] == "trained" and "away" not in (board["logistic_regression"]["details"] or {})
    with get_sessionmaker()() as db:
        from sqlalchemy import select
        task = db.scalar(select(RunnerTask).where(RunnerTask.workflow_id == uuid.UUID(done["id"])))
        assert task.status == "done" and "holdout" not in json.dumps(task.spec)
        assert task.spec["rows"] < 240                              # the training split only


def test_kaggle_cpu_search_is_checked_and_scored_here(client, register, monkeypatch):
    from app.agents.tabular import away
    from app.api.v1 import connections as connections_api
    from tests.test_remote_gpu import _allow_remote, _connect
    from tests.test_training import _csv, _models, _train, _until_training

    provider = FakeProvider()
    monkeypatch.setattr(away, "get_provider", lambda: provider)
    monkeypatch.setattr(connections_api, "get_provider", lambda: provider)
    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    alice = register()
    _allow_remote(client, alice)
    _connect(client, alice)
    snap = _until_training(client, alice, _csv(), "Survived")
    plan = {"models": ["lightgbm", "logistic_regression"], "budget_minutes": 1, "cv_folds": 3, "metric": "accuracy",
            "where": {"lightgbm": "kaggle"}}
    error = _train(client, alice, snap, expect=400, **plan)
    assert any("tick the box" in d["reason"] for d in error["error"]["details"])
    done = _train(client, alice, snap, **plan, remote_consent=True)
    assert done["status"] == "completed", done.get("error")
    board = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    lgbm = board["lightgbm"]
    assert lgbm["status"] == "trained" and lgbm["details"]["remote"]["where"] == "kaggle_cpu"
    assert lgbm["test_metrics"].get("accuracy") is not None
    assert len(provider.runs) == 1 and not any(r["gpu"] for r in provider.runs.values())   # CPU only
    assert provider.deleted


# --- time series (Phase 10b) ---------------------------------------------------------------------

def _ts_train(days=160):
    from app.ml.timeseries import models as ts_models
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    values = 50 + 0.2 * np.arange(days) + 8 * np.sin(np.arange(days) * 2 * np.pi / 7)
    series = pd.Series(values, index=index).asfreq("D")
    ctx = ts_models.Context(freq_alias="D", season=7, calendar=("dayofweek",), trend=True, seed=3, n_jobs=1,
                            length=days, horizon=7)
    return series, ctx


def test_time_series_search_runs_from_files_and_results_are_rebuilt_here(tmp_path):
    series, ctx = _ts_train()
    models = ["ts_naive", "ts_ridge_lags", "ts_ets"]
    spec = search.make_ts_spec(series, ctx, models, "mase", 2, 4, {})
    search.write_ts_inputs(tmp_path, series, spec)
    assert json.loads((tmp_path / search.SPEC_FILE).read_text())["agent"] == "timeseries"
    results = search.run(tmp_path, 1, lambda *a, **k: None, lambda r: None, lambda: None)
    assert {r["algorithm"] for r in results} == set(models)
    for item in results:
        checked = search.check_result(spec, item)
        assert checked.status == item["status"]
        if checked.status == "trained":
            assert checked.best == item["best"] and isinstance(checked.params, dict)

    ridge = {"algorithm": "ts_ridge_lags", "status": "trained", "best": -0.5, "trials": 3, "seconds": 1.0}
    assert search.check_result(spec, {**ridge, "raw": {"alpha": 2.0, "difference": True}}).params == \
        {"alpha": 2.0, "difference": True}
    for raw in ({"alpha": 1e6, "difference": True}, {"alpha": 2.0}, {"alpha": 2.0, "difference": "yes"},
                {"alpha": 2.0, "difference": True, "__import__": 1}):
        with pytest.raises(ValueError):
            search.check_result(spec, {**ridge, "raw": raw})
    with pytest.raises(ValueError):           # a model with nothing to tune cannot return tuned choices
        search.check_result(spec, {"algorithm": "ts_naive", "status": "trained", "best": -1.0, "raw": {"x": 1}})
    with pytest.raises(ValueError):           # a model that was not in the plan
        search.check_result(spec, {**ridge, "algorithm": "ts_sarima", "raw": None})


def test_runner_zip_holds_the_time_series_code():
    files = zipfile.ZipFile(io.BytesIO(runner_bundle.build_zip("https://ml.example.org"))).namelist()
    for path in ("app/ml/timeseries/__init__.py", "app/ml/timeseries/models.py", "app/ml/timeseries/backtest.py",
                 "app/ml/timeseries/series.py"):
        assert f"MLEngineRunner/code/{path}" in files
    assert "statsmodels==" in runner_bundle.requirements()


def _ts_models(client, user, workflow_id):
    response = client.get(f"/api/v1/workflows/{workflow_id}/models", headers=user.headers())
    assert response.status_code == 200, response.text
    return {m["algorithm"]: m for m in response.json()}


def test_forecasts_searched_on_my_computer_are_scored_here(client, register, monkeypatch):
    from app.agents.tabular import away
    from tests.test_remote_gpu import _allow_remote
    from tests.test_timeseries import _decide, _until_training

    monkeypatch.setattr(away, "POLL_SECONDS", 0.05)
    alice = register()
    _, snap = _until_training(client, alice)
    remote = snap["interrupt"]["remote"]
    assert [o["value"] for o in remote["options"]] == ["local", "kaggle"]
    assert "ts_ridge_lags" in remote["capable"] and "ts_naive" not in remote["capable"]
    plan = {"models": ["ts_naive", "ts_ridge_lags"], "budget_minutes": 1, "backtest_windows": 2,
            "where": {"ts_ridge_lags": "local"}}
    _allow_remote(client, alice)
    refused = _decide(client, alice, snap, expect=400, plan={**plan, "where": {"ts_naive": "local"}})
    assert any("tunable" in d["reason"] for d in refused["error"]["details"])
    no_runner = _decide(client, alice, snap, expect=400, plan=plan)
    assert no_runner["error"]["code"] == "no_runner"

    token = _runner(client, alice)["token"]
    stop = threading.Event()
    _fake_runner(token, stop)
    try:
        done = _decide(client, alice, snap, plan=plan)
    finally:
        stop.set()
    assert done["status"] == "completed", done.get("error")
    board = _ts_models(client, alice, done["id"])
    ridge = board["ts_ridge_lags"]
    assert ridge["status"] == "trained" and ridge["details"]["away"]["where"] == "local"
    assert ridge["test_metrics"].get("mase") is not None and "interval_widths" in ridge["details"]   # scored here
    assert "away" not in (board["ts_naive"]["details"] or {})
    with get_sessionmaker()() as db:
        from sqlalchemy import select
        task = db.scalar(select(RunnerTask).where(RunnerTask.workflow_id == uuid.UUID(done["id"])))
        assert task.status == "done" and task.target == "timeseries_search"
        assert task.spec["rows"] == 200 - 7                           # the holdout never leaves


def test_forecasts_searched_on_kaggle_cpu_are_scored_here(client, register, monkeypatch):
    from app.agents.tabular import away
    from app.api.v1 import connections as connections_api
    from tests.test_remote_gpu import _allow_remote, _connect
    from tests.test_timeseries import _decide, _until_training

    provider = FakeProvider()
    monkeypatch.setattr(away, "get_provider", lambda: provider)
    monkeypatch.setattr(connections_api, "get_provider", lambda: provider)
    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    alice = register()
    _allow_remote(client, alice)
    _connect(client, alice)
    _, snap = _until_training(client, alice)
    plan = {"models": ["ts_naive", "ts_ets"], "budget_minutes": 1, "backtest_windows": 2,
            "where": {"ts_ets": "kaggle"}}
    error = _decide(client, alice, snap, expect=400, plan=plan)
    assert any("tick the box" in d["reason"] for d in error["error"]["details"])
    done = _decide(client, alice, snap, plan={**plan, "remote_consent": True})
    assert done["status"] == "completed", done.get("error")
    ets = _ts_models(client, alice, done["id"])["ts_ets"]
    assert ets["status"] == "trained" and ets["details"]["remote"]["where"] == "kaggle_cpu"
    assert ets["test_metrics"].get("mase") is not None
    assert len(provider.runs) == 1 and not any(r["gpu"] for r in provider.runs.values())


def test_turning_remote_on_after_the_gate_opened_shows_at_once(client, register):
    from tests.test_remote_gpu import _allow_remote
    from tests.test_training import _csv, _until_training

    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    assert snap["interrupt"]["remote"]["workspace_enabled"] is False
    _allow_remote(client, alice)                         # the admin turns it on while the gate waits
    again = client.get(f"/api/v1/workflows/{snap['id']}", headers=alice.headers()).json()
    assert again["interrupt"]["remote"]["workspace_enabled"] is True
    assert again["interrupt"]["remote"]["off_reason"] is None
    detail = client.get(f"/api/v1/approvals/{snap['approval_id']}", headers=alice.headers()).json()
    assert detail["payload"]["remote"]["workspace_enabled"] is True
