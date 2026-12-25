"""
Phase 5: training. Leakage-free preparation, the training approval (the user picks the
models), complexity-based shortlist, CV + Optuna within the budget, holdout evaluation,
saved models, an honest recommendation, retry and Stop. Budgets are capped to a few
seconds in tests (TRAINING_BUDGET_CAP_SECONDS).
"""

import io
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.core import llm
from app.core.config import get_settings
from app.jobs import signals
from app.ml import complexity, data as ml_data
from app.workflows import runtime

from tests.helpers import approve_plans

GATES_BEFORE_TRAINING = ("approve_cleaning", "approve_encoding", "approve_scaling")


def _csv(rows=240, seed=7, regression=False) -> str:
    rng = np.random.default_rng(seed)
    pclass = rng.integers(1, 4, rows)
    sex = rng.choice(["male", "female"], rows)
    age = rng.normal(35, 12, rows).round(1)
    age[rng.random(rows) < 0.1] = np.nan
    fare = (80 / pclass + rng.gamma(2, 5, rows)).round(2)
    logit = 1.5 * (sex == "female") - 0.8 * (pclass - 2) + rng.normal(0, 0.7, rows)
    survived = (logit > 0.3).astype(int)
    df = pd.DataFrame({"PassengerId": range(1, rows + 1), "Pclass": pclass, "Sex": sex, "Age": age,
                       "Fare": fare, "Embarked": rng.choice(["S", "C", "Q"], rows)})
    if regression:
        df["Spend"] = (fare * 3 + 20 * (sex == "female") + rng.normal(0, 5, rows)).round(2)
    else:
        df["Survived"] = survived
    return df.to_csv(index=False)


def _until_training(client, alice, csv, target, remove=("PassengerId",)):
    dataset_id = (alice.upload(csv, name="train.csv") if csv else alice.upload()).json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, **({"target_column": target} if target else {})},
                      headers=alice.headers()).json()
    body = {"action": "approve", "columns_to_remove": list(remove)}
    if target is None:
        body["target_column"] = None
    snap = client.post(f"/api/v1/approvals/{run['approval_id']}/decision", json=body,
                       headers=alice.headers()).json()["workflow"]
    while snap["current_step"] in GATES_BEFORE_TRAINING:
        snap = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision", json={"action": "approve"},
                           headers=alice.headers()).json()["workflow"]
    assert snap["current_step"] == "approve_training", snap.get("error")
    return snap


def _train(client, alice, snap, expect=200, **plan):
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", "plan": plan or None}, headers=alice.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


def _models(client, alice, run_id):
    return client.get(f"/api/v1/workflows/{run_id}/models", headers=alice.headers()).json()


# ---------------------------------------------------------------------------

def test_user_picks_models_and_gets_a_leaderboard(client, register):
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    plan = snap["interrupt"]
    assert plan["problem_type"] == "classification" and plan["budget_minutes"] == 10
    assert plan["profile"]["level"] in ("simple", "moderate", "complex") and plan["profile"]["reasons"]
    assert "nonlinearity_gap" in plan["profile"]["signals"]
    options = {m["algorithm"]: m for m in plan["model_options"]}
    assert {"logistic_regression", "xgboost", "lightgbm", "catboost", "svm"} <= set(options)
    assert all(m["selected"] for m in plan["model_options"] if m["suggested"])   # fallback picks every suggested one
    assert plan["metric"] in plan["metrics"]

    done = _train(client, alice, snap, models=["logistic_regression", "decision_tree", "lightgbm"],
                  budget_minutes=1, cv_folds=3, metric="f1_macro")
    assert done["status"] == "completed", done["error"]

    board = _models(client, alice, done["id"])
    assert [m["algorithm"] for m in board if m["status"] == "trained"]
    assert {m["algorithm"] for m in board} == {"logistic_regression", "decision_tree", "lightgbm"}
    ranked = sorted((m for m in board if m["rank"]), key=lambda m: m["rank"])
    assert [m["rank"] for m in ranked] == list(range(1, len(ranked) + 1))
    for m in ranked:
        assert m["metric"] == "f1_macro" and 0 <= m["cv_mean"] <= 1 and m["trials"] >= 1
        assert {"accuracy", "f1_macro", "roc_auc", "confusion_matrix"} <= set(m["test_metrics"])
        assert m["download_available"] and "artifact_key" not in m           # no server paths in the API
    assert ranked[0]["cv_mean"] >= ranked[-1]["cv_mean"]

    report = done["report"]
    assert report["evaluation"]["best"] == ranked[0]["algorithm"]
    assert report["evaluation"]["importance"] and report["evaluation"]["importance"][0]["feature"]
    rec = report["recommendation"]
    assert rec["algorithm"] in {m["algorithm"] for m in ranked}
    assert done["agents"]["recommendation"]["source"] == "fallback"       # no LLM in tests: rules answer

    files = list(Path(get_settings().storage_root).rglob("models/*.joblib"))
    assert any(done["id"] in str(f) for f in files)


def test_training_plan_edits_are_validated(client, register):
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    cases = [
        ({"models": []}, "choose at least one model"),
        ({"models": ["kmeans"]}, "not a classification model"),
        ({"budget_minutes": 0}, "budget must be"),
        ({"cv_folds": 4}, "CV folds"),
        ({"metric": "rmse"}, "metric must be"),
        ({"exclude_columns": ["Survived"]}, "cannot be excluded"),
        ({"features": ["made_up"]}, "not a proposed feature"),
    ]
    for plan, text in cases:
        error = _train(client, alice, snap, expect=400, **plan)["error"]
        assert error["code"] == "invalid_plan"
        assert any(text in d["reason"] for d in error["details"]), (plan, error["details"])
    still = client.get(f"/api/v1/workflows/{snap['id']}", headers=alice.headers()).json()
    assert still["current_step"] == "approve_training" and _models(client, alice, snap["id"]) == []


def test_regression_problem(client, register):
    alice = register()
    snap = _until_training(client, alice, _csv(regression=True), "Spend")
    assert snap["interrupt"]["problem_type"] == "regression" and snap["interrupt"]["metric"] == "rmse"
    done = _train(client, alice, snap, models=["ridge", "hist_gradient_boosting"], budget_minutes=1, cv_folds=3)
    assert done["status"] == "completed", done["error"]
    board = [m for m in _models(client, alice, done["id"]) if m["status"] == "trained"]
    assert board and all(m["cv_mean"] > 0 for m in board)             # RMSE shown positive
    assert all({"rmse", "mae", "r2", "residuals"} <= set(m["test_metrics"]) for m in board)
    best = min(board, key=lambda m: m["cv_mean"])                      # lower RMSE is better
    assert best["rank"] == 1


def test_clustering_without_target(client, register):
    alice = register()
    snap = _until_training(client, alice, _csv(), None, remove=("PassengerId", "Survived"))
    assert snap["interrupt"]["problem_type"] == "clustering"
    done = _train(client, alice, snap, models=["kmeans"], budget_minutes=1)
    assert done["status"] == "completed", done["error"]
    model = _models(client, alice, done["id"])[0]
    assert model["metric"] == "silhouette" and -1 <= model["cv_mean"] <= 1
    assert model["test_metrics"]["clusters"] >= 2


def test_tiny_dataset_skips_training_honestly(client, register):
    alice = register()
    snap = _until_training(client, alice, None, "Survived")             # the 8-row default CSV
    assert "will be skipped" in snap["interrupt"]["warning"]
    done = _train(client, alice, snap)
    assert done["status"] == "completed"
    assert "skipped" in done["report"]["training"] and _models(client, alice, done["id"]) == []


def test_retry_keeps_models_that_already_finished(client, register, monkeypatch):
    import app.agents.tabular.training as training_module

    real = training_module.evaluation

    def broken(state):
        raise RuntimeError("evaluation crashed")

    monkeypatch.setattr(training_module, "evaluation", broken)
    runtime.shutdown()
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    failed = _train(client, alice, snap, models=["logistic_regression", "decision_tree"], budget_minutes=1, cv_folds=3)
    assert failed["status"] == "failed" and "evaluation crashed" in failed["error"]
    before = {m["algorithm"]: (m["cv_mean"], m["trials"]) for m in _models(client, alice, failed["id"])}

    monkeypatch.setattr(training_module, "evaluation", real)
    runtime.shutdown()
    done = client.post(f"/api/v1/workflows/{failed['id']}/retry", headers=alice.headers()).json()
    assert done["status"] == "completed", done["error"]
    after = {m["algorithm"]: (m["cv_mean"], m["trials"]) for m in _models(client, alice, done["id"])}
    assert after == before                                             # nothing was trained again


def test_stop_during_training_keeps_finished_models(client, register, monkeypatch):
    from app.ml import train as train_module

    original = train_module.Trainer._show
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")

    def show_then_stop(self, score):
        signals.request_cancel(snap["id"])                             # Stop pressed after the first model
        return original(self, score)

    monkeypatch.setattr(train_module.Trainer, "_show", show_then_stop)
    done = _train(client, alice, snap, models=["logistic_regression", "decision_tree", "lightgbm"], budget_minutes=1)
    assert done["status"] == "cancelled"
    board = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    assert board["logistic_regression"]["status"] == "trained"
    assert board["lightgbm"]["status"] in ("pending", "training")


def test_recommendation_rejects_invented_numbers_and_outsiders(client, register, monkeypatch):
    answers = {}

    def fake(prompt, model_cls, preferred="groq", sleep=None):
        if model_cls.__name__ not in answers:
            raise llm.LLMNotConfigured("no fake answer")
        return llm.LLMResult(model_cls.model_validate(answers[model_cls.__name__]), "fake", "fake-model", 1)

    monkeypatch.setattr(llm, "complete_json", fake)
    alice = register()
    answers["Recommendation"] = {"algorithm": "decision_tree", "summary": "It scored 0.9999 and is 3x faster.",
                                 "reasons": ["great"], "tradeoffs": []}
    snap = _until_training(client, alice, _csv(), "Survived")
    done = _train(client, alice, snap, models=["logistic_regression", "decision_tree"], budget_minutes=1, cv_folds=3)
    rec = done["agents"]["recommendation"]
    assert rec["source"] == "llm" and rec["rejected"]                  # rejected, rules answer used instead
    assert "0.9999" not in rec["output"]["summary"]


# --- unit level ---------------------------------------------------------------

def _state(tmp_path, csv, approved):
    path = tmp_path / "data.csv"
    path.write_text(csv, encoding="utf-8")
    return SimpleNamespace(workflow_id=str(uuid.uuid4()), file_path=str(path), file_encoding=None,
                           target_column="Survived", review={"columns_to_remove": ["PassengerId"]}, approved=approved)


def test_preprocessing_learns_only_from_the_training_split(tmp_path):
    approved = {"cleaning_plan": {"actions": [{"action": "fill_missing", "column": "Age", "method": "median"}]},
                "encoding_plan": {"actions": [{"column": "Sex", "method": "one_hot"},
                                              {"column": "Embarked", "method": "one_hot"}]},
                "scaling_plan": {"actions": [{"column": "Fare", "method": "standard"}]}}
    state = _state(tmp_path, _csv(rows=400), approved)
    data = ml_data.prepare(state, [], [], "classification")
    pre = ml_data.build_preprocessor(data, approved).fit(data.X_train, data.y_train)

    imputer = pre.named_transformers_["Age"].named_steps["impute"]
    assert imputer.statistics_[0] == pytest.approx(data.X_train["Age"].median())
    full = pd.concat([data.X_train, data.X_test])
    scaler = pre.named_transformers_["Fare"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(data.X_train["Fare"].mean())
    assert scaler.mean_[0] != pytest.approx(full["Fare"].mean(), abs=1e-9)  # the holdout rows were not seen
    assert len(data.X_test) == 80 and not set(data.X_train.index) & set(data.X_test.index)

    again = ml_data.prepare(state, [], [], "classification")          # same workflow -> same split
    assert list(again.X_test.index) == list(data.X_test.index)


def test_shortlist_follows_dataset_size():
    profile = {"level": "complex", "reasons": [], "unit_seconds": 1.0,
               "signals": {"rows": 150_000, "missing_pct": 0, "high_cardinality_columns": 4}}
    items = {i["algorithm"]: i for i in complexity.shortlist(profile, "classification", 5)}
    assert not items["svm"]["suggested"] and "too slow" in items["svm"]["excluded_reason"]
    assert not items["knn"]["suggested"] and not items["random_forest"]["suggested"]
    assert items["lightgbm"]["suggested"] and items["logistic_regression"]["suggested"]
    assert any("categories" in r for r in items["catboost"]["reasons"])
    assert items["svm"]["estimate_seconds"] > items["lightgbm"]["estimate_seconds"]

    small = {**profile, "signals": {**profile["signals"], "rows": 500}}
    assert all(i["suggested"] for i in complexity.shortlist(small, "classification", 5))


def test_text_column_cannot_be_kept_as_text_for_training(client, register):
    alice = register()
    dataset_id = alice.upload(_csv(), name="train.csv").json()["id"]
    run = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, "target_column": "Survived"},
                      headers=alice.headers()).json()
    snap = client.post(f"/api/v1/approvals/{run['approval_id']}/decision",
                       json={"action": "approve", "columns_to_remove": ["PassengerId"]}, headers=alice.headers()).json()["workflow"]
    snap = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision", json={"action": "approve"},
                       headers=alice.headers()).json()["workflow"]
    assert snap["current_step"] == "approve_encoding"
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", "plan": {"actions": [{"column": "Sex", "method": "keep"}]}},
                           headers=alice.headers())
    assert response.status_code == 400
    assert response.json()["error"]["details"][0]["column"] == "Sex"


def test_user_hyperparameters_are_used_and_labelled(client, register):
    """Phase 7H: a fixed value reaches the model and the leaderboard says who set it."""
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    options = {m["algorithm"]: m for m in snap["interrupt"]["model_options"]}
    assert {s["name"] for s in options["decision_tree"]["param_specs"]} >= {"max_depth", "min_samples_leaf"}
    bad = _train(client, alice, snap, expect=400, models=["decision_tree"],
                 hyperparams={"decision_tree": {"max_depth": {"mode": "fixed", "value": 999}}})
    assert any("max_depth" in d["reason"] for d in bad["error"]["details"])
    done = _train(client, alice, snap, models=["decision_tree", "logistic_regression"], budget_minutes=1, cv_folds=3,
                  hyperparams={"decision_tree": {"max_depth": {"mode": "fixed", "value": 3},
                                                 "min_samples_leaf": {"mode": "fixed", "value": 7},
                                                 "class_weight": {"mode": "fixed", "value": None}}})
    assert done["status"] == "completed", done
    board = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    tree = board["decision_tree"]
    assert tree["params"]["max_depth"] == 3 and tree["params"]["min_samples_leaf"] == 7
    assert tree["params_source"]["max_depth"] == "user" and tree["trials"] == 1     # all fixed: not tuned
    assert set(board["logistic_regression"]["params_source"].values()) <= {"agent"}
