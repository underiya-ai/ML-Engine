"""
Fit check: over- and underfitting shown for every trained model, a learning curve for the
best one, and Fix & retrain (a new run that repeats the old answers with corrected settings).
"""

from app.ml import fit_check

from tests.test_training import _csv, _models, _train, _until_training


# --- the verdict ------------------------------------------------------------------------

def test_verdicts_from_train_cv_and_baseline():
    over = fit_check.diagnose("accuracy", 1.0, 0.78, baseline=0.6, cv_std=0.02)
    assert over["verdict"] == "overfitting" and over["severity"] == "strong" and over["fix"] == "overfitting"
    assert over["advice"] and "1" in over["message"]
    under = fit_check.diagnose("accuracy", 0.64, 0.63, baseline=0.62, cv_std=0.01)
    assert under["verdict"] == "underfitting" and under["fix"] == "underfitting"
    good = fit_check.diagnose("accuracy", 0.86, 0.84, baseline=0.6, cv_std=0.02)
    assert good["verdict"] == "good" and good["fix"] is None
    # error metrics: lower is better, the gap is relative to the error itself
    assert fit_check.diagnose("rmse", 9.0, 10.0, baseline=20.0)["verdict"] == "good"
    assert fit_check.diagnose("rmse", 3.0, 10.0, baseline=20.0)["verdict"] == "overfitting"
    # a noisy model: a gap inside the fold-to-fold spread is not called overfitting
    assert fit_check.diagnose("accuracy", 0.9, 0.84, baseline=0.5, cv_std=0.05)["verdict"] == "good"
    assert fit_check.diagnose("accuracy", None, 0.8)["verdict"] == "unknown"


def test_fix_moves_settings_the_right_way():
    specs = [{"name": "max_depth", "kind": "int", "low": 2, "high": 20, "tunable": True},
             {"name": "min_samples_leaf", "kind": "int", "low": 1, "high": 50, "tunable": True},
             {"name": "class_weight", "kind": "choice", "choices": [None, "balanced"], "tunable": True}]
    best = {"max_depth": 18, "min_samples_leaf": 1, "class_weight": None}
    simpler = fit_check.fix_overrides(specs, best, "overfitting")
    assert set(simpler) == {"max_depth", "min_samples_leaf"}       # choices have no direction
    assert simpler["max_depth"]["high"] < 18 and simpler["min_samples_leaf"]["low"] > 1
    stronger = fit_check.fix_overrides(specs, {"max_depth": 3, "min_samples_leaf": 30}, "underfitting")
    assert stronger["max_depth"]["low"] > 3 and stronger["min_samples_leaf"]["high"] < 30
    for spec in (simpler | stronger).values():
        if spec["mode"] == "range":
            assert spec["low"] < spec["high"]


# --- in a real run ----------------------------------------------------------------------

def _noisy(rows=300):
    """Labels with a lot of noise: a deep tree learns the noise by heart."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(__import__("io").StringIO(_csv(rows=rows, seed=11)))
    flip = np.random.default_rng(3).random(rows) < 0.25
    df.loc[flip, "Survived"] = 1 - df.loc[flip, "Survived"]
    return df.to_csv(index=False)


def test_overfitting_tree_is_found_and_fixed(client, register):
    alice = register()
    snap = _until_training(client, alice, _noisy(), "Survived")
    done = _train(client, alice, snap, models=["decision_tree", "logistic_regression"], budget_minutes=1, cv_folds=3,
                  hyperparams={"decision_tree": {"max_depth": {"mode": "fixed", "value": 20},
                                                 "min_samples_leaf": {"mode": "fixed", "value": 1},
                                                 "class_weight": {"mode": "fixed", "value": None}}})
    assert done["status"] == "completed", done
    board = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    tree = board["decision_tree"]["details"]["fit"]
    assert tree["verdict"] == "overfitting", tree
    assert tree["train"] > tree["cv"] and tree["test"] is not None and tree["advice"]
    best = next(m for m in board.values() if m["rank"] == 1)["details"]["fit"]
    curve = best.get("curve") or {}
    assert curve.get("points") and all({"rows", "train", "cv"} <= set(p) for p in curve["points"])
    assert all("curve" not in m["details"]["fit"] for m in board.values() if m["rank"] != 1)

    # the preview says what will change; nothing has started yet
    preview = client.get(f"/api/v1/workflows/{done['id']}/models/decision_tree/fix", headers=alice.headers())
    assert preview.status_code == 200, preview.text
    preview = preview.json()
    assert preview["direction"] == "overfitting" and preview["overrides"]["max_depth"]["high"] < 20

    # a model that fits well has nothing to fix
    good = [a for a, m in board.items() if m["details"]["fit"]["verdict"] not in ("overfitting", "underfitting")]
    for algorithm in good:
        r = client.post(f"/api/v1/workflows/{done['id']}/models/{algorithm}/fix", headers=alice.headers())
        assert r.status_code == 400 and r.json()["error"]["code"] == "nothing_to_fix"

    child = client.post(f"/api/v1/workflows/{done['id']}/models/decision_tree/fix", headers=alice.headers())
    assert child.status_code == 201, child.text
    child = client.get(f"/api/v1/workflows/{child.json()['id']}", headers=alice.headers()).json()
    assert child["status"] == "completed", (child["status"], child["current_step"], child.get("fix_of"))
    fix = child["fix_of"]
    assert fix["parent_id"] == done["id"] and fix["state"] == "finished" and fix["algorithm"] == "decision_tree"
    assert fix["after"] and fix["after"]["gap"] < fix["before"]["gap"]
    assert fix["after_params"]["max_depth"] <= preview["overrides"]["max_depth"]["high"]
    models = _models(client, alice, child["id"])
    assert [m["algorithm"] for m in models] == ["decision_tree"]
    # the original run is untouched
    again = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    assert again["decision_tree"]["params"] == board["decision_tree"]["params"]


def test_fix_needs_a_finished_run(client, register):
    alice = register()
    snap = _until_training(client, alice, _csv(), "Survived")
    r = client.post(f"/api/v1/workflows/{snap['id']}/models/decision_tree/fix", headers=alice.headers())
    assert r.status_code in (404, 409)
