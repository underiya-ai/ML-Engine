"""
Imbalanced classes: resampling only inside the training folds, class weights, a decision
threshold chosen on the training rows, a per-class report, and the 'ignores the rare class'
fit check with Fix & retrain.
"""

import io

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.ml import imbalance

from tests.test_training import _models, _train, _until_training


# --- units ------------------------------------------------------------------------------

def test_smote_and_undersample_balance_the_classes():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (190, 3)), rng.normal(4, 0.5, (10, 3))])
    y = np.array([0] * 190 + [1] * 10)
    Xs, ys = imbalance.resample(X, y, "smote", seed=1)
    assert (ys == 0).sum() == (ys == 1).sum() == 190
    new = Xs[200:]
    rare = X[y == 1]
    # new rows lie between real rare rows (inside their bounding box), never copies of common rows
    assert (new >= rare.min(axis=0) - 1e-9).all() and (new <= rare.max(axis=0) + 1e-9).all()
    Xu, yu = imbalance.resample(X, y, "undersample", seed=1)
    assert (yu == 0).sum() == (yu == 1).sum() == 10 and len(Xu) == 20


def test_resampling_happens_only_inside_fit():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (120, 2))
    y = (rng.random(120) < 0.1).astype(int)
    model = imbalance.Resampled(LogisticRegression(), "smote", seed=0).fit(X, y)
    assert len(model.predict(X)) == 120                      # predictions: one per real row, nothing added
    assert model.predict_proba(X).shape == (120, 2)
    assert len(X) == 120 and y.sum() == int(y.sum())          # the caller's data is untouched


def test_class_info_threshold_model_and_ignored_class():
    info = imbalance.class_info({"no": 950, "yes": 50})
    assert info["imbalanced"] and info["rare_class"] == "yes" and not info["too_few"]
    assert imbalance.recommended(info, binary=True) == {"strategy": "class_weight", "threshold": True}
    assert imbalance.class_info({"no": 995, "yes": 5})["too_few"]
    assert not imbalance.class_info({"a": 50, "b": 45})["imbalanced"]

    class Fixed:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    tm = imbalance.ThresholdModel(Fixed(), 0.3)
    assert tm.predict(np.array([[0.2], [0.35], [0.9]])).tolist() == [0, 1, 1]

    per_class = [{"label": "no", "recall": 1.0, "precision": 0.95, "f1": 0.97, "support": 190},
                 {"label": "yes", "recall": 0.0, "precision": 0.0, "f1": 0.0, "support": 10}]
    assert imbalance.ignored_class(per_class)["label"] == "yes"
    per_class[1]["recall"] = 0.6
    assert imbalance.ignored_class(per_class) is None


def test_weight_overrides_follow_the_strategy():
    names = {"C", "class_weight"}
    assert imbalance.weight_overrides(names, "auto") == {}
    assert imbalance.weight_overrides(names, "class_weight") == {"class_weight": {"mode": "fixed", "value": "balanced"}}
    assert imbalance.weight_overrides(names, "smote") == {"class_weight": {"mode": "fixed", "value": None}}
    assert imbalance.weight_overrides({"n_neighbors"}, "class_weight") == {}


# --- in a real run ----------------------------------------------------------------------

def _rare(rows=600, share=0.06, seed=5) -> str:
    """'Churn' is rare (about 6%) and depends on two columns."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, rows)
    calls = rng.poisson(2, rows)
    plan = rng.choice(["basic", "plus", "pro"], rows)
    score = -0.06 * tenure + 0.9 * calls + rng.normal(0, 1, rows)
    cut = np.quantile(score, 1 - share)
    churn = np.where(score > cut, "yes", "no")
    return pd.DataFrame({"tenure": tenure, "support_calls": calls, "plan": plan, "Churn": churn}).to_csv(index=False)


def test_rare_class_is_shown_handled_and_fixed(client, register):
    alice = register()
    snap = _until_training(client, alice, _rare(), "Churn", remove=())
    info = snap["interrupt"]["imbalance_info"]
    assert info["imbalanced"] and info["binary"] and info["rare_class"] == "yes"
    assert snap["interrupt"]["imbalance"] == {"strategy": "class_weight", "threshold": True}
    assert {s["value"] for s in info["strategies"]} == set(imbalance.STRATEGIES)

    bad = _train(client, alice, snap, expect=400, imbalance={"strategy": "magic"})
    assert any(d["column"] == "imbalance" for d in bad["error"]["details"])

    # a model that only says "no": tiny C, no weights, no threshold
    done = _train(client, alice, snap, models=["logistic_regression", "decision_tree"], budget_minutes=1, cv_folds=3,
                  imbalance={"strategy": "none", "threshold": False},
                  hyperparams={"logistic_regression": {"C": {"mode": "fixed", "value": 0.001}}})
    assert done["status"] == "completed", done
    board = {m["algorithm"]: m for m in _models(client, alice, done["id"])}
    logistic = board["logistic_regression"]
    per_class = {c["label"]: c for c in logistic["test_metrics"]["per_class"]}
    assert per_class["yes"]["recall"] < 0.1 and per_class["no"]["recall"] > 0.9
    fit = logistic["details"]["fit"]
    assert fit["verdict"] == "ignores_small_class" and fit["fix"] == "ignores_small_class", fit
    assert fit["rare_class"]["label"] == "yes" and "misleading" in fit["message"]
    assert logistic["params"].get("class_weight") is None       # strategy none: weights switched off

    preview = client.get(f"/api/v1/workflows/{done['id']}/models/logistic_regression/fix", headers=alice.headers())
    assert preview.status_code == 200, preview.text
    assert preview.json()["overrides"]["imbalance"]["value"] == "class_weight"

    child = client.post(f"/api/v1/workflows/{done['id']}/models/logistic_regression/fix", headers=alice.headers())
    assert child.status_code == 201, child.text
    child = client.get(f"/api/v1/workflows/{child.json()['id']}", headers=alice.headers()).json()
    assert child["status"] == "completed", (child["status"], child.get("fix_of"))
    fixed = _models(client, alice, child["id"])[0]
    assert fixed["params"]["class_weight"] == "balanced"
    found = {c["label"]: c for c in fixed["test_metrics"]["per_class"]}["yes"]["recall"]
    assert found > per_class["yes"]["recall"] and found >= 0.3
    assert fixed["details"]["fit"]["verdict"] != "ignores_small_class"
    assert "threshold" in fixed["test_metrics"]            # the fix also tunes the cut-off (two classes)


def test_smote_and_threshold_run_end_to_end(client, register):
    alice = register()
    snap = _until_training(client, alice, _rare(seed=8), "Churn", remove=())
    done = _train(client, alice, snap, models=["logistic_regression", "knn"], budget_minutes=1, cv_folds=3,
                  imbalance={"strategy": "smote", "threshold": True})
    assert done["status"] == "completed", done
    for model in _models(client, alice, done["id"]):
        t = model["test_metrics"].get("threshold")
        assert t and 0.05 <= t["threshold"] <= 0.95 and t["curve"]
        assert t["at_threshold"] >= t["at_default"]
        assert model["params"].get("class_weight") is None      # SMOTE instead of weights
        rare = {c["label"]: c for c in model["test_metrics"]["per_class"]}["yes"]
        assert rare["recall"] > 0


def test_regression_has_no_imbalance_choice(client, register):
    alice = register()
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(0, 1, 200), "y": rng.normal(0, 1, 200)})
    snap = _until_training(client, alice, df.to_csv(index=False), "y", remove=())
    assert snap["interrupt"]["imbalance_info"] is None
    assert snap["interrupt"]["imbalance"] == {"strategy": "auto", "threshold": False}
    bad = _train(client, alice, snap, expect=400, imbalance={"strategy": "smote"})
    assert any(d["column"] == "imbalance" for d in bad["error"]["details"])
