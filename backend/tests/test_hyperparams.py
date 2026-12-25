"""Phase 7H: hyperparameters set by the user (Auto / Manual)."""

import optuna
import pytest

from app.ml import hyperparams as HP
from app.ml.models import ALGORITHMS as TABULAR


def _spec(agent, key, name, problem="classification"):
    return next(s for s in HP.specs_for(agent, key, problem) if s["name"] == name)


def test_every_model_of_every_agent_lists_its_parameters():
    assert [s["name"] for s in HP.specs_for("tabular", "decision_tree", "classification")] == \
        ["max_depth", "min_samples_leaf", "class_weight"]
    assert "epsilon" in [s["name"] for s in HP.specs_for("tabular", "svm", "regression")]
    assert [s["name"] for s in HP.specs_for("timeseries", "ts_sarima")] == ["p", "d", "q", "P", "D", "Q"]
    assert [s["name"] for s in HP.specs_for("anomaly", "ad_lof")] == ["n_neighbors"]
    assert "m_C" in [s["name"] for s in HP.specs_for("nlp", "nlp_tfidf_logreg", "classification")]
    assert {s["name"] for s in HP.specs_for("nlp", "nlp_setfit")} == {"lr", "pairs_per_text", "max_pairs", "batch"}
    assert {s["name"] for s in HP.specs_for("graph", "graph_gcn")} >= {"hidden", "dropout", "lr"}
    assert HP.specs_for("graph", "graph_label_propagation") == []
    depth = _spec("tabular", "xgboost", "max_depth")
    assert (depth["low"], depth["high"]) == (2, 10)                         # the agent's range, read from the code
    assert depth["allowed_low"] <= 2 and depth["allowed_high"] >= 10 and depth["tunable"]


def test_wrong_values_are_refused_with_a_reason():
    specs = HP.specs_for("tabular", "xgboost", "classification")
    cases = [({"max_depth": {"mode": "fixed", "value": 500}}, "between"),
             ({"max_depth": {"mode": "fixed", "value": 4.5}}, "whole number"),
             ({"max_depth": {"mode": "fixed", "value": "8"}}, "number"),
             ({"max_depth": {"mode": "range", "low": 8, "high": 3}}, "above the highest"),
             ({"learning_rate": {"mode": "range", "low": 0, "high": 0.1}}, "between"),
             ({"depth_of_trees": {"mode": "fixed", "value": 3}}, "has no parameter"),
             ({"max_depth": {"mode": "magic"}}, "mode must be")]
    for overrides, text in cases:
        _, errors = HP.validate("xgboost", "XGBoost", overrides, specs)
        assert errors and text in errors[0]["reason"], (overrides, errors)
    gnn = HP.specs_for("graph", "graph_gcn")
    _, errors = HP.validate("graph_gcn", "GCN", {"hidden": {"mode": "range", "low": 16, "high": 64}}, gnn)
    assert "only a fixed value" in errors[0]["reason"]
    rf = HP.specs_for("tabular", "random_forest", "classification")
    clean, errors = HP.validate("random_forest", "RF", {"max_depth": {"mode": "fixed", "value": None},
                                                        "max_features": {"mode": "choices", "values": ["sqrt", 0.5]}}, rf)
    assert not errors and clean["max_depth"] == {"mode": "fixed", "value": None}
    assert clean["max_features"]["values"] == ["sqrt", 0.5]


def test_fixed_values_and_ranges_reach_optuna():
    overrides = {"max_depth": {"mode": "fixed", "value": 7}, "learning_rate": {"mode": "range", "low": 0.05, "high": 0.06},
                 "n_estimators": {"mode": "range", "low": 120, "high": 130}}
    study = optuna.create_study(direction="maximize")
    seen = []

    def objective(trial):
        params = TABULAR["xgboost"].space(HP.OverrideTrial(trial, overrides), "classification")
        seen.append(params)
        return 0.0

    study.optimize(objective, n_trials=12)
    assert all(p["max_depth"] == 7 for p in seen)
    assert all(0.05 <= p["learning_rate"] <= 0.06 and 120 <= p["n_estimators"] <= 130 for p in seen)
    assert "max_depth" not in study.best_trial.params                    # a fixed value is never searched


def test_all_fixed_means_no_tuning_and_sources_say_who():
    specs = HP.specs_for("tabular", "knn", "classification")
    both = {"n_neighbors": {"mode": "fixed", "value": 5}, "weights": {"mode": "fixed", "value": "distance"}}
    assert HP.all_fixed(specs, both) and not HP.all_fixed(specs, {"n_neighbors": both["n_neighbors"]})
    assert HP.sources({"n_neighbors": both["n_neighbors"]}, {"n_neighbors": 5, "weights": "uniform"}) == \
        {"n_neighbors": "user", "weights": "agent"}


def test_plan_only_takes_chosen_models():
    clean, errors = HP.validate_plan({"knn": {"n_neighbors": {"mode": "fixed", "value": 5}}}, ["ridge"],
                                     lambda k: HP.specs_for("tabular", k, "classification"), str)
    assert clean == {} and "not one of the chosen models" in errors[0]["reason"]
    assert HP.validate_plan(None, ["ridge"], lambda k: [], str) == ({}, [])


def test_user_settings_reach_the_gnn():
    import numpy as np
    from app.ml.graph import remote as GR

    assert GR.node_params({"hidden": 16})["hidden"] == 16 and GR.node_params(None)["hidden"] == 64
    assert GR.link_params({"dropout": 0.2})["dropout"] == 0.2 and GR.link_params(None)["dropout"] == 0.0
    from app.ml.graph import train as GT
    assert GT.gnn_params({"hidden": 16, "epochs": 40, "where": "kaggle"}) == {"hidden": 16}
