"""
Algorithm registry: what each model is for, how to build it, and its Optuna search space.
The search spaces are fixed in code; an LLM never writes hyperparameters.
"""

from dataclasses import dataclass
from typing import Callable

from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass(frozen=True)
class Algorithm:
    key: str
    label: str
    problems: tuple[str, ...]
    family: str                 # linear | tree | ensemble | boosting | kernel | neighbors | clustering
    cost: float                 # relative fit cost on the same data (HistGB = 1)
    scaling: str                # how cost grows with rows: linear | nlogn | quadratic
    max_rows: int | None        # above this the rules leave it out (the user may still pick it)
    build: Callable[[str, dict, int, int, int], object]   # (problem, params, seed, n_jobs, n_classes)
    space: Callable[[object, str], dict]                    # (optuna trial, problem) -> params


def _logistic(problem, p, seed, n_jobs, n_classes):
    # sklearn 1.10: alpha (= 1 / C) replaces C; the search space still explores C
    return LogisticRegression(alpha=1.0 / p.get("C", 1.0), class_weight=p.get("class_weight"), max_iter=2000)


def _ridge(problem, p, seed, n_jobs, n_classes):
    return Ridge(alpha=p.get("alpha", 1.0), random_state=seed)


def _tree(problem, p, seed, n_jobs, n_classes):
    kwargs = dict(max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf", 1), random_state=seed)
    if problem == "classification":
        return DecisionTreeClassifier(class_weight=p.get("class_weight"), **kwargs)
    return DecisionTreeRegressor(**kwargs)


def _forest(problem, p, seed, n_jobs, n_classes):
    kwargs = dict(n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth"),
                  min_samples_leaf=p.get("min_samples_leaf", 1), max_features=p.get("max_features", "sqrt"),
                  n_jobs=n_jobs, random_state=seed)
    if problem == "classification":
        return RandomForestClassifier(class_weight=p.get("class_weight"), **kwargs)
    return RandomForestRegressor(**kwargs)


def _hist_gb(problem, p, seed, n_jobs, n_classes):
    kwargs = dict(learning_rate=p.get("learning_rate", 0.1), max_leaf_nodes=p.get("max_leaf_nodes", 31),
                  min_samples_leaf=p.get("min_samples_leaf", 20), l2_regularization=p.get("l2", 0.0),
                  max_iter=p.get("max_iter", 200), random_state=seed)
    if problem == "classification":
        return HistGradientBoostingClassifier(class_weight=p.get("class_weight"), **kwargs)
    return HistGradientBoostingRegressor(**kwargs)


def _svm(problem, p, seed, n_jobs, n_classes):
    if problem == "classification":
        # No probability=True (deprecated in sklearn 1.9): ROC AUC uses decision_function instead
        return SVC(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), class_weight=p.get("class_weight"),
                   random_state=seed)
    return SVR(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), epsilon=p.get("epsilon", 0.1))


def _knn(problem, p, seed, n_jobs, n_classes):
    kwargs = dict(n_neighbors=p.get("n_neighbors", 5), weights=p.get("weights", "uniform"), n_jobs=n_jobs)
    return KNeighborsClassifier(**kwargs) if problem == "classification" else KNeighborsRegressor(**kwargs)


def _xgboost(problem, p, seed, n_jobs, n_classes):
    import xgboost

    kwargs = dict(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.1),
                  max_depth=p.get("max_depth", 6), subsample=p.get("subsample", 1.0),
                  colsample_bytree=p.get("colsample_bytree", 1.0), reg_lambda=p.get("reg_lambda", 1.0),
                  min_child_weight=p.get("min_child_weight", 1.0), n_jobs=n_jobs, random_state=seed,
                  verbosity=0, tree_method="hist")
    if problem == "classification":
        return xgboost.XGBClassifier(scale_pos_weight=p.get("scale_pos_weight", 1.0) if n_classes == 2 else None,
                                     **kwargs)
    return xgboost.XGBRegressor(**kwargs)


def _lightgbm(problem, p, seed, n_jobs, n_classes):
    import lightgbm

    kwargs = dict(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.1),
                  num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 20),
                  subsample=p.get("subsample", 1.0), subsample_freq=1 if p.get("subsample", 1.0) < 1 else 0,
                  colsample_bytree=p.get("colsample_bytree", 1.0), reg_lambda=p.get("reg_lambda", 0.0),
                  n_jobs=n_jobs, random_state=seed, verbose=-1)
    if problem == "classification":
        return lightgbm.LGBMClassifier(class_weight=p.get("class_weight"), **kwargs)
    return lightgbm.LGBMRegressor(**kwargs)


def _catboost(problem, p, seed, n_jobs, n_classes):
    import catboost

    kwargs = dict(iterations=p.get("iterations", 300), learning_rate=p.get("learning_rate", 0.1),
                  depth=p.get("depth", 6), l2_leaf_reg=p.get("l2_leaf_reg", 3.0), random_seed=seed,
                  thread_count=n_jobs, verbose=0, allow_writing_files=False)  # never writes catboost_info/
    if problem == "classification":
        return catboost.CatBoostClassifier(auto_class_weights=p.get("auto_class_weights"), **kwargs)
    return catboost.CatBoostRegressor(**kwargs)


def _kmeans(problem, p, seed, n_jobs, n_classes):
    return KMeans(n_clusters=p.get("n_clusters", 3), n_init=10, random_state=seed)


def _gmm(problem, p, seed, n_jobs, n_classes):
    return GaussianMixture(n_components=p.get("n_clusters", 3), covariance_type=p.get("covariance", "full"),
                           random_state=seed)


def _agglomerative(problem, p, seed, n_jobs, n_classes):
    return AgglomerativeClustering(n_clusters=p.get("n_clusters", 3), linkage=p.get("linkage", "ward"))


def _dbscan(problem, p, seed, n_jobs, n_classes):
    return DBSCAN(eps=p.get("eps", 0.5), min_samples=p.get("min_samples", 5), n_jobs=n_jobs)


# --- search spaces ---------------------------------------------------------------

def _balance(trial, problem):
    return {"class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])} \
        if problem == "classification" else {}


SPACES = {
    "logistic_regression": lambda t, pr: {"C": t.suggest_float("C", 1e-3, 100, log=True), **_balance(t, pr)},
    "ridge": lambda t, pr: {"alpha": t.suggest_float("alpha", 1e-3, 100, log=True)},
    "decision_tree": lambda t, pr: {"max_depth": t.suggest_int("max_depth", 2, 20),
                                    "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 50), **_balance(t, pr)},
    "random_forest": lambda t, pr: {"n_estimators": t.suggest_int("n_estimators", 100, 500, step=50),
                                    "max_depth": t.suggest_categorical("max_depth", [None, 6, 10, 16, 24]),
                                    "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
                                    "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 1.0]),
                                    **_balance(t, pr)},
    "hist_gradient_boosting": lambda t, pr: {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                                             "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 8, 128, log=True),
                                             "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 100, log=True),
                                             "l2": t.suggest_float("l2", 1e-6, 10, log=True),
                                             "max_iter": t.suggest_int("max_iter", 100, 600, step=50),
                                             **_balance(t, pr)},
    "svm": lambda t, pr: {"C": t.suggest_float("C", 1e-2, 100, log=True),
                          "gamma": t.suggest_categorical("gamma", ["scale", "auto"]),
                          **({"epsilon": t.suggest_float("epsilon", 1e-3, 1, log=True)} if pr == "regression"
                             else _balance(t, pr))},
    "knn": lambda t, pr: {"n_neighbors": t.suggest_int("n_neighbors", 3, 50, log=True),
                          "weights": t.suggest_categorical("weights", ["uniform", "distance"])},
    "xgboost": lambda t, pr: {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                              "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                              "max_depth": t.suggest_int("max_depth", 2, 10),
                              "subsample": t.suggest_float("subsample", 0.5, 1.0),
                              "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                              "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                              "min_child_weight": t.suggest_float("min_child_weight", 1, 20, log=True)},
    "lightgbm": lambda t, pr: {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                               "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                               "num_leaves": t.suggest_int("num_leaves", 8, 256, log=True),
                               "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
                               "subsample": t.suggest_float("subsample", 0.5, 1.0),
                               "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                               "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True), **_balance(t, pr)},
    "catboost": lambda t, pr: {"iterations": t.suggest_int("iterations", 100, 800, step=50),
                               "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                               "depth": t.suggest_int("depth", 3, 10),
                               "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 20, log=True),
                               **({"auto_class_weights": t.suggest_categorical("auto_class_weights",
                                                                               [None, "Balanced"])}
                                  if pr == "classification" else {})},
    "kmeans": lambda t, pr: {"n_clusters": t.suggest_int("n_clusters", 2, 12)},
    "gaussian_mixture": lambda t, pr: {"n_clusters": t.suggest_int("n_clusters", 2, 12),
                                       "covariance": t.suggest_categorical("covariance", ["full", "diag"])},
    "agglomerative": lambda t, pr: {"n_clusters": t.suggest_int("n_clusters", 2, 12),
                                    "linkage": t.suggest_categorical("linkage", ["ward", "average", "complete"])},
    "dbscan": lambda t, pr: {"eps": t.suggest_float("eps", 0.05, 5, log=True),
                             "min_samples": t.suggest_int("min_samples", 3, 30)},
}

SUPERVISED = ("classification", "regression")
_A = Algorithm
ALGORITHMS: dict[str, Algorithm] = {a.key: a for a in [
    _A("logistic_regression", "Logistic Regression", ("classification",), "linear", 0.3, "linear", None, _logistic,
       SPACES["logistic_regression"]),
    _A("ridge", "Linear Regression (Ridge)", ("regression",), "linear", 0.1, "linear", None, _ridge, SPACES["ridge"]),
    _A("decision_tree", "Decision Tree", SUPERVISED, "tree", 0.3, "nlogn", None, _tree, SPACES["decision_tree"]),
    _A("random_forest", "Random Forest", SUPERVISED, "ensemble", 3.0, "nlogn", None, _forest, SPACES["random_forest"]),
    _A("hist_gradient_boosting", "Gradient Boosting (HistGB)", SUPERVISED, "boosting", 1.0, "linear", None, _hist_gb,
       SPACES["hist_gradient_boosting"]),
    _A("svm", "SVM", SUPERVISED, "kernel", 2.0, "quadratic", 20_000, _svm, SPACES["svm"]),
    _A("knn", "K-Nearest Neighbors", SUPERVISED, "neighbors", 0.5, "quadratic", 50_000, _knn, SPACES["knn"]),
    _A("xgboost", "XGBoost", SUPERVISED, "boosting", 1.5, "linear", None, _xgboost, SPACES["xgboost"]),
    _A("lightgbm", "LightGBM", SUPERVISED, "boosting", 0.8, "linear", None, _lightgbm, SPACES["lightgbm"]),
    _A("catboost", "CatBoost", SUPERVISED, "boosting", 3.0, "linear", None, _catboost, SPACES["catboost"]),
    _A("kmeans", "K-Means", ("clustering",), "clustering", 0.5, "linear", None, _kmeans, SPACES["kmeans"]),
    _A("gaussian_mixture", "Gaussian Mixture", ("clustering",), "clustering", 1.0, "linear", None, _gmm,
       SPACES["gaussian_mixture"]),
    _A("agglomerative", "Agglomerative", ("clustering",), "clustering", 1.0, "quadratic", 20_000, _agglomerative,
       SPACES["agglomerative"]),
    _A("dbscan", "DBSCAN", ("clustering",), "clustering", 1.0, "nlogn", 100_000, _dbscan, SPACES["dbscan"]),
]}


def for_problem(problem: str) -> list[Algorithm]:
    return [a for a in ALGORITHMS.values() if problem in a.problems]
