"""
Graph training data, the training runner and the final evaluation of one model.

Node prediction: features of every node (structure + node table + neighbour means); labelled
nodes split 80 / 20. Feature models use the shared Phase 5 Trainer (CV + Optuna on training
nodes); label propagation is scored with the same folds; GNNs on 20% of the training nodes.

Link prediction: the training graph has validation and test edges removed. Pair models learn
from validation pairs (real edges + non-edges, features from the training graph); every model
is compared on the same validation pairs and judged once on the test pairs.
"""

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.jobs.signals import JobStopped
from app.ml import hyperparams as HP
from app.ml import metrics as M
from app.ml.data import TrainingData
from app.ml.graph import communities as C, features as F, gnn, heuristics as H, splits
from app.ml.graph.build import Graph
from app.ml.graph.models import ALGORITHMS, LINK, NODE_CLS, NODE_REG
from app.ml.train import Result, Trainer, TrainingPlan


METRICS = {NODE_CLS: ("f1_macro", "accuracy", "balanced_accuracy", "roc_auc"), NODE_REG: ("rmse", "mae", "r2"),
           LINK: ("average_precision", "roc_auc", "hits_at_20")}
FOLDS = 3
GNN_SHARE = 0.4
PROPAGATION_STEPS = 30
MAX_CATEGORIES = 30
MIN_PER_CLASS = 2
EVAL_GNN_SECONDS = 600


def problem_of(task: str) -> str:
    return "regression" if task == NODE_REG else "classification"


def preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                       ("scale", StandardScaler())]), numeric))
    if categorical:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                max_categories=MAX_CATEGORIES,
                                                                sparse_output=False))]), categorical))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)


def matrix(X: pd.DataFrame, numeric: list[str], categorical: list[str], fit_rows) -> np.ndarray:
    """Dense GNN input; imputers / scalers / encoders fitted on fit_rows only."""
    pre = preprocessor(numeric, categorical).fit(X.iloc[fit_rows])
    return np.nan_to_num(np.asarray(pre.transform(X), dtype=np.float32))


class FixedPredictor:
    """Predictions computed once (propagation, GNN) behind the estimator interface the metrics use:
    X is a frame whose index holds node / row positions."""

    def __init__(self, pred: np.ndarray, proba: np.ndarray | None = None):
        self.pred, self.proba = pred, proba
        if proba is not None:
            self.predict_proba = lambda X: self.proba[np.asarray(X.index)]

    def predict(self, X):
        return self.pred[np.asarray(X.index)]


# --- node prediction ------------------------------------------------------------------

@dataclass
class NodeTask:
    task: str
    g: Graph
    adj: sp.csr_matrix
    X: pd.DataFrame                 # every node, row i = node i
    numeric: list[str]
    categorical: list[str]
    y: np.ndarray                   # float: class code / value, NaN = unknown
    classes: list | None
    train_idx: np.ndarray
    test_idx: np.ndarray
    seed: int
    notes: list[str] = field(default_factory=list)

    @property
    def problem(self) -> str:
        return problem_of(self.task)

    def _y(self, idx):
        values = self.y[idx]
        return pd.Series(values.astype(int) if self.problem == "classification" else values, index=idx)

    def training_data(self) -> TrainingData:
        return TrainingData(problem_type=self.problem, target="label", X_train=self.X.iloc[self.train_idx],
                            y_train=self._y(self.train_idx), X_test=self.X.iloc[self.test_idx],
                            y_test=self._y(self.test_idx), classes=self.classes, numeric=self.numeric,
                            categorical={c: "onehot" for c in self.categorical}, notes=self.notes, seed=self.seed)


def make_node_task(g: Graph, structural: pd.DataFrame, attributes: pd.DataFrame | None, numeric_attrs: list[str],
                   categorical_attrs: list[str], labels: pd.Series, task: str, seed: int) -> NodeTask:
    """labels: aligned to nodes (row i = node i), missing = unknown. Never used as a feature."""
    notes = []
    adj = g.adjacency()
    X = structural.copy()
    categorical = ["community"] if "community" in X else []
    if categorical:  # a community id is a name, not a quantity
        X["community"] = X["community"].astype(str)
    numeric = [c for c in X.columns if c not in categorical]
    if attributes is not None:
        for c in numeric_attrs:
            X[c] = pd.to_numeric(attributes[c], errors="coerce").astype("float64")
        for c in categorical_attrs:
            X[c] = attributes[c].astype(object).where(attributes[c].notna(), None)
        means = F.neighbour_mean(adj, X[numeric_attrs]) if numeric_attrs else pd.DataFrame(index=X.index)
        X = pd.concat([X, means], axis=1)
        numeric += [*numeric_attrs, *means.columns]
        categorical += categorical_attrs
    classes = None
    if task == NODE_CLS:
        # pd.isna, not `is None`: on a float column where(..., None) gives NaN back, and str(NaN)
        # would turn every unlabelled node into a class called 'nan'
        text = labels.map(lambda v: None if pd.isna(v) else str(v)).astype(object)
        counts = text.value_counts()
        rare = counts[counts < MIN_PER_CLASS].index.tolist()
        if rare:
            notes.append(f"{len(rare)} class(es) with fewer than {MIN_PER_CLASS} labelled nodes were left out: "
                         + ", ".join(map(str, rare[:5])))
            text = text.where(~text.isin(rare), None)
        classes = sorted(text.dropna().unique().tolist())
        if len(classes) < 2:
            raise ValueError("At least two classes with two or more labelled nodes each are needed")
        y = text.map({c: i for i, c in enumerate(classes)}).astype("float64").to_numpy()
    else:
        y = pd.to_numeric(labels, errors="coerce").astype("float64").to_numpy()
    labelled = np.flatnonzero(~np.isnan(y))
    if len(labelled) < splits.MIN_LABELLED_NODES:
        raise ValueError(f"At least {splits.MIN_LABELLED_NODES} labelled nodes are needed, found {len(labelled)}")
    unknown = g.n - len(labelled)
    if unknown:
        notes.append(f"{unknown:,} node(s) have no label: they are predicted, never trained on")
    train_idx, test_idx = splits.node_split(labelled, y[labelled], task == NODE_CLS, seed)
    return NodeTask(task, g, adj, X, numeric, categorical, y, classes, train_idx, test_idx, seed, notes)


def propagate(adj: sp.csr_matrix, y: np.ndarray, known: np.ndarray, classification: bool, n_classes: int,
              steps: int = PROPAGATION_STEPS):
    """Known labels (only `known` positions are read) spread to neighbours; known nodes stay clamped."""
    P = gnn.mean_norm(adj)
    n = adj.shape[0]
    if classification:
        Y0 = np.zeros((n, n_classes))
        Y0[known, y[known].astype(int)] = 1.0
        prior = Y0[known].mean(axis=0)
        Fm = Y0.copy()
        for _ in range(steps):
            Fm = P @ Fm
            Fm[known] = Y0[known]
        mass = Fm.sum(axis=1, keepdims=True)
        proba = np.where(mass > 0, Fm / np.where(mass > 0, mass, 1), prior)
        return proba.argmax(axis=1), proba
    mean = float(np.mean(y[known]))
    values = np.full(n, mean)
    values[known] = y[known]
    has_neighbours = np.asarray(adj.sum(axis=1)).ravel() > 0
    for _ in range(steps):
        spread = P @ values
        values = np.where(has_neighbours, spread, mean)
        values[known] = y[known]
    return values, None


def _folds(task: NodeTask):
    y = task.y[task.train_idx]
    if task.problem == "classification" and np.bincount(y.astype(int)).min(initial=0) >= FOLDS and \
            len(np.unique(y)) == len(task.classes):
        return list(StratifiedKFold(FOLDS, shuffle=True, random_state=task.seed).split(task.train_idx, y))
    return list(KFold(FOLDS, shuffle=True, random_state=task.seed).split(task.train_idx))


def propagation_cv(task: NodeTask, metric: str) -> tuple[float, float]:
    scores = []
    n_classes = len(task.classes) if task.classes else 0
    for fit, held in _folds(task):
        known, held_nodes = task.train_idx[fit], task.train_idx[held]
        pred, proba = propagate(task.adj, task.y, known, task.problem == "classification", n_classes)
        scores.append(M.score(metric, FixedPredictor(pred, proba), pd.DataFrame(index=held_nodes),
                              task._y(held_nodes), n_classes or None))
    return float(np.mean(scores)), float(np.std(scores))


def _inner_split(task: NodeTask):
    return splits.node_split(task.train_idx, task.y[task.train_idx], task.problem == "classification",
                             task.seed + 7)


def fit_node_gnn(task: NodeTask, algorithm: str, metric: str, deadline: float, check, threads: int,
                 params: dict | None = None):
    fit_idx, val_idx = _inner_split(task)
    X = matrix(task.X, task.numeric, task.categorical, fit_idx)
    n_classes = len(task.classes) if task.classes else 0
    y_val = task._y(val_idx).reset_index(drop=True)
    frame = pd.DataFrame(index=range(len(val_idx)))

    def val_score(values):
        if task.problem == "classification":
            return M.score(metric, FixedPredictor(values.argmax(axis=1), values), frame, y_val, n_classes)
        return M.score(metric, FixedPredictor(values), frame, y_val)

    fit = gnn.fit_node(ALGORITHMS[algorithm].gnn, X, task.adj, task.y, fit_idx, val_idx,
                       classification=task.problem == "classification", n_classes=n_classes, seed=task.seed,
                       deadline=deadline, check=check, val_score=val_score, threads=threads, params=params)
    return fit, X


# --- link prediction ------------------------------------------------------------------

@dataclass
class LinkTask:
    g: Graph
    split: splits.LinkSplit
    g_train: Graph
    adj_train: sp.csr_matrix
    node_features: pd.DataFrame     # structural features of the TRAINING graph
    val_pairs: np.ndarray
    val_y: np.ndarray
    test_pairs: np.ndarray
    test_y: np.ndarray
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    seed: int
    notes: list[str] = field(default_factory=list)

    def training_data(self) -> TrainingData:
        return TrainingData(problem_type="classification", target="is_link", X_train=self.X_val,
                            y_train=pd.Series(self.val_y), X_test=self.X_test, y_test=pd.Series(self.test_y),
                            classes=[0, 1], numeric=list(self.X_val.columns), categorical={}, notes=self.notes,
                            seed=self.seed)


def _pairs(g: Graph, edges: np.ndarray, negatives: np.ndarray):
    pos = np.column_stack([g.src[edges], g.dst[edges]]).astype(np.int64)
    return np.vstack([pos, negatives]), np.concatenate([np.ones(len(pos), int), np.zeros(len(negatives), int)])


def make_link_task(g: Graph, seed: int, on_event=lambda *a, **k: None) -> LinkTask:
    split = splits.link_split(g, seed)
    g_train = g.subset(split.train)
    G = g_train.to_networkx()
    labels, _ = C.louvain(G, g_train.n, 1.0, seed)
    node_features, info = F.structural(g_train, seed, labels, G=G, on_event=on_event)
    adj = g_train.adjacency()
    val_pairs, val_y = _pairs(g, split.val, split.val_neg)
    test_pairs, test_y = _pairs(g, split.test, split.test_neg)
    notes = list(info["notes"])
    notes.append(("Test = the newest " if split.by_time else "Test = a random ") +
                 f"{len(split.test):,} edges, removed from the graph before any feature was computed; "
                 f"validation = {len(split.val):,} more edges; the same number of node pairs that are not "
                 "linked anywhere serve as negatives")
    return LinkTask(g, split, g_train, adj, node_features, val_pairs, val_y, test_pairs, test_y,
                    H.pair_features(adj, node_features, val_pairs), H.pair_features(adj, node_features, test_pairs),
                    seed, notes)


def link_matrix(node_features: pd.DataFrame) -> np.ndarray:
    categorical = ["community"] if "community" in node_features else []
    numeric = [c for c in node_features.columns if c not in categorical]
    frame = node_features.assign(community=node_features["community"].astype(str)) if categorical else node_features
    return matrix(frame, numeric, categorical, np.arange(len(node_features)))


def fit_link_gnn(task: LinkTask, metric: str, deadline: float, check, threads: int, params: dict | None = None):
    X = link_matrix(task.node_features)
    n_val = len(task.split.val)
    train_pos = np.column_stack([task.g_train.src, task.g_train.dst]).astype(np.int64)

    def val_score(pos, neg):
        return M.ranking_score(metric, np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])

    fit = gnn.fit_link(X, task.adj_train, train_pos, task.val_pairs[:n_val], task.val_pairs[n_val:], seed=task.seed,
                       deadline=deadline, check=check, val_score=val_score, threads=threads, params=params)
    return fit, X


def dot_scores(emb: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return (emb[pairs[:, 0]] * emb[pairs[:, 1]]).sum(axis=1)


# --- the runner -----------------------------------------------------------------------

GNN_PARAMS = tuple(s["name"] for s in HP.GNN_SPECS)


def gnn_params(params: dict | None) -> dict:
    """The GNN settings among a leaderboard row's params (epochs, where and device are results, not settings)."""
    return {k: v for k, v in (params or {}).items() if k in GNN_PARAMS}

class GraphTrainer(Trainer):
    registry = ALGORITHMS


class GraphRunner:
    """Baselines / heuristics first (fast), then feature models (shared Trainer), then GNNs."""

    def __init__(self, task, kind: str, plan: TrainingPlan, n_jobs: int, on_event: Callable[..., None],
                 on_result: Callable[[Result], None], should_stop: Callable[[], str | None],
                 remote: dict[str, Callable[[float], tuple]] | None = None):
        """remote: model key -> fit function on a remote GPU ((seconds, params) -> (fit, info)), Phase 7R.
        plan.hyperparams: the user's values (Phase 7H); GNNs take fixed values only."""
        self.task, self.kind, self.plan, self.n_jobs = task, kind, plan, n_jobs
        self.remote = remote or {}
        self.on_event, self.on_result, self.should_stop = on_event, on_result, should_stop
        self.results = {a: Result(a) for a in plan.algorithms}

    def _check(self):
        reason = self.should_stop()
        if reason:
            raise JobStopped(reason)

    def _show(self, score):
        return f"{M.to_display(self.plan.metric, score):.4f}"

    def _done(self, result: Result, score: float, std: float | None, seconds: float, trials: int = 1):
        result.status, result.baseline, result.best, result.best_std = "trained", score, score, std
        result.trials, result.seconds = trials, seconds
        self.on_result(result)
        self.on_event(f"{ALGORITHMS[result.algorithm].label}: {self.plan.metric} {self._show(score)} "
                      f"({seconds:.1f}s)", level="progress",
                      data={"algorithm": result.algorithm, "score": M.to_display(self.plan.metric, score)})

    def _fail(self, result: Result, exc: Exception, seconds: float):
        result.status, result.reason, result.seconds = "failed", f"{type(exc).__name__}: {str(exc)[:300]}", seconds
        self.on_result(result)
        self.on_event(f"{ALGORITHMS[result.algorithm].label} failed: {result.reason}", level="warning")

    def run(self) -> dict[str, Result]:
        deadline = time.monotonic() + self.plan.budget_seconds
        chosen = {k: ALGORITHMS[k] for k in self.plan.algorithms}
        quick = [k for k, a in chosen.items() if a.kind in ("baseline", "heuristic")]
        feature = [k for k, a in chosen.items() if a.kind == "features"]
        gnns = [k for k, a in chosen.items() if a.kind == "gnn"]
        self.on_event(f"Training {len(chosen)} model(s), metric {self.plan.metric}, "
                      f"budget {self.plan.budget_seconds / 60:.1f} min")
        for key in quick:
            self._check()
            started = time.perf_counter()
            try:
                score, std = self._quick(key)
            except JobStopped:
                raise
            except Exception as exc:  # noqa: BLE001
                self._fail(self.results[key], exc, time.perf_counter() - started)
                continue
            self._done(self.results[key], score, std, time.perf_counter() - started)
        if feature:
            remaining = deadline - time.monotonic()
            share = remaining * (1 - GNN_SHARE) if gnns else remaining
            trainer = GraphTrainer(self.task.training_data(),
                                   preprocessor(*self._columns()), TrainingPlan(feature, self.plan.metric, FOLDS,
                                                                                max(share, 5), self.plan.hyperparams),
                                   self.n_jobs, self.on_event, self.on_result, self.should_stop)
            self.results.update(trainer.run())
        for i, key in enumerate(gnns):
            self._check()
            result = self.results[key]
            left = deadline - time.monotonic()
            if left <= 1:
                result.status, result.reason = "stopped", "time budget used up before this model could run"
                self.on_result(result)
                continue
            started = time.perf_counter()
            share = left / (len(gnns) - i)
            info = None
            user = HP.fixed_values((self.plan.hyperparams or {}).get(key))
            if user:
                self.on_event(f"{ALGORITHMS[key].label}: your settings "
                              + ", ".join(f"{k}={v}" for k, v in user.items()))
            try:
                if key in self.remote:
                    self.on_event(f"{ALGORITHMS[key].label}: training on a remote GPU")
                    fit, info = self.remote[key](share, user)
                else:
                    self.on_event(f"{ALGORITHMS[key].label}: training (up to {share:.0f}s)")
                    fit = self._gnn(key, time.monotonic() + share, user)
            except JobStopped:
                raise
            except Exception as exc:  # noqa: BLE001
                self._fail(result, exc, time.perf_counter() - started)
                continue
            result.params = {"epochs": fit.epochs, **{k: fit.params[k] for k in GNN_PARAMS if k in fit.params}}
            if info:
                result.params.update(where=info["where"], device=info["device"])
            self._done(result, fit.val_score, None, time.perf_counter() - started, trials=1)
        return self.results

    def _columns(self):
        if self.kind == "node":
            return self.task.numeric, self.task.categorical
        return list(self.task.X_val.columns), []

    def _quick(self, key: str) -> tuple[float, float | None]:
        algo = ALGORITHMS[key]
        if algo.kind == "baseline":
            return propagation_cv(self.task, self.plan.metric)
        s = H.scores(self.task.adj_train, self.task.val_pairs)[algo.heuristic].to_numpy()
        return M.ranking_score(self.plan.metric, self.task.val_y, s), None

    def _gnn(self, key: str, deadline: float, params: dict | None = None):
        if self.kind == "node":
            fit, _ = fit_node_gnn(self.task, key, self.plan.metric, deadline, self.should_stop, self.n_jobs, params)
        else:
            fit, _ = fit_link_gnn(self.task, self.plan.metric, deadline, self.should_stop, self.n_jobs, params)
        return fit


# --- final evaluation of one model ----------------------------------------------------

def link_report(y: np.ndarray, scores: np.ndarray) -> dict:
    out = {m: round(M.ranking_score(m, y, scores), 6) for m in METRICS[LINK]}
    out.update({"positives": int(y.sum()), "negatives": int(len(y) - y.sum())})
    return out


def evaluate_node(task: NodeTask, algorithm: str, params: dict, metric: str, n_jobs: int, check, trained_gnn=None):
    """Fit on the training nodes, holdout report, and a prediction for every node.
    trained_gnn: () -> (fit, X) for a GNN trained on a remote GPU (its weights, not a refit).
    Returns (report, predictions, probabilities | None, fitted object)."""
    algo = ALGORITHMS[algorithm]
    classification = task.problem == "classification"
    n_classes = len(task.classes) if task.classes else 0
    X_test, y_test = task.X.iloc[task.test_idx], task._y(task.test_idx)
    if algo.kind == "features":
        pipe = Pipeline([("pre", preprocessor(task.numeric, task.categorical)),
                         ("model", algo.build(task.problem, params, task.seed, n_jobs, n_classes))])
        pipe.fit(task.X.iloc[task.train_idx], task._y(task.train_idx))
        report = M.holdout_report(task.problem, pipe, X_test, y_test, task.classes)
        proba = pipe.predict_proba(task.X) if classification and hasattr(pipe, "predict_proba") else None
        pred = pipe.predict(task.X)
        return report, np.asarray(pred), proba, pipe
    if algo.kind == "baseline":
        pred, proba = propagate(task.adj, task.y, task.train_idx, classification, n_classes)
        fixed = FixedPredictor(pred, proba)
        return M.holdout_report(task.problem, fixed, X_test, y_test, task.classes), pred, proba, None
    if trained_gnn is not None:
        fit, X = trained_gnn()
    else:
        fit, X = fit_node_gnn(task, algorithm, metric, time.monotonic() + EVAL_GNN_SECONDS, check, n_jobs,
                              gnn_params(params))
    out = gnn.predict_node(fit, X, task.adj, classification)
    pred, proba = (out.argmax(axis=1), out) if classification else (out, None)
    return M.holdout_report(task.problem, FixedPredictor(pred, proba), X_test, y_test, task.classes), pred, proba, fit


def evaluate_link(task: LinkTask, algorithm: str, params: dict, metric: str, n_jobs: int, check, trained_gnn=None):
    """Test report and what serving needs: ('heuristic', name) | ('pair_model', pipe) | ('gnn', fit)."""
    algo = ALGORITHMS[algorithm]
    if algo.kind == "heuristic":
        s = H.scores(task.adj_train, task.test_pairs)[algo.heuristic].to_numpy()
        return link_report(task.test_y, s), ("heuristic", algo.heuristic)
    if algo.kind == "features":
        pipe = Pipeline([("pre", preprocessor(list(task.X_val.columns), [])),
                         ("model", algo.build("classification", params, task.seed, n_jobs, 2))])
        pipe.fit(task.X_val, task.val_y)
        return link_report(task.test_y, pipe.predict_proba(task.X_test)[:, 1]), ("pair_model", pipe)
    if trained_gnn is not None:
        fit, X = trained_gnn()
    else:
        fit, X = fit_link_gnn(task, metric, time.monotonic() + EVAL_GNN_SECONDS, check, n_jobs, gnn_params(params))
    emb = gnn.embeddings(fit, X, task.adj_train)
    return link_report(task.test_y, dot_scores(emb, task.test_pairs)), ("gnn", fit)
