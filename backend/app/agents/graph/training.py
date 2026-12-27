"""
Graph training and evaluation nodes (deterministic; run in the worker).

Training: the approved models within the budget (baselines / heuristics, feature models through
the shared Trainer, GNNs); every result goes to model_candidates as it happens.

Evaluation: per model, the holdout (node) / test-edge (link) report and a saved bundle. The best
model writes the new dataset version: "graph_nodes" (every node with its metrics and prediction)
or "graph_links" (top new links of the most active nodes).
"""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.agents import remote_plan
from app.agents.base import step_run
from app.agents.graph import context
from app.agents.tabular import training as shared
from app.core.config import get_settings
from app.core.json_utils import to_jsonable
from app.jobs import events, signals
from app.ml import evaluate as ml_eval, fit_check, metrics as M
from app.ml.graph import bundle as gbundle, communities as C, features as F, gnn, layout, nodes as N
from app.ml.graph import remote as GR
from app.ml.graph import train as GT
from app.ml.graph.models import ALGORITHMS
from app.ml.train import Result, TrainingPlan
from app.services.remote_gpu import access as remote_access
from app.services.remote_gpu.provider import get_provider
from app.services.storage import get_storage
from app.services.tabular_io import write_table


TOP_K_LINKS = 10
MISTAKES_SHOWN = 20
NODE_COLUMNS = ("degree", "in_degree", "out_degree", "weighted_degree", "pagerank", "clustering", "core_number",
                "betweenness")


def _events(state, step: str):
    return lambda message, level="info", data=None: events.emit_for(state, message, step=step, level=level,
                                                                     data=data)


def _stop(state):
    return lambda: signals.stop_reason(state.workflow_id)


def _is_link(state) -> bool:
    return context.graph_task(state) == "link_prediction"


def node_inputs(state, step: str):
    """(task, graph, communities, structural features, node table, table info) for node prediction."""
    review = context.choice(state)
    table, _, info = context.node_table(state)
    g = context.graph(state, table=table)
    G = g.to_networkx()
    seed = context.seed(state)
    communities, _ = C.louvain(G, g.n, 1.0, seed)
    structural, extra = F.structural(g, seed, communities, G=G, on_event=_events(state, step))
    kinds = review.get("feature_kinds") or {}
    features = review.get("node_features") or []
    numeric = [c for c in features if kinds.get(c) == "numeric"]
    categorical = [c for c in features if kinds.get(c) == "categorical"]
    attrs = N.align(table[features], g.nodes) if table is not None and features else None
    labels = context.labels_for(table, g, review.get("label_column"))
    task = GT.make_node_task(g, structural, attrs, numeric, categorical, labels, context.graph_task(state), seed)
    task.notes = [*extra["notes"], *task.notes]
    return task, communities, labels


def link_inputs(state, step: str) -> GT.LinkTask:
    g = context.graph(state)
    return GT.make_link_task(g, context.seed(state), on_event=_events(state, step))


def remote_keys(plan: dict, models: list[str]) -> list[str]:
    where = plan.get("where") or {}
    return [m for m in models if where.get(m) == "kaggle" and ALGORITHMS[m].kind == "gnn"]


def _remote_root(state) -> Path:
    return context.output_dir(state) / "gpu"


_Details = remote_plan.Details


def _remote_fits(state, task, link: bool, keys: list[str], metric: str) -> dict:
    """Model key -> fit function on the approver's own Kaggle account (Phase 7R)."""
    if not keys:
        return {}
    if not remote_access.workspace_allows(state):
        raise RuntimeError(remote_access.REMOTE_OFF + " Retry after it is on, or start a new run on CPU.")
    creds = remote_access.approver_credentials(state, "graph_training_plan")
    details = _Details(state)
    ctx = GR.RemoteContext(provider=get_provider(), creds=creds, root=_remote_root(state),
                           run_id=state.workflow_id.replace("-", "")[:8], load_state=details.remote,
                           save_state=details.save_remote, on_event=_events(state, "graph_training"),
                           should_stop=_stop(state))
    kind = "link" if link else "node"
    return {key: (lambda seconds, params=None, key=key: GR.train(ctx, task, kind, key, metric, seconds, params))
            for key in keys}


def graph_training(state) -> dict:
    plan = context.training_plan(state)
    metric = plan["metric"]
    link = _is_link(state)
    with step_run("graph_training", state) as step:
        task = link_inputs(state, "graph_training") if link else node_inputs(state, "graph_training")[0]
        for note in task.notes:
            events.emit_for(state, note, step="graph_training")
        earlier = {c.algorithm: c for c in shared.candidates(state) if c.status in shared.FINISHED}
        spent = sum(c.fit_seconds or 0 for c in earlier.values())
        todo = [m for m in plan["models"] if m not in earlier]
        for algorithm in todo:
            shared._upsert(state, algorithm, status="pending", metric=metric, reason=None)
        budget = max(plan["budget_minutes"] * 60 - spent, 5)
        cap = get_settings().training_budget_cap_seconds
        if cap:
            budget = min(budget, cap)

        def on_result(result: Result) -> None:
            shared._upsert(state, result.algorithm, status="training" if result.status == "pending" else result.status,
                           reason=result.reason, metric=metric, cv_mean=M.to_display(metric, result.best),
                           cv_std=result.best_std, baseline_score=M.to_display(metric, result.baseline),
                           params=result.params, trials=result.trials, fit_seconds=round(result.seconds, 2))

        remote = _remote_fits(state, task, link, remote_keys(plan, todo), metric)
        runner = GT.GraphRunner(task, "link" if link else "node", TrainingPlan(todo, metric, GT.FOLDS, budget, plan.get("hyperparams") or {}),
                                context.n_jobs(), _events(state, "graph_training"), on_result, _stop(state),
                                remote=remote)
        results = runner.run() if todo else {}
        rows = shared.candidates(state)
        summary = {"metric": metric, "problem_type": f"graph_{context.graph_task(state)}",
                   "budget_minutes": plan["budget_minutes"],
                   "trained": sorted(c.algorithm for c in rows if c.status == "trained"),
                   "failed": sorted(c.algorithm for c in rows if c.status == "failed"),
                   "stopped": sorted(c.algorithm for c in rows if c.status == "stopped"),
                   "trials": sum(c.trials or 0 for c in rows),
                   "rows_train": len(task.val_pairs) if link else len(task.train_idx),
                   "rows_test": len(task.test_pairs) if link else len(task.test_idx),
                   "kept_from_earlier_attempt": sorted(earlier), "ran_now": sorted(results), "notes": task.notes,
                   "remote": sorted(remote),
                   "modality": "graph"}
        if not summary["trained"]:
            raise RuntimeError("No graph model could be trained: " + "; ".join(
                f"{c.algorithm}: {c.reason}" for c in rows if c.reason))
        step.output = summary
    return {"training": to_jsonable(summary)}


def _ranked(state, metric: str):
    return sorted((c for c in shared.candidates(state) if c.status == "trained" and c.cv_mean is not None),
                  key=shared._sort_key(metric))


def _leaderboard_row(rank, candidate, report) -> dict:
    algo = ALGORITHMS[candidate.algorithm]
    return {"rank": rank, "algorithm": candidate.algorithm, "label": algo.label, "family": algo.family,
            "kind": algo.kind, "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "trials": candidate.trials,
            "fit_seconds": candidate.fit_seconds,
            "holdout": {k: v for k, v in report.items() if not isinstance(v, (dict, list))}}


def graph_evaluation(state) -> dict:
    plan = context.training_plan(state)
    metric = (state.training or {}).get("metric") or plan["metric"]
    with step_run("graph_evaluation", state) as step:
        if _is_link(state):
            summary, artifacts = _evaluate_links(state, metric)
        else:
            summary, artifacts = _evaluate_nodes(state, metric)
        step.output = {k: v for k, v in summary.items() if k != "graph"}
    return {"evaluation": to_jsonable(summary), "artifacts": to_jsonable(artifacts)}


def _common(state, metric, leaderboard, task_name, notes, graph_findings, importance=None, classes=None) -> dict:
    return {"metric": metric, "lower_is_better": metric in M.LOWER_IS_BETTER, "problem_type": f"graph_{task_name}",
            "leaderboard": leaderboard, "best": leaderboard[0]["algorithm"] if leaderboard else None,
            "importance": importance or [], "notes": notes, "excluded_columns": {}, "new_features": [],
            "classes": classes, "graph": graph_findings}


def _artifact_key(path) -> str:
    root = Path(get_storage().path("")).resolve()
    return Path(path).resolve().relative_to(root).as_posix()


def _evaluate_nodes(state, metric: str):
    task, communities, labels = node_inputs(state, "graph_evaluation")
    review = context.choice(state)
    model_dir = context.output_dir(state) / "models"
    leaderboard, tracked, best, importance = [], [], None, []
    for rank, candidate in enumerate(_ranked(state, metric), start=1):
        signals.check(state.workflow_id)
        algo = ALGORITHMS[candidate.algorithm]
        remote = _remote_result(candidate)
        report, pred, proba, fitted = GT.evaluate_node(
            task, candidate.algorithm, candidate.params or {}, metric, context.n_jobs(), _stop(state),
            trained_gnn=_trained(state, task, "node", candidate.algorithm, metric, remote))
        path = gbundle.save_node(algorithm=candidate.algorithm, task=task.task, target=review["label_column"],
                                 classes=task.classes, nodes=task.g.nodes, pred=pred, proba=proba, known=labels,
                                 metric=metric, directory=model_dir)
        details = {k: v for k, v in (candidate.details or {}).items() if k == "remote"}
        if algo.kind == "gnn":
            details["gnn"] = {"epochs": fitted.epochs, "validation_curve": fitted.history[-50:]}
        details["fit"] = _node_fit(task, algo, candidate, metric, pred, proba, report)
        if rank == 1:
            best = {"algorithm": candidate.algorithm, "pred": pred, "proba": proba}
        if algo.kind == "features" and not importance:
            importance = ml_eval.importance(fitted, task.training_data(), metric)
            details["importance"] = importance
        tracked.append({"algorithm": candidate.algorithm, "label": algo.label, "params": candidate.params,
                        "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "test_metrics": report, "path": path})
        shared._upsert(state, candidate.algorithm, rank=rank, test_metrics=report, details=to_jsonable(details),
                       artifact_key=_artifact_key(path), finished_at=datetime.now(timezone.utc))
        events.emit_for(state, f"{algo.label}: holdout {metric} {report.get(metric)}", step="graph_evaluation")
        leaderboard.append({**_leaderboard_row(rank, candidate, report),
                            "fit": {k: details["fit"].get(k) for k in ("verdict", "severity")}})
    _track(state, task.training_data(), metric, tracked)
    findings, artifacts = {"task": task.task}, {}
    if best:
        findings, artifacts = _nodes_version(state, task, communities, labels, best)
    classes = [str(c) for c in task.classes] if task.classes else None
    return _common(state, metric, leaderboard, task.task, task.notes, findings, importance, classes), artifacts


BASELINE_FIT = {"verdict": "baseline", "severity": None, "fix": None,
                "message": "A simple rule with nothing to tune: the other models are compared with it."}


def _node_fit(task, algo, candidate, metric: str, pred, proba, report: dict) -> dict:
    """Score on the labelled training nodes vs cross-validation vs label propagation (the baseline)."""
    if algo.kind == "baseline":
        return BASELINE_FIT
    n_classes = len(task.classes) if task.classes else None
    X_train, y_train = task.X.iloc[task.train_idx], task._y(task.train_idx)
    try:
        seen = M.to_display(metric, M.score(metric, GT.FixedPredictor(pred, proba), X_train, y_train, n_classes))
    except (ValueError, ArithmeticError):
        seen = None
    return fit_check.diagnose(metric, seen, candidate.cv_mean, None, candidate.cv_std, test=report.get(metric),
                              seen="the labelled nodes it trained on", unseen="labelled nodes it did not see")


def _link_fit(task, kind: str, fitted, candidate, metric: str, report: dict) -> dict:
    """Pair models: score on the training pairs vs cross-validation. Heuristics have nothing to fit."""
    if kind == "heuristic":
        return BASELINE_FIT
    if kind != "pair_model":
        return {"verdict": "not_measurable", "severity": None, "fix": None,
                "message": "This model learns from links it hides from itself, so its training score is not "
                           "comparable. Judge it by the test score."}
    try:
        seen = GT.link_report(task.val_y, fitted.predict_proba(task.X_val)[:, 1]).get(metric)
    except (ValueError, ArithmeticError):
        seen = None
    return fit_check.diagnose(metric, seen, candidate.cv_mean, 0.5 if metric == "roc_auc" else None,
                              candidate.cv_std, test=report.get(metric),
                              seen="the node pairs it trained on", unseen="pairs it did not see")


def _remote_result(candidate) -> dict | None:
    if ALGORITHMS[candidate.algorithm].kind != "gnn":
        return None
    return ((candidate.details or {}).get("remote") or {}).get("result")


def _trained(state, task, kind: str, key: str, metric: str, remote: dict | None):
    """A GNN trained on a remote GPU is evaluated with its downloaded weights, never retrained here."""
    if not remote:
        return None
    return lambda: GR.load_fit(task, kind, key, metric, remote, _remote_root(state))


def _confidence(proba, pred, i):
    return None if proba is None else round(float(proba[i].max()), 4)


def _nodes_version(state, task: GT.NodeTask, communities, labels, best) -> tuple[dict, dict]:
    """graph_nodes: every node with its metrics, the known label and the model's prediction."""
    g, X = task.g, task.X
    classification = task.problem == "classification"
    pred, proba = best["pred"], best["proba"]
    out = pd.DataFrame({"node": g.nodes.astype(str)})
    for column in NODE_COLUMNS:
        if column in X:
            out[column] = np.round(X[column].to_numpy(dtype=float), 6)
    out["community"] = communities
    known = labels.astype(object).where(labels.notna(), None)    # object first: None must not turn back into NaN
    out["known_label"] = known.map(lambda v: None if v is None else str(v)).to_numpy() if classification else \
        pd.to_numeric(known, errors="coerce").to_numpy()
    out["predicted_label"] = [task.classes[int(p)] for p in pred] if classification else np.round(pred, 6)
    if proba is not None:
        out["confidence"] = np.round(proba.max(axis=1), 4)
    out["label_source"] = np.where(pd.Series(out["known_label"]).notna(), "known", "model")
    path = write_table(out, context.output_dir(state), context.NODES_STAGE)
    report = {"rows": len(out), "known": int((out["label_source"] == "known").sum()),
              "predicted": int((out["label_source"] == "model").sum()), "algorithm": best["algorithm"],
              "columns_added": [c for c in out.columns if c != "node"]}
    mistakes = []
    if classification:
        test = task.test_idx
        wrong = test[pred[test] != task.y[test].astype(int)]
        conf = proba[wrong].max(axis=1) if proba is not None else np.zeros(len(wrong))
        for i in wrong[np.argsort(-conf, kind="stable")][:MISTAKES_SHOWN]:
            mistakes.append({"node": str(g.nodes[i]), "known": task.classes[int(task.y[i])],
                             "predicted": task.classes[int(pred[i])], "confidence": _confidence(proba, pred, i),
                             "degree": int(X["degree"].iloc[i])})
    picture = layout.picture(g, X["pagerank"].to_numpy(), communities, context.seed(state))
    index = {key: i for i, key in enumerate(g.nodes.astype(str))}
    for node in picture["nodes"]:
        i = index[node["id"]]
        node["label"] = task.classes[int(pred[i])] if classification else round(float(pred[i]), 4)
        node["known"] = bool(out["label_source"].iloc[i] == "known")
    findings = {"task": task.task, "label_column": context.choice(state)["label_column"],
                "classes": [str(c) for c in task.classes] if task.classes else None,
                "rows_train": len(task.train_idx), "rows_test": len(task.test_idx), "nodes": g.n,
                "labelled": int((~np.isnan(task.y)).sum()), "mistakes": mistakes, "picture": picture,
                "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report"),
                "output": report}
    return findings, {context.NODES_STAGE: {"path": str(path), "report": report}}


def _evaluate_links(state, metric: str):
    task = link_inputs(state, "graph_evaluation")
    model_dir = context.output_dir(state) / "models"
    g = task.g
    full_adj = g.adjacency()
    seed = context.seed(state)
    full_features = None
    leaderboard, tracked, best_scorer, best_algorithm = [], [], None, None
    for rank, candidate in enumerate(_ranked(state, metric), start=1):
        signals.check(state.workflow_id)
        algo = ALGORITHMS[candidate.algorithm]
        report, (kind, fitted) = GT.evaluate_link(
            task, candidate.algorithm, candidate.params or {}, metric, context.n_jobs(), _stop(state),
            trained_gnn=_trained(state, task, "link", candidate.algorithm, metric, _remote_result(candidate)))
        if kind == "heuristic":
            scorer = {"type": "heuristic", "name": fitted}
        else:
            if full_features is None:  # served on the whole graph: features from all edges
                G = g.to_networkx()
                labels, _ = C.louvain(G, g.n, 1.0, seed)
                full_features, _ = F.structural(g, seed, labels, G=G)
            if kind == "pair_model":
                scorer = {"type": "pair_model", "pipeline": fitted, "node_features": full_features}
            else:
                scorer = {"type": "embeddings",
                          "embeddings": gnn.embeddings(fitted, GT.link_matrix(full_features), full_adj)}
        path = gbundle.save_link(algorithm=candidate.algorithm, nodes=g.nodes, adj=full_adj, scorer=scorer,
                                 metric=metric, directory=model_dir)
        if rank == 1:
            best_scorer, best_algorithm = scorer, candidate.algorithm
        tracked.append({"algorithm": candidate.algorithm, "label": algo.label, "params": candidate.params,
                        "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "test_metrics": report, "path": path})
        fit = _link_fit(task, kind, fitted, candidate, metric, report)
        shared._upsert(state, candidate.algorithm, rank=rank, test_metrics=report, artifact_key=_artifact_key(path),
                       details={**(candidate.details or {}), "fit": fit}, finished_at=datetime.now(timezone.utc))
        events.emit_for(state, f"{algo.label}: test {metric} {report.get(metric)}", step="graph_evaluation")
        leaderboard.append({**_leaderboard_row(rank, candidate, report),
                            "fit": {k: fit.get(k) for k in ("verdict", "severity")}})
    _track(state, task.training_data(), metric, tracked)
    findings, artifacts = {"task": "link_prediction"}, {}
    if best_scorer is not None:
        findings, artifacts = _links_version(state, task, full_adj, best_scorer, best_algorithm)
    return _common(state, metric, leaderboard, "link_prediction", task.notes, findings), artifacts


def _links_version(state, task: GT.LinkTask, full_adj, scorer: dict, algorithm: str) -> tuple[dict, dict]:
    g = task.g
    degree = np.asarray(full_adj.sum(axis=1)).ravel()
    top = get_settings().graph_link_top_nodes
    sources = np.argsort(-degree, kind="stable")[:min(top, g.n)]
    scoring = gbundle.LinkScorer(g.nodes, full_adj, scorer)
    rows = []
    for u in sources:
        if len(rows) % 5_000 == 0:
            signals.check(state.workflow_id)
        for rank, (v, s) in enumerate(scoring.top_k(int(u), TOP_K_LINKS), start=1):
            rows.append((str(g.nodes[u]), str(g.nodes[v]), round(s, 6), rank))
    out = pd.DataFrame(rows, columns=["source", "target", "score", "rank"])
    path = write_table(out, context.output_dir(state), context.LINKS_STAGE)
    report = {"rows": len(out), "sources": int(len(sources)), "k": TOP_K_LINKS, "algorithm": algorithm,
              "columns_added": ["score", "rank"]}
    G = g.to_networkx()
    communities, _ = C.louvain(G, g.n, 1.0, context.seed(state))
    picture = layout.picture(g, F.pagerank(g) * g.n, communities, context.seed(state))
    examples = out.head(30).to_dict(orient="records")
    findings = {"task": "link_prediction", "split": {"train_edges": len(task.split.train),
                                                     "validation_edges": len(task.split.val),
                                                     "test_edges": len(task.split.test),
                                                     "by_time": task.split.by_time},
                "nodes": g.n, "examples": examples, "picture": picture,
                "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report"), "output": report}
    return findings, {context.LINKS_STAGE: {"path": str(path), "report": report}}


def _track(state, data, metric: str, models: list[dict]) -> None:
    if not models:
        return
    shape = SimpleNamespace(problem_type=data.problem_type, target=data.target, X_train=data.X_train,
                            X_test=data.X_test)
    shared._track(state, shape, metric, models)
