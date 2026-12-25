"""
Graph neural networks trained on a remote GPU (Phase 7R): what is uploaded, and how the result
comes back.

Uploaded (a private dataset in the user's own account): node features as numbers, the normalised
adjacency matrix with row numbers as node ids, and the labels of the TRAINING nodes only (node
prediction) or the training graph and validation pairs only (link prediction). Test labels and
test edges never leave the server, so nothing computed remotely can be a test score.

Back: weights.npz. They are loaded without pickle into the server's own model class, refused if
a name, a shape or a value does not fit, and scored here (validation, then the holdout in the
evaluation step) exactly like a model trained on this machine.
"""

import hashlib
import json
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from app.ml import metrics as M
from app.ml.graph import gnn
from app.ml.graph import train as GT
from app.ml.graph.models import ALGORITHMS
from app.services.remote_gpu import runner
from app.services.remote_gpu.provider import Credentials, Provider

TEMPLATE = Path(__file__).resolve().parents[2] / "services" / "remote_gpu" / "templates" / "graph_gnn.py"


class WeightsRejected(Exception):
    pass


def _save(folder: Path, **arrays) -> None:
    for name, value in arrays.items():
        np.save(folder / f"{name}.npy", np.asarray(value), allow_pickle=False)


def _adjacency(folder: Path, matrix) -> None:
    coo = matrix.tocoo()
    _save(folder, a_rows=coo.row.astype(np.int64), a_cols=coo.col.astype(np.int64), a_vals=coo.data.astype(np.float32))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def node_params(user: dict | None) -> dict:
    """The settings a node GNN trains with: ours, with the user's fixed values on top (Phase 7H)."""
    return {**gnn.DEFAULTS, **(user or {})}


def link_params(user: dict | None) -> dict:
    return {**gnn.DEFAULTS, "dropout": 0.0, **(user or {})}


# --- node prediction ---------------------------------------------------------------------

def node_inputs(task: GT.NodeTask):
    """The same split and feature matrix as a local fit (deterministic: fixed seeds)."""
    fit_idx, val_idx = GT._inner_split(task)
    X = GT.matrix(task.X, task.numeric, task.categorical, fit_idx)
    classification = task.problem == "classification"
    n_classes = len(task.classes) if task.classes else 0
    y_mean, y_std = 0.0, 1.0
    if not classification:
        values = task.y[fit_idx].astype(float)
        y_mean, y_std = float(values.mean()), float(values.std() or 1.0)
    return fit_idx, val_idx, X, classification, n_classes, y_mean, y_std


def node_package(task: GT.NodeTask, algorithm: str, folder: Path, seconds: int, params: dict | None = None) -> dict:
    kind = ALGORITHMS[algorithm].gnn
    fit_idx, val_idx, X, classification, n_classes, y_mean, y_std = node_inputs(task)
    folder.mkdir(parents=True, exist_ok=True)

    def labels(idx):
        values = task.y[idx]
        return values.astype(np.int64) if classification else ((values.astype(float) - y_mean) / y_std)

    _save(folder, x=X.astype(np.float32), train_idx=fit_idx.astype(np.int64), train_y=labels(fit_idx),
          val_idx=val_idx.astype(np.int64), val_y=labels(val_idx))
    _adjacency(folder, gnn._norm(kind, task.adj))
    config = {"task": "node", "kind": kind, "params": node_params(params), "classification": classification,
              "d_out": n_classes if classification else 1, "seed": task.seed, "seconds": seconds}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


def link_package(task: GT.LinkTask, folder: Path, seconds: int, params: dict | None = None) -> dict:
    X = GT.link_matrix(task.node_features)
    n_val = len(task.split.val)
    folder.mkdir(parents=True, exist_ok=True)
    _save(folder, x=X.astype(np.float32),
          train_pos=np.column_stack([task.g_train.src, task.g_train.dst]).astype(np.int64),
          val_pos=task.val_pairs[:n_val].astype(np.int64), val_neg=task.val_pairs[n_val:].astype(np.int64))
    _adjacency(folder, gnn.mean_norm(task.adj_train))
    params = link_params(params)
    config = {"task": "link", "kind": "sage", "params": params, "classification": False, "d_out": params["hidden"],
              "seed": task.seed, "seconds": seconds}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


# --- bringing the weights back ---------------------------------------------------------------

def load_state(path: Path, kind: str, d_in: int, hidden: int, d_out: int, dropout: float) -> dict:
    """The arrays, only if they fit the server's own model exactly (names, shapes, finite values)."""
    expected = {k: tuple(v.shape) for k, v in gnn._models()[kind](d_in, hidden, d_out, dropout).state_dict().items()}
    try:
        with np.load(path, allow_pickle=False) as data:
            state = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    except Exception as exc:  # noqa: BLE001 - not a valid numpy archive
        raise WeightsRejected(f"the result file is not valid weights ({type(exc).__name__})")
    if set(state) != set(expected):
        raise WeightsRejected(f"the weights do not match the model (expected {sorted(expected)}, got {sorted(state)})")
    for key, shape in expected.items():
        if tuple(state[key].shape) != shape:
            raise WeightsRejected(f"'{key}' has shape {state[key].shape}, the model needs {shape}")
        if not np.isfinite(state[key]).all():
            raise WeightsRejected(f"'{key}' contains NaN or infinite values")
    return state


def node_fit(task: GT.NodeTask, algorithm: str, weights: Path, log: dict, metric: str,
             params: dict | None = None) -> tuple[gnn.GnnFit, np.ndarray]:
    kind = ALGORITHMS[algorithm].gnn
    fit_idx, val_idx, X, classification, n_classes, y_mean, y_std = node_inputs(task)
    params = node_params(params)
    d_out = n_classes if classification else 1
    state = load_state(weights, kind, X.shape[1], params["hidden"], d_out, params["dropout"])
    fit = gnn.GnnFit(kind, params, state, X.shape[1], d_out, 0.0, int(log.get("epochs") or 0),
                     float(log.get("seconds") or 0), y_mean, y_std, list(log.get("val_loss_history") or []))
    out = gnn.predict_node(fit, X, task.adj, classification)[val_idx]
    frame, y_val = pd.DataFrame(index=range(len(val_idx))), task._y(val_idx).reset_index(drop=True)
    if classification:
        fit.val_score = M.score(metric, GT.FixedPredictor(out.argmax(axis=1), out), frame, y_val, n_classes)
    else:
        fit.val_score = M.score(metric, GT.FixedPredictor(out), frame, y_val)
    return fit, X


def link_fit(task: GT.LinkTask, weights: Path, log: dict, metric: str,
             params: dict | None = None) -> tuple[gnn.GnnFit, np.ndarray]:
    X = GT.link_matrix(task.node_features)
    params = link_params(params)
    state = load_state(weights, "sage", X.shape[1], params["hidden"], params["hidden"], params["dropout"])
    fit = gnn.GnnFit("sage", params, state, X.shape[1], params["hidden"], 0.0, int(log.get("epochs") or 0),
                     float(log.get("seconds") or 0), history=list(log.get("val_loss_history") or []))
    emb = gnn.embeddings(fit, X, task.adj_train)
    scores = GT.dot_scores(emb, task.val_pairs)
    fit.val_score = M.ranking_score(metric, task.val_y, scores)
    return fit, X


# --- one remote run ---------------------------------------------------------------------------

MIN_RUN_SECONDS = 300      # the remote time limit; startup and queue come on top (runner)
MAX_LOG_BYTES = 1_000_000


@dataclass
class RemoteContext:
    provider: Provider
    creds: Credentials
    root: Path                                   # <workflow output>/gpu
    run_id: str                                  # short workflow id, part of the dataset name
    load_state: Callable[[str], dict]            # model key -> saved state (model_candidates.details.remote)
    save_state: Callable[[str, dict], None]
    on_event: Callable[..., None]
    should_stop: Callable[[], str | None]


def _slug(run_id: str, key: str) -> str:
    return f"mle-{run_id}-{key.replace('_', '-')}-{secrets.token_hex(2)}"[:50].rstrip("-")


def _log(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size > MAX_LOG_BYTES:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def train(ctx: RemoteContext, task, kind: str, key: str, metric: str, seconds: float,
          params: dict | None = None) -> tuple[gnn.GnnFit, dict]:
    """Upload (training data only), train on the provider's GPU, download, check and score here.
    Returns (fit, info for model_candidates.details.remote). Raises runner.RemoteFailed / JobStopped."""
    folder = ctx.root / key.removeprefix("graph_")      # short: Windows paths stop at 260 characters
    upload, output = folder / "u", folder / "o"
    saved = dict(ctx.load_state(key) or {})
    job_state = dict(saved.get("job") or {})
    slug = saved.get("slug") if job_state.get("dataset_ref") or job_state.get("fetched") else None
    run_seconds = int(max(seconds, MIN_RUN_SECONDS))
    if not job_state.get("fetched"):
        slug = slug or _slug(ctx.run_id, key)
        if not job_state.get("dataset_ref"):          # a new run: build the package again (deterministic)
            shutil.rmtree(folder, ignore_errors=True)
            if kind == "node":
                node_package(task, key, upload, run_seconds, params)
            else:
                link_package(task, upload, run_seconds, params)
    state = {"slug": slug, "job": job_state}

    def save(job: dict) -> None:
        state["job"] = job
        ctx.save_state(key, dict(state))

    save(job_state)
    job = runner.RemoteJob(slug=slug, upload_dir=upload, script=TEMPLATE, output_dir=output,
                           run_seconds=run_seconds, on_event=ctx.on_event, should_stop=ctx.should_stop,
                           save_state=save, state=job_state)
    runner.run(ctx.provider, ctx.creds, job)
    weights = output / "weights.npz"
    if not weights.is_file():
        raise runner.RemoteFailed("invalid", f"the {ctx.provider.label} run finished without weights.npz")
    log = _log(output / "train_log.json")
    try:
        fit, _ = (node_fit(task, key, weights, log, metric, params) if kind == "node"
                  else link_fit(task, weights, log, metric, params))
    except WeightsRejected as exc:
        raise runner.RemoteFailed("invalid", f"the returned weights were refused: {exc}") from None
    info = {"provider": ctx.provider.name, "label": ctx.provider.label, "where": "kaggle",
            "weights": weights.relative_to(ctx.root).as_posix(), "sha256": sha256(weights),
            "device": str(log.get("device") or "unknown")[:80], "epochs": fit.epochs,
            "best_epoch": log.get("best_epoch"), "remote_seconds": log.get("seconds"),
            "url": job_state.get("url"), "leftovers": job_state.get("leftovers") or [], "params": params or {},
            "rescored_here": True}
    ctx.save_state(key, {**state, "result": info})
    return fit, info


def load_fit(task, kind: str, key: str, metric: str, info: dict, root: Path) -> tuple[gnn.GnnFit, np.ndarray]:
    """Evaluation: the same downloaded weights (checked against the hash saved at training)."""
    path = (root / info["weights"]).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise WeightsRejected("the downloaded weights are missing; retry the training step")
    if sha256(path) != info.get("sha256"):
        raise WeightsRejected("the downloaded weights changed since training")
    log = {"epochs": info.get("epochs"), "seconds": info.get("remote_seconds")}
    user = info.get("params") or {}
    return node_fit(task, key, path, log, metric, user) if kind == "node" else link_fit(task, path, log, metric, user)
