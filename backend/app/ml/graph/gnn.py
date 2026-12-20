"""
Small graph neural networks in plain PyTorch (CPU, full batch).

PyTorch Geometric does not import on our torch version (Phase 7d step 1), and these two models
need only a sparse matrix multiply:
    GCN        h' = Â h W            Â = D^-1/2 (A + I) D^-1/2
    GraphSAGE  h' = h W_self + mean(neighbours) W_neigh
Fixed recipe (2 layers, early stopping on the validation nodes / edges); not tuned by Optuna.

Leakage: node models compute the loss on training nodes only (holdout labels never enter);
link models pass messages over the TRAINING graph only, and training negatives are checked
against training edges only (the model may not learn which pairs are test edges).
"""

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from app.jobs.signals import JobStopped


DEFAULTS = {"hidden": 64, "lr": 0.01, "dropout": 0.5, "weight_decay": 5e-4, "max_epochs": 300, "patience": 30}
CHECK_EVERY = 5


def available() -> str | None:
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return f"PyTorch is not available on this server ({type(exc).__name__})"
    return None


def _torch():
    import torch

    return torch


def to_torch(matrix: sp.spmatrix):
    torch = _torch()
    coo = matrix.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data), coo.shape, check_invariants=False).coalesce()


def gcn_norm(adj: sp.csr_matrix) -> sp.csr_matrix:
    a = adj + sp.identity(adj.shape[0], format="csr")
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = 1.0 / np.sqrt(degree)
    return (sp.diags(inv) @ a @ sp.diags(inv)).tocsr()


def mean_norm(adj: sp.csr_matrix) -> sp.csr_matrix:
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    return (sp.diags(inv) @ adj).tocsr()


def _models():
    torch = _torch()
    nn = torch.nn

    class GCN(nn.Module):
        def __init__(self, d_in, hidden, d_out, dropout):
            super().__init__()
            self.l1, self.l2, self.dropout = nn.Linear(d_in, hidden), nn.Linear(hidden, d_out), dropout

        def forward(self, x, a):
            h = torch.relu(torch.sparse.mm(a, self.l1(x)))
            h = nn.functional.dropout(h, self.dropout, self.training)
            return torch.sparse.mm(a, self.l2(h))

    class SAGE(nn.Module):
        def __init__(self, d_in, hidden, d_out, dropout):
            super().__init__()
            self.s1, self.n1 = nn.Linear(d_in, hidden), nn.Linear(d_in, hidden, bias=False)
            self.s2, self.n2 = nn.Linear(hidden, d_out), nn.Linear(hidden, d_out, bias=False)
            self.dropout = dropout

        def forward(self, x, a):
            h = torch.relu(self.s1(x) + self.n1(torch.sparse.mm(a, x)))
            h = nn.functional.dropout(h, self.dropout, self.training)
            return self.s2(h) + self.n2(torch.sparse.mm(a, h))

    return {"gcn": GCN, "sage": SAGE}


def _norm(kind: str, adj: sp.csr_matrix) -> sp.csr_matrix:
    return gcn_norm(adj) if kind == "gcn" else mean_norm(adj)


@dataclass
class GnnFit:
    kind: str
    params: dict
    state: dict                     # best weights (numpy arrays, picklable without torch tensors)
    d_in: int
    d_out: int
    val_score: float
    epochs: int
    seconds: float
    y_mean: float = 0.0
    y_std: float = 1.0
    history: list = field(default_factory=list)


def _state_numpy(model) -> dict:
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def _build(fit: GnnFit):
    torch = _torch()
    model = _models()[fit.kind](fit.d_in, fit.params["hidden"], fit.d_out, fit.params["dropout"])
    model.load_state_dict({k: torch.from_numpy(v) for k, v in fit.state.items()})
    model.eval()
    return model


def _guard(check, deadline: float, epoch: int) -> bool:
    """True = stop now (time budget); a user Stop raises JobStopped."""
    if epoch % CHECK_EVERY == 0:
        reason = check()
        if reason:
            raise JobStopped(reason)
    return time.monotonic() > deadline


def fit_node(kind: str, X: np.ndarray, adj: sp.csr_matrix, y: np.ndarray, train_idx: np.ndarray,
             val_idx: np.ndarray, *, classification: bool, n_classes: int, seed: int, deadline: float,
             check, val_score, threads: int, params: dict | None = None) -> GnnFit:
    """y: one value per node (only train / val positions are read). val_score(outputs_of_val_nodes) -> higher
    is better (probabilities for classification, values for regression)."""
    torch = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, threads))
    p = {**DEFAULTS, **(params or {})}
    started = time.perf_counter()
    x = torch.from_numpy(np.asarray(X, dtype=np.float32))
    a = to_torch(_norm(kind, adj))
    y_mean, y_std = 0.0, 1.0
    if classification:
        target = torch.from_numpy(np.where(np.isnan(y.astype(float)), 0, y).astype(np.int64))
        d_out = n_classes
    else:
        train_values = y[train_idx].astype(float)
        y_mean, y_std = float(train_values.mean()), float(train_values.std() or 1.0)
        target = torch.from_numpy(((np.nan_to_num(y.astype(float)) - y_mean) / y_std).astype(np.float32))
        d_out = 1
    model = _models()[kind](x.shape[1], p["hidden"], d_out, p["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    train_t = torch.from_numpy(train_idx.astype(np.int64))
    best, best_state, best_epoch, history = -np.inf, _state_numpy(model), 0, []
    epoch = 0
    for epoch in range(1, p["max_epochs"] + 1):
        if _guard(check, deadline, epoch):
            break
        model.train()
        optimizer.zero_grad()
        out = model(x, a)
        if classification:
            loss = torch.nn.functional.cross_entropy(out[train_t], target[train_t])
        else:
            loss = torch.nn.functional.mse_loss(out[train_t].squeeze(1), target[train_t])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out = model(x, a)[torch.from_numpy(val_idx.astype(np.int64))]
            values = torch.softmax(out, 1).numpy() if classification else out.squeeze(1).numpy() * y_std + y_mean
        score = float(val_score(values))
        history.append(round(score, 6))
        if score > best:
            best, best_state, best_epoch = score, _state_numpy(model), epoch
        elif epoch - best_epoch >= p["patience"]:
            break
    return GnnFit(kind, p, best_state, x.shape[1], d_out, float(best), epoch, time.perf_counter() - started,
                  y_mean, y_std, history)


def predict_node(fit: GnnFit, X: np.ndarray, adj: sp.csr_matrix, classification: bool) -> np.ndarray:
    torch = _torch()
    model = _build(fit)
    with torch.no_grad():
        out = model(torch.from_numpy(np.asarray(X, dtype=np.float32)), to_torch(_norm(fit.kind, adj)))
    if classification:
        return torch.softmax(out, 1).numpy()
    return out.squeeze(1).numpy() * fit.y_std + fit.y_mean


def embeddings(fit: GnnFit, X: np.ndarray, adj: sp.csr_matrix) -> np.ndarray:
    torch = _torch()
    model = _build(fit)
    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(X, dtype=np.float32)), to_torch(_norm(fit.kind, adj))).numpy()


def fit_link(X: np.ndarray, adj_train: sp.csr_matrix, train_pos: np.ndarray, val_pos: np.ndarray,
             val_neg: np.ndarray, *, seed: int, deadline: float, check, val_score, threads: int,
             params: dict | None = None) -> GnnFit:
    """GraphSAGE encoder + dot product. val_score(scores_pos, scores_neg) -> higher is better."""
    torch = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, threads))
    rng = np.random.default_rng(seed)
    p = {**DEFAULTS, "dropout": 0.0, **(params or {})}
    started = time.perf_counter()
    n = adj_train.shape[0]
    x = torch.from_numpy(np.asarray(X, dtype=np.float32))
    a = to_torch(mean_norm(adj_train))
    model = _models()["sage"](x.shape[1], p["hidden"], p["hidden"], p["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    tp = train_pos.astype(np.int64)
    known = np.unique(np.minimum(tp[:, 0], tp[:, 1]) * n + np.maximum(tp[:, 0], tp[:, 1]))
    pos_t = torch.from_numpy(train_pos.astype(np.int64))
    best, best_state, best_epoch, history = -np.inf, _state_numpy(model), 0, []
    epoch = 0

    def dot(h, pairs):
        return (h[pairs[:, 0]] * h[pairs[:, 1]]).sum(1)

    for epoch in range(1, p["max_epochs"] + 1):
        if _guard(check, deadline, epoch):
            break
        u, v = rng.integers(0, n, len(train_pos)), rng.integers(0, n, len(train_pos))
        ok = (u != v) & ~np.isin(np.minimum(u, v) * n + np.maximum(u, v), known)
        neg_t = torch.from_numpy(np.column_stack([u[ok], v[ok]]).astype(np.int64))
        model.train()
        optimizer.zero_grad()
        h = model(x, a)
        logits = torch.cat([dot(h, pos_t), dot(h, neg_t)])
        labels = torch.cat([torch.ones(len(pos_t)), torch.zeros(len(neg_t))])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            h = model(x, a)
            sp_ = dot(h, torch.from_numpy(val_pos.astype(np.int64))).numpy()
            sn_ = dot(h, torch.from_numpy(val_neg.astype(np.int64))).numpy()
        score = float(val_score(sp_, sn_))
        history.append(round(score, 6))
        if score > best:
            best, best_state, best_epoch = score, _state_numpy(model), epoch
        elif epoch - best_epoch >= p["patience"]:
            break
    return GnnFit("sage", p, best_state, x.shape[1], p["hidden"], float(best), epoch, time.perf_counter() - started,
                  history=history)
