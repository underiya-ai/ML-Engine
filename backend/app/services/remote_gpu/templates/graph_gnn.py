"""
ML Engine: graph neural network training on a remote GPU (Kaggle). Fixed script, never
generated: only config.json changes between runs.

Input (a private dataset): config.json and numpy arrays. Node ids are row numbers, features are
numbers, and only TRAINING labels are present (the test labels never leave the ML Engine
server). Output: weights.npz (the layers' arrays, no pickle) and train_log.json. ML Engine loads
the weights into the same model class and scores them on its own test data; nothing computed
here is used as a score.

Layer names and shapes must match app/ml/graph/gnn.py (the server refuses anything else).
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

STARTED = time.monotonic()
INPUT_ROOT = Path(os.environ.get("MLE_INPUT_ROOT", "/kaggle/input"))
OUTPUT = Path(os.environ.get("MLE_OUTPUT_DIR", "/kaggle/working"))
SAFETY_SECONDS = 60      # leave time to write the outputs before the run's time limit


def find_input() -> Path:
    found = sorted(INPUT_ROOT.rglob("config.json"))
    if not found:
        raise SystemExit(f"config.json not found under {INPUT_ROOT}")
    return found[0].parent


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


MODELS = {"gcn": GCN, "sage": SAGE}


def load(folder: Path, name: str) -> np.ndarray:
    return np.load(folder / f"{name}.npy", allow_pickle=False)


def main() -> None:
    folder = find_input()
    cfg = json.loads((folder / "config.json").read_text())
    p = cfg["params"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    stop_at = STARTED + max(cfg["seconds"] - SAFETY_SECONDS, 30)

    x = torch.from_numpy(load(folder, "x").astype(np.float32)).to(device)
    n = x.shape[0]
    a = torch.sparse_coo_tensor(torch.from_numpy(np.vstack([load(folder, "a_rows"), load(folder, "a_cols")])),
                                torch.from_numpy(load(folder, "a_vals").astype(np.float32)), (n, n)).coalesce().to(device)
    task = cfg["task"]
    if task == "link":
        model = SAGE(x.shape[1], p["hidden"], p["hidden"], p["dropout"]).to(device)
    else:
        model = MODELS[cfg["kind"]](x.shape[1], p["hidden"], cfg["d_out"], p["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])

    if task == "node":
        train_idx = torch.from_numpy(load(folder, "train_idx").astype(np.int64)).to(device)
        val_idx = torch.from_numpy(load(folder, "val_idx").astype(np.int64)).to(device)
        if cfg["classification"]:
            train_y = torch.from_numpy(load(folder, "train_y").astype(np.int64)).to(device)
            val_y = torch.from_numpy(load(folder, "val_y").astype(np.int64)).to(device)

            def loss_of(out, idx, y):
                return nn.functional.cross_entropy(out[idx], y)
        else:
            train_y = torch.from_numpy(load(folder, "train_y").astype(np.float32)).to(device)
            val_y = torch.from_numpy(load(folder, "val_y").astype(np.float32)).to(device)

            def loss_of(out, idx, y):
                return nn.functional.mse_loss(out[idx].squeeze(1), y)
    else:
        train_pos = load(folder, "train_pos").astype(np.int64)
        known = np.unique(np.minimum(train_pos[:, 0], train_pos[:, 1]) * n + np.maximum(train_pos[:, 0], train_pos[:, 1]))
        pos_t = torch.from_numpy(train_pos).to(device)
        val_pos = torch.from_numpy(load(folder, "val_pos").astype(np.int64)).to(device)
        val_neg = torch.from_numpy(load(folder, "val_neg").astype(np.int64)).to(device)

        def dot(h, pairs):
            return (h[pairs[:, 0]] * h[pairs[:, 1]]).sum(1)

        def link_loss(h, pos, neg):
            logits = torch.cat([dot(h, pos), dot(h, neg)])
            labels = torch.cat([torch.ones(len(pos), device=device), torch.zeros(len(neg), device=device)])
            return nn.functional.binary_cross_entropy_with_logits(logits, labels)

    best, best_state, best_epoch, history, epoch = float("inf"), None, 0, [], 0
    for epoch in range(1, p["max_epochs"] + 1):
        if time.monotonic() > stop_at:
            break
        model.train()
        optimizer.zero_grad()
        if task == "node":
            loss = loss_of(model(x, a), train_idx, train_y)
        else:
            u, v = rng.integers(0, n, len(train_pos)), rng.integers(0, n, len(train_pos))
            ok = (u != v) & ~np.isin(np.minimum(u, v) * n + np.maximum(u, v), known)
            neg_t = torch.from_numpy(np.column_stack([u[ok], v[ok]]).astype(np.int64)).to(device)
            loss = link_loss(model(x, a), pos_t, neg_t)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out = model(x, a)
            val = float(loss_of(out, val_idx, val_y) if task == "node" else link_loss(out, val_pos, val_neg))
        history.append(round(val, 6))
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= p["patience"]:
            break

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT / "weights.npz", **(best_state or {}))
    (OUTPUT / "train_log.json").write_text(json.dumps({
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "epochs": epoch, "best_epoch": best_epoch, "best_val_loss": best,
        "val_loss_history": history, "seconds": round(time.monotonic() - STARTED, 2)}))
    print(f"done: {epoch} epochs on {device}, best validation loss {best:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
