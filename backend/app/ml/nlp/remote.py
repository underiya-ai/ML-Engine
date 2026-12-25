"""
Fine-tuned MiniLM (SetFit) trained on a remote GPU (Phase 7R2): what is uploaded, and how the
result comes back.

Uploaded (a private dataset in the user's own account): the masked, joined TRAINING texts, and
for each CV fold and the final fit the contrastive pairs (made here, by the same code and seed as
on CPU). No test text, no label name and no other column leaves the server.

Back: emb_k.npy (the training texts encoded by fold k's model) and model.safetensors (the final
model). Both are checked here (no pickle; names, shapes and values must fit the server's own copy
of the pinned model). The CV score is computed here: fold k's classifier is trained on fold k's
embeddings and scored on fold k's validation rows, exactly the folds the other models use.
"""

import copy
import json
import secrets
import shutil
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from app.ml import metrics as M
from app.ml.graph.remote import RemoteContext, sha256
from app.ml.nlp import featurize, pretrained
from app.ml.nlp.text import join_columns
from app.services.remote_gpu import runner

TEMPLATE = Path(__file__).resolve().parents[2] / "services" / "remote_gpu" / "templates" / "nlp_setfit.py"
KEY = "nlp_setfit"
MIN_RUN_SECONDS = 300
MAX_LOG_BYTES = 1_000_000


class WeightsRejected(Exception):
    pass


def settings(params: dict | None) -> dict:
    """The fine-tuning settings: ours, with the user's fixed values on top (Phase 7H)."""
    p = params or {}
    return {"lr": float(p.get("lr", featurize.SETFIT_LR)),
            "pairs_per_text": int(p.get("pairs_per_text", featurize.SETFIT_PAIRS_PER_TEXT)),
            "max_pairs": int(p.get("max_pairs", featurize.SETFIT_MAX_PAIRS)),
            "batch": int(p.get("batch", featurize.SETFIT_BATCH))}


def _pairs(labels: np.ndarray, rows: np.ndarray, seed: int, s: dict) -> np.ndarray:
    """Pairs of the given training rows as (i, j, same) with i, j positions in the uploaded texts."""
    local = featurize.contrastive_pairs(labels[rows], seed, s["pairs_per_text"], s["max_pairs"])
    out = np.asarray([(rows[i], rows[j], int(same)) for i, j, same in local], dtype=np.int64)
    return out.reshape(-1, 3)


def package(texts: list[str], labels: np.ndarray, splits: list, embed_key: str, seed: int, params: dict | None,
            folder: Path, seconds: int) -> dict:
    """texts / labels: the training split only. splits: the Trainer's CV folds (train, val) on it."""
    folder.mkdir(parents=True, exist_ok=True)
    s = settings(params)
    labels = np.asarray(labels)
    with open(folder / "texts.jsonl", "w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps(str(text), ensure_ascii=False) + "\n")
    for k, (train_idx, _) in enumerate(splits):
        np.save(folder / f"pairs_{k}.npy", _pairs(labels, np.asarray(train_idx), seed, s), allow_pickle=False)
    np.save(folder / "pairs_final.npy", _pairs(labels, np.arange(len(texts)), seed, s), allow_pickle=False)
    model = pretrained.EMBEDDERS[embed_key]
    config = {"repo": model.repo, "revision": model.revision, "dim": model.dim, "max_tokens": featurize.MAX_TOKENS,
              "folds": len(splits), "seed": int(seed), "seconds": int(seconds), "lr": s["lr"], "batch": s["batch"]}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


# --- checking what came back ------------------------------------------------------------

def fold_embeddings(output: Path, folds: int, n: int, dim: int) -> list[np.ndarray]:
    out = []
    for k in range(folds):
        path = output / f"emb_{k}.npy"
        if not path.is_file():
            raise WeightsRejected(f"fold {k + 1} did not finish on the remote GPU (no emb_{k}.npy); "
                                  "give it more time or fewer pairs")
        try:
            values = np.load(path, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001 - not a numpy array
            raise WeightsRejected(f"emb_{k}.npy is not a valid array ({type(exc).__name__})")
        if values.shape != (n, dim):
            raise WeightsRejected(f"emb_{k}.npy has shape {values.shape}, expected {(n, dim)}")
        values = values.astype(np.float32)
        if not np.isfinite(values).all():
            raise WeightsRejected(f"emb_{k}.npy contains NaN or infinite values")
        out.append(values)
    return out


def load_finetuned(embed_key: str, weights: Path):
    """The server's own copy of the pinned model with the downloaded weights (strict, no pickle)."""
    import torch
    from safetensors.torch import load_file

    base = pretrained.load_embedder(embed_key)
    model = copy.deepcopy(base)
    auto = model[0].auto_model
    expected = {k: tuple(v.shape) for k, v in auto.state_dict().items()}
    try:
        state = load_file(str(weights))
    except Exception as exc:  # noqa: BLE001 - not a safetensors file
        raise WeightsRejected(f"the result file is not valid weights ({type(exc).__name__})")
    if set(state) != set(expected):
        missing, extra = sorted(set(expected) - set(state))[:5], sorted(set(state) - set(expected))[:5]
        raise WeightsRejected(f"the weights do not match the model (missing {missing}, unexpected {extra})")
    for key, shape in expected.items():
        if tuple(state[key].shape) != shape:
            raise WeightsRejected(f"'{key}' has shape {tuple(state[key].shape)}, the model needs {shape}")
        if state[key].is_floating_point() and not torch.isfinite(state[key]).all():
            raise WeightsRejected(f"'{key}' contains NaN or infinite values")
    auto.load_state_dict(state, strict=True)
    model.eval()
    return model


def read_log(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size > MAX_LOG_BYTES:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


# --- the CV score, computed here -------------------------------------------------------------

class LookupText(BaseEstimator, TransformerMixin):
    """Text columns -> the vector a fold's model gave that (joined) text; used only for CV here."""

    def __init__(self, columns: list[str], table: dict | None = None):
        self.columns = columns
        self.table = table

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = join_columns(X, self.columns).tolist()
        missing = [t for t in texts if t not in self.table]
        if missing:
            raise ValueError(f"{len(missing)} text(s) have no remote embedding")
        return np.vstack([self.table[t] for t in texts])

    def get_feature_names_out(self, input_features=None):
        dim = len(next(iter(self.table.values()))) if self.table else 0
        return np.asarray([f"tuned_{i}" for i in range(dim)], dtype=object)


def cv_score(trainer, algorithm: str, params: dict, texts: list[str], embeddings: list[np.ndarray],
             splits: list) -> tuple[float, float]:
    """Mean and std over the folds, like Trainer.evaluate, with fold k's embeddings as the text features."""
    scores = []
    for k, (train_idx, val_idx) in enumerate(splits):
        table = {t: embeddings[k][i] for i, t in enumerate(texts)}
        pipe = trainer._pipeline(algorithm, params)
        pipe.set_params(features__text=LookupText(trainer.data.text_columns, table))
        pipe.fit(trainer.X.iloc[train_idx], trainer.y.iloc[train_idx])
        scores.append(M.score(trainer.plan.metric, pipe, trainer.X.iloc[val_idx], trainer.y.iloc[val_idx],
                              trainer.n_classes))
    return float(np.mean(scores)), float(np.std(scores))


# --- one remote run ---------------------------------------------------------------------------

def _slug(run_id: str) -> str:
    return f"mle-{run_id}-nlp-setfit-{secrets.token_hex(2)}"[:50].rstrip("-")


def train(ctx: RemoteContext, texts: list[str], labels: np.ndarray, splits: list, embed_key: str, seed: int,
          params: dict | None, seconds: float) -> dict:
    """Upload, fine-tune on the provider's GPU, download and check. Returns the info saved in
    model_candidates.details.remote.result. Raises runner.RemoteFailed / JobStopped / WeightsRejected."""
    folder = ctx.root / "setfit"                       # short: Windows paths stop at 260 characters
    upload, output = folder / "u", folder / "o"
    saved = dict(ctx.load_state(KEY) or {})
    job_state = dict(saved.get("job") or {})
    slug = saved.get("slug") if job_state.get("dataset_ref") or job_state.get("fetched") else None
    run_seconds = int(max(seconds, MIN_RUN_SECONDS))
    if not job_state.get("fetched"):
        slug = slug or _slug(ctx.run_id)
        if not job_state.get("dataset_ref"):          # a new run: build the package again (deterministic)
            shutil.rmtree(folder, ignore_errors=True)
            package(texts, labels, splits, embed_key, seed, params, upload, run_seconds)
    state = {"slug": slug, "job": job_state}

    def save(job: dict) -> None:
        state["job"] = job
        ctx.save_state(KEY, dict(state))

    save(job_state)
    job = runner.RemoteJob(slug=slug, upload_dir=upload, script=TEMPLATE, output_dir=output, run_seconds=run_seconds,
                           on_event=ctx.on_event, should_stop=ctx.should_stop, save_state=save, state=job_state,
                           internet=True)
    runner.run(ctx.provider, ctx.creds, job)
    files = {p.name: p for p in output.rglob("*") if p.is_file()}
    dim = pretrained.EMBEDDERS[embed_key].dim
    fold_embeddings(output, len(splits), len(texts), dim)               # refuse early, before any scoring
    weights = files.get("model.safetensors")
    if weights is None:
        raise WeightsRejected("the final fine-tuning did not finish on the remote GPU (no model.safetensors)")
    log = read_log(files.get("train_log.json") or output / "train_log.json")
    final = log.get("final") or {}
    info = {"provider": ctx.provider.name, "label": ctx.provider.label, "where": "kaggle",
            "output": output.relative_to(ctx.root).as_posix(), "weights": weights.relative_to(ctx.root).as_posix(),
            "sha256": sha256(weights), "device": str(log.get("device") or "unknown")[:80],
            "folds": len(splits), "steps": final.get("steps"), "pairs": final.get("pairs"),
            "epochs": final.get("epochs"), "remote_seconds": log.get("seconds"), "settings": settings(params),
            "url": job_state.get("url"), "leftovers": job_state.get("leftovers") or [], "rescored_here": True}
    ctx.save_state(KEY, {**state, "result": info})
    return info


def resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise WeightsRejected("a result path points outside this run's folder")
    return path
