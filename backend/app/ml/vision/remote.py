"""
An image backbone fine-tuned on a remote GPU (Phase 7e2): what is uploaded, and how the result
comes back.

Uploaded (a private dataset in the user's own account): the TRAINING images only, each opened
safely here, shrunk to 256 px on its short side and written again as JPEG (so no EXIF / GPS),
named 00001.jpg ...; integer labels (no class names); the Trainer's own CV folds (by duplicate
group); the backbone's preprocessing numbers and the fine-tuning settings.

Back: emb_k.npy (the training images encoded by fold k's backbone) and model.safetensors (the
final backbone, no class layer). Both are checked here (no pickle; names, shapes and values must
fit the server's own pinned copy). The CV score is computed here, on the same folds as the
frozen models; the final model encodes the hidden test images here.
"""

import io
import json
import secrets
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

from app.jobs.signals import JobStopped
from app.ml import hyperparams as HP, metrics as M
from app.ml.graph.remote import RemoteContext, sha256
from app.ml.nlp import pretrained as shared
from app.ml.vision import images, models as vision_models, pretrained
from app.ml.vision.pretrained import WeightsRejected
from app.services.remote_gpu import runner

TEMPLATE = Path(__file__).resolve().parents[2] / "services" / "remote_gpu" / "templates" / "vision_finetune.py"
MIN_RUN_SECONDS = 600
MAX_LOG_BYTES = 1_000_000
SIDE = 256                   # the short side of an uploaded image (the models look at 224 px)
JPEG_QUALITY = 95
CHUNK = 256

DEFAULTS = {s["name"]: s["default"] for s in HP.VISION_FINETUNE_SPECS}


def settings(params: dict | None) -> dict:
    """The fine-tuning settings: ours, with the user's fixed values on top (Phase 7H)."""
    p = params or {}
    return {"lr": float(p.get("lr", DEFAULTS["lr"])), "epochs": int(p.get("epochs", DEFAULTS["epochs"])),
            "batch": int(p.get("batch", DEFAULTS["batch"])), "flip": bool(p.get("flip", DEFAULTS["flip"]))}


def classifier_params(params: dict | None) -> dict:
    p = params or {}
    return {"m_C": float(p.get("m_C", DEFAULTS["m_C"]))}


def shrink(blob: bytes) -> bytes:
    """Opened like every other image here (bomb guard, EXIF rotation, RGB), at most SIDE px on the
    short side, written again as JPEG: nothing of the original file but its pixels leaves."""
    image = images.open_rgb(blob)
    w, h = image.size
    if min(w, h) > SIDE:
        scale = SIDE / min(w, h)
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), images.Image.Resampling.BICUBIC)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def _preprocess(key: str) -> pretrained.Preprocess:
    config = json.loads((shared.folder(key) / "preprocessor_config.json").read_text(encoding="utf-8"))
    return pretrained.Preprocess.from_config(config)


def package(paths: list[str], labels: np.ndarray, splits: list, key: str, n_classes: int, seed: int,
            params: dict | None, folder: Path, seconds: int, on_event: Callable[..., None] = lambda *a, **k: None,
            should_stop: Callable[[], str | None] = lambda: None) -> dict:
    """paths / labels: the training split only. splits: the Trainer's CV folds (train, val) on it."""
    if not pretrained.available(key):
        raise FileNotFoundError(pretrained.missing_reason(key))
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for start in range(0, len(paths), CHUNK):
        reason = should_stop()
        if reason:
            raise JobStopped(reason)
        for i in range(start, min(start + CHUNK, len(paths))):
            (folder / "images" / f"{i + 1:05d}.jpg").write_bytes(shrink(Path(paths[i]).read_bytes()))
        done = min(start + CHUNK, len(paths))
        on_event(f"Preparing images for the remote GPU: {done:,} / {len(paths):,}", level="progress",
                 data={"prepared": done, "total": len(paths)})
    np.save(folder / "labels.npy", np.asarray(labels, dtype=np.int64), allow_pickle=False)
    np.savez(folder / "folds.npz", **{f"train_{k}": np.asarray(tr, dtype=np.int64) for k, (tr, _) in enumerate(splits)})
    backbone, prep, s = pretrained.BACKBONES[key], _preprocess(key), settings(params)
    config = {"repo": backbone.repo, "revision": backbone.revision, "dim": pretrained.dim_of(key),
              "classes": int(n_classes),
              "resize": prep.resize, "crop": prep.crop, "mean": list(prep.mean), "std": list(prep.std),
              "folds": len(splits), "seed": int(seed), "seconds": int(seconds), **s}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


def upload_mb(folder: Path) -> float:
    return round(sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2 ** 20, 1)


# --- checking what came back ------------------------------------------------------------

def fold_embeddings(output: Path, folds: int, n: int, dim: int) -> list[np.ndarray]:
    out = []
    for k in range(folds):
        path = output / f"emb_{k}.npy"
        if not path.is_file():
            raise WeightsRejected(f"fold {k + 1} did not finish on the remote GPU (no emb_{k}.npy); "
                                  "give it more time or fewer epochs")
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


def read_weights(key: str, path: Path) -> tuple[bytes, str]:
    """(safetensors bytes, sha256), refused unless they load strictly into our pinned copy."""
    if not path.is_file():
        raise WeightsRejected("the final fine-tuning did not finish on the remote GPU (no model.safetensors)")
    blob = path.read_bytes()                  # read whole: no file handle stays open (Windows)
    digest = pretrained.weights_sha256(blob)
    pretrained.load_tuned(key, blob, digest)
    return blob, digest


def read_log(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size > MAX_LOG_BYTES:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


# --- the CV score, computed here -------------------------------------------------------------

def cv_score(algorithm: str, params: dict | None, y: np.ndarray, embeddings: list[np.ndarray], splits: list,
             metric: str, n_classes: int, seed: int) -> tuple[float, float]:
    """Mean and std over the folds: fold k's classifier on fold k's embeddings, scored on its val rows."""
    algo = vision_models.ALGORITHMS[algorithm]
    model_params = {k[2:]: v for k, v in classifier_params(params).items()}
    scores = []
    for k, (train_idx, val_idx) in enumerate(splits):
        model = algo.make(model_params, seed, 1)
        model.fit(embeddings[k][train_idx], y[train_idx])
        scores.append(M.score(metric, model, embeddings[k][val_idx], y[val_idx], n_classes))
    return float(np.mean(scores)), float(np.std(scores))


# --- one remote run ---------------------------------------------------------------------------

def _slug(run_id: str, key: str) -> str:
    return f"mle-{run_id}-vft-{key.replace('_', '-')}-{secrets.token_hex(2)}"[:50].rstrip("-")


def folder_for(ctx: RemoteContext, algorithm: str) -> Path:
    key = vision_models.ALGORITHMS[algorithm].backbone
    return ctx.root / f"v{list(pretrained.BACKBONES).index(key)}"   # short: Windows paths stop at 260 characters


def train(ctx: RemoteContext, algorithm: str, paths: list[str], labels: np.ndarray, splits: list, n_classes: int,
          seed: int, params: dict | None, seconds: float) -> dict:
    """Upload, fine-tune on the provider's GPU, download and check. Returns the info saved in
    model_candidates.details.remote.result. Raises runner.RemoteFailed / JobStopped / WeightsRejected."""
    key = vision_models.ALGORITHMS[algorithm].backbone
    folder = folder_for(ctx, algorithm)
    upload, output = folder / "u", folder / "o"
    saved = dict(ctx.load_state(algorithm) or {})
    job_state = dict(saved.get("job") or {})
    slug = saved.get("slug") if job_state.get("dataset_ref") or job_state.get("fetched") else None
    run_seconds = int(max(seconds, MIN_RUN_SECONDS))
    size_mb = saved.get("upload_mb")
    if not job_state.get("fetched"):
        slug = slug or _slug(ctx.run_id, key)
        if not job_state.get("dataset_ref"):          # a new run: build the package again (deterministic)
            shutil.rmtree(folder, ignore_errors=True)
            package(paths, labels, splits, key, n_classes, seed, params, upload, run_seconds, ctx.on_event,
                    ctx.should_stop)
            size_mb = upload_mb(upload)
            ctx.on_event(f"{len(paths):,} training images ready to upload ({size_mb} MB)")
    state = {"slug": slug, "job": job_state, "upload_mb": size_mb}

    def save(job: dict) -> None:
        state["job"] = job
        ctx.save_state(algorithm, dict(state))

    save(job_state)
    job = runner.RemoteJob(slug=slug, upload_dir=upload, script=TEMPLATE, output_dir=output, run_seconds=run_seconds,
                           on_event=ctx.on_event, should_stop=ctx.should_stop, save_state=save, state=job_state,
                           internet=True)
    runner.run(ctx.provider, ctx.creds, job)
    files = {p.name: p for p in output.rglob("*") if p.is_file()}
    fold_embeddings(output, len(splits), len(paths), pretrained.dim_of(key))               # refuse early, before any scoring
    weights = files.get("model.safetensors") or output / "model.safetensors"
    _, digest = read_weights(key, weights)
    log = read_log(files.get("train_log.json") or output / "train_log.json")
    final = log.get("final") or {}
    info = {"provider": ctx.provider.name, "label": ctx.provider.label, "where": "kaggle",
            "output": output.relative_to(ctx.root).as_posix(), "weights": weights.relative_to(ctx.root).as_posix(),
            "sha256": digest, "file_sha256": sha256(weights), "device": str(log.get("device") or "unknown")[:80],
            "folds": len(splits), "images": len(paths), "upload_mb": size_mb, "steps": final.get("steps"),
            "epochs": final.get("epochs"), "stopped_early": bool(final.get("stopped_early")),
            "remote_seconds": log.get("seconds"), "settings": settings(params), "url": job_state.get("url"),
            "leftovers": job_state.get("leftovers") or [], "rescored_here": True}
    ctx.save_state(algorithm, {**state, "result": info})
    return info


def resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise WeightsRejected("a result path points outside this run's folder")
    return path
