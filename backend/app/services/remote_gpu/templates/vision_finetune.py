"""
ML Engine: fine-tuning a pretrained image backbone on a remote GPU (Kaggle). Fixed script, never
generated: only the data and config.json change between runs.

Input (a private dataset): config.json, labels.npy (integer class per image), folds.npz
(train_k = the training positions of CV fold k) and images/00001.jpg ... (the TRAINING images
only, already resized to 256 px and re-encoded as JPEG, so no EXIF and no original names).
No test image, no class name and no file name is ever uploaded.

Steps: download the pinned backbone (or MLE_MODEL_DIR in tests). For every fold k: a copy of the
backbone + a new class layer is trained on that fold's images (random crop + flip), then every
training image is encoded WITHOUT augmentation (emb_k.npy, float16). Then the same on all
training images, and only the backbone's weights are written (model.safetensors).
ML Engine checks the files, scores the folds itself and encodes its own test images with the
returned weights; nothing computed here (not even this class layer) is used as a score.
"""

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoModel

STARTED = time.monotonic()
INPUT_ROOT = Path(os.environ.get("MLE_INPUT_ROOT", "/kaggle/input"))
OUTPUT = Path(os.environ.get("MLE_OUTPUT_DIR", "/kaggle/working"))
SAFETY_SECONDS = 120         # time to encode and write the outputs before the run's limit
ENCODE_BATCH = 64
HEAD_LR_FACTOR = 10
LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 0.01


def find_input() -> Path:
    found = [p.parent for p in sorted(INPUT_ROOT.rglob("config.json")) if (p.parent / "labels.npy").is_file()]
    if not found:
        raise SystemExit(f"config.json with labels.npy not found under {INPUT_ROOT}")
    return found[0]


def load_backbone(cfg):
    local = os.environ.get("MLE_MODEL_DIR")
    if local:
        return AutoModel.from_pretrained(local, use_safetensors=True)
    return AutoModel.from_pretrained(cfg["repo"], revision=cfg["revision"], use_safetensors=True)


# --- images: the server's preprocessing, plus augmentation while training ----------------------

def normalise(image: Image.Image, cfg) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(cfg["mean"], np.float32)) / np.asarray(cfg["std"], np.float32)
    return array.transpose(2, 0, 1)


def centre(image: Image.Image, cfg) -> np.ndarray:
    """Exactly the server's Preprocess: shortest edge to `resize`, centre crop `crop`."""
    resize, crop = int(cfg["resize"]), int(cfg["crop"])
    w, h = image.size
    scale = resize / min(w, h)
    image = image.resize((max(crop, round(w * scale)), max(crop, round(h * scale))), Image.Resampling.BICUBIC)
    w, h = image.size
    left, top = (w - crop) // 2, (h - crop) // 2
    return normalise(image.crop((left, top, left + crop, top + crop)), cfg)


def augmented(image: Image.Image, cfg, rng: random.Random) -> np.ndarray:
    """Random resized crop (60-100% of the area, aspect 3/4..4/3) and an optional mirror."""
    crop = int(cfg["crop"])
    w, h = image.size
    box = (0, 0, w, h)
    for _ in range(10):
        area = w * h * rng.uniform(0.6, 1.0)
        ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
        if 0 < cw <= w and 0 < ch <= h:
            left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
            box = (left, top, left + cw, top + ch)
            break
    image = image.crop(box).resize((crop, crop), Image.Resampling.BICUBIC)
    if cfg.get("flip", True) and rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return normalise(image, cfg)


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


# --- model -----------------------------------------------------------------------------------

def pooled(backbone, pixels):
    """The server's features(): pooler output (CLS for ViT-style, global pool for CNNs), flattened."""
    out = backbone(pixel_values=pixels)
    value = getattr(out, "pooler_output", None)
    if value is None:
        value = out.last_hidden_state[:, 0]
    return value.reshape(value.shape[0], -1)


def width(backbone) -> int:
    """The pooled vector's width, from the model's own config (ViT: hidden_size, CNN: last stage)."""
    config = backbone.config
    return int(getattr(config, "hidden_size", None) or config.hidden_sizes[-1])


def finetune(base, paths, labels, rows, cfg, device, seconds, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    backbone = copy.deepcopy(base).to(device)
    head = torch.nn.Linear(width(base), int(cfg["classes"])).to(device)
    lr = float(cfg["lr"])
    optimizer = torch.optim.AdamW([{"params": backbone.parameters(), "lr": lr},
                                   {"params": head.parameters(), "lr": lr * HEAD_LR_FACTOR}],
                                  weight_decay=WEIGHT_DECAY)
    batch, epochs = int(cfg["batch"]), int(cfg["epochs"])
    per_epoch = max(1, math.ceil(len(rows) / batch))
    total, warmup = per_epoch * epochs, per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup) * 0.5 * (
        1 + math.cos(math.pi * min(step, total) / total)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    backbone.train()
    head.train()
    started, steps, finished_epochs, stopped = time.monotonic(), 0, 0, False
    for epoch in range(epochs):
        order = list(rows)
        rng.shuffle(order)
        for start in range(0, len(order), batch):
            if time.monotonic() - started > seconds:
                stopped = True
                break
            chunk = order[start:start + batch]
            pixels = torch.from_numpy(np.stack([augmented(open_image(paths[i]), cfg, rng) for i in chunk])).to(device)
            target = torch.as_tensor(labels[chunk], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(head(pooled(backbone, pixels)), target, label_smoothing=LABEL_SMOOTHING)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            schedule.step()
            steps += 1
        if stopped:
            break
        finished_epochs = epoch + 1
    backbone.eval()
    return backbone, {"steps": steps, "epochs": finished_epochs, "images": len(rows), "stopped_early": stopped,
                      "seconds": round(time.monotonic() - started, 1)}


@torch.no_grad()
def encode(backbone, paths, cfg, device):
    out = []
    for start in range(0, len(paths), ENCODE_BATCH):
        pixels = torch.from_numpy(np.stack([centre(open_image(p), cfg) for p in paths[start:start + ENCODE_BATCH]]))
        vectors = pooled(backbone, pixels.to(device)).float()
        out.append(F.normalize(vectors, dim=1).cpu().numpy())
    return np.vstack(out).astype(np.float16)


def main():
    folder = find_input()
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    labels = np.load(folder / "labels.npy", allow_pickle=False).astype(np.int64)
    paths = [folder / "images" / f"{i + 1:05d}.jpg" for i in range(len(labels))]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} image(s) missing, e.g. {missing[:3]}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "folds": [], "final": None}
    base = load_backbone(cfg)
    folds = int(cfg["folds"])
    fits = folds + 1
    left = lambda: float(cfg["seconds"]) - (time.monotonic() - STARTED) - SAFETY_SECONDS  # noqa: E731
    with np.load(folder / "folds.npz", allow_pickle=False) as data:
        fold_rows = [data[f"train_{k}"].astype(np.int64) for k in range(folds)]
    for k in range(folds):
        share = max(left() / (fits - k), 5.0)
        backbone, info = finetune(base, paths, labels, fold_rows[k], cfg, device, share, int(cfg["seed"]) + k)
        np.save(OUTPUT / f"emb_{k}.npy", encode(backbone, paths, cfg, device), allow_pickle=False)
        log["folds"].append(info)
        print(f"fold {k + 1}: {info}", flush=True)
        del backbone
        if device == "cuda":
            torch.cuda.empty_cache()
    backbone, info = finetune(base, paths, labels, np.arange(len(labels)), cfg, device, max(left(), 5.0),
                              int(cfg["seed"]) + folds)
    state = {k: v.detach().cpu().contiguous() for k, v in backbone.state_dict().items()}
    save_file(state, str(OUTPUT / "model.safetensors"))
    log["final"] = info
    log["seconds"] = round(time.monotonic() - STARTED, 1)
    (OUTPUT / "train_log.json").write_text(json.dumps(log), encoding="utf-8")
    print(f"final: {info}", flush=True)


if __name__ == "__main__":
    main()
