"""
ML Engine: SetFit-style fine-tuning of a small sentence model on a remote GPU (Kaggle). Fixed
script, never generated: only the data and config.json change between runs.

Input (a private dataset): config.json, texts.jsonl (masked TRAINING texts, one JSON string per
line), and for each fold and the final fit the contrastive pairs as an int64 array (i, j, same).
No test text, no label names and no other column is ever uploaded.

Steps: download the pinned model (or MLE_MODEL_DIR in tests), then for every fold k copy the
model, fine-tune it on that fold's pairs and write the embeddings of all training texts
(emb_k.npy, float16); then fine-tune on all training pairs and write model.safetensors.
ML Engine checks the files, scores the folds itself and encodes its own test texts with the
returned weights; nothing computed here is used as a score.

Same training as ML Engine's SetFitText on CPU: mean pooling, cosine similarity, MSE loss, AdamW.
"""

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

STARTED = time.monotonic()
INPUT_ROOT = Path(os.environ.get("MLE_INPUT_ROOT", "/kaggle/input"))
OUTPUT = Path(os.environ.get("MLE_OUTPUT_DIR", "/kaggle/working"))
SAFETY_SECONDS = 90          # time to encode and write the outputs before the run's limit
ENCODE_BATCH = 64


def find_input() -> Path:
    found = sorted(INPUT_ROOT.rglob("config.json"))
    found = [p for p in found if (p.parent / "texts.jsonl").is_file()]
    if not found:
        raise SystemExit(f"config.json with texts.jsonl not found under {INPUT_ROOT}")
    return found[0].parent


def load(cfg):
    local = os.environ.get("MLE_MODEL_DIR")
    source = local or cfg["repo"]
    extra = {} if local else {"revision": cfg["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(source, **extra)
    model = AutoModel.from_pretrained(source, **extra)
    return tokenizer, model


def pooled(model, tokenizer, texts, max_tokens, device):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt").to(device)
    hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def finetune(base, tokenizer, texts, pairs, cfg, device, seconds):
    torch.manual_seed(int(cfg["seed"]))
    model = copy.deepcopy(base).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    size, started, steps = int(cfg["batch"]), time.monotonic(), 0
    for start in range(0, len(pairs), size):
        if time.monotonic() - started > seconds:
            break
        chunk = pairs[start:start + size]
        a = pooled(model, tokenizer, [texts[i] for i in chunk[:, 0]], cfg["max_tokens"], device)
        b = pooled(model, tokenizer, [texts[j] for j in chunk[:, 1]], cfg["max_tokens"], device)
        target = torch.tensor(chunk[:, 2], dtype=torch.float32, device=device)
        loss = F.mse_loss(F.cosine_similarity(a, b), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        steps += 1
    model.eval()
    return model, {"steps": steps, "pairs": int(len(pairs)),
                   "epochs": round(steps * size / max(len(pairs), 1), 3), "seconds": round(time.monotonic() - started, 1)}


@torch.no_grad()
def encode(model, tokenizer, texts, cfg, device):
    out = []
    for start in range(0, len(texts), ENCODE_BATCH):
        vectors = pooled(model, tokenizer, texts[start:start + ENCODE_BATCH], cfg["max_tokens"], device)
        out.append(F.normalize(vectors, dim=1).float().cpu().numpy())
    return np.vstack(out).astype(np.float16)


def main():
    folder = find_input()
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    texts = [json.loads(line) for line in (folder / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "folds": [], "final": None}
    tokenizer, base = load(cfg)
    fits = int(cfg["folds"]) + 1
    left = lambda: float(cfg["seconds"]) - (time.monotonic() - STARTED) - SAFETY_SECONDS  # noqa: E731
    for k in range(int(cfg["folds"])):
        pairs = np.load(folder / f"pairs_{k}.npy", allow_pickle=False)
        share = max(left() / (fits - k), 5.0)
        model, info = finetune(base, tokenizer, texts, pairs, cfg, device, share)
        np.save(OUTPUT / f"emb_{k}.npy", encode(model, tokenizer, texts, cfg, device), allow_pickle=False)
        log["folds"].append(info)
        print(f"fold {k + 1}: {info}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    pairs = np.load(folder / "pairs_final.npy", allow_pickle=False)
    model, info = finetune(base, tokenizer, texts, pairs, cfg, device, max(left(), 5.0))
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(OUTPUT / "model.safetensors"))
    log["final"] = info
    log["seconds"] = round(time.monotonic() - STARTED, 1)
    (OUTPUT / "train_log.json").write_text(json.dumps(log), encoding="utf-8")
    print(f"final: {info}", flush=True)


if __name__ == "__main__":
    main()
