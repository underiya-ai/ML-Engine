"""
ML Engine: the hyperparameter search of tabular and time-series models on Kaggle CPU (Phase 10). Fixed script,
never generated. The private dataset holds spec.json, train.parquet (TRAINING rows only) and
code/ (ML Engine's own search code, the same files the server and the local runner use).

Output: results.json with Optuna's raw choices and cross-validated scores per model. ML Engine
checks every choice against the model's search space, rebuilds the parameters itself, fits the
final model on its server and scores it on test rows that were never uploaded.
"""

import json
import os
import sys
import time
from pathlib import Path

INPUT_ROOT = Path(os.environ.get("MLE_INPUT_ROOT", "/kaggle/input"))
OUTPUT = Path(os.environ.get("MLE_OUTPUT_DIR", "/kaggle/working"))


def find_input() -> Path:
    found = [p.parent for p in sorted(INPUT_ROOT.rglob("spec.json")) if (p.parent / "train.parquet").is_file()]
    if not found:
        raise SystemExit("spec.json / train.parquet not found in the attached dataset")
    return found[0]


def main() -> None:
    folder = find_input()
    sys.path.insert(0, str(folder / "code"))
    from app.ml import search

    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log = []

    def on_event(message, level="info", data=None):
        print(message, flush=True)
        log.append({"message": str(message)[:300], "level": level})

    results = search.run(folder, max(1, (os.cpu_count() or 2)), on_event, lambda r: None, lambda: None)
    (OUTPUT / search.RESULTS_FILE).write_text(json.dumps({"results": results, "log": log[-50:],
                                                          "seconds": round(time.monotonic() - started, 1)}),
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
