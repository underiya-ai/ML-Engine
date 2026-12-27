"""
"Download for notebook": one ZIP that runs a trained model anywhere (Jupyter, Colab, Kaggle, a script).

A plain .joblib file cannot be opened outside the server: its pipeline uses the server's own classes
(app.ml...), and text / image models also need their pretrained models. The ZIP carries all of it:

    <name>-v<n>/
      model.joblib          the saved model, byte for byte
      app/                  the server's prediction code (app/ml) with stand-ins for the server-only
                            parts (settings, web errors, remote training): no .env, no secrets
      model_cache/          pretrained models the model needs (MiniLM, spaCy, DINOv2 / ResNet), if any
      mlengine_model.py     load() + predict() / forecast() / predict_images()
      requirements.txt      the exact library versions the model was saved with
      example.ipynb         load it and predict on an example row
      example_input.csv     that example row (tables, text, anomalies)
      info.json, README.txt
"""

import ast
import json
import os
import pickle
import pickletools
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from app.ml.nlp import pretrained as nlp_pretrained

BACKEND = Path(__file__).resolve().parents[2]
KIT = BACKEND / "notebook_kit"
STUBS = KIT / "stubs"
REAL_FILES = ("app/ml", "app/jobs/__init__.py", "app/jobs/signals.py", "app/core/json_utils.py")
ALWAYS = ("numpy", "pandas", "scikit-learn", "scipy", "joblib")
TEXT_LIBRARIES = ("torch", "transformers", "sentence-transformers", "spacy")
IMAGE_LIBRARIES = ("torch", "transformers", "safetensors", "Pillow")
PIP_NAMES = {"sklearn": "scikit-learn", "PIL": "Pillow", "sentence_transformers": "sentence-transformers",
             "yaml": "PyYAML", "dateutil": "python-dateutil"}
STORED_ABOVE = 20 * 1024 * 1024  # big weight files are stored, not compressed (fast, they barely shrink)


def folder_name(name: str, version: int | None = None) -> str:
    safe = "".join(ch if (ch.isascii() and ch.isalnum()) or ch in "-_" else "_" for ch in name)[:60] or "model"
    return f"{safe}-v{version}" if version else safe


# ---------------------------------------------------------------------------
# What the model needs
# ---------------------------------------------------------------------------

def _pickled_modules(bundle: dict) -> set[str]:
    """Modules whose classes are inside the saved model (read from the pickle itself)."""
    found: set[str] = set()
    # protocol 2 names every class with a GLOBAL "module name" opcode (no memoized STACK_GLOBAL)
    for op, arg, _ in pickletools.genops(pickle.dumps(bundle, protocol=2)):
        if op.name == "GLOBAL":
            found.add(str(arg).split(" ")[0])
    return found


def _module_file(module: str) -> Path | None:
    """The file the ZIP ships for an app.* module: a stand-in when there is one, else the real code."""
    shipped = _code_files()
    rel = Path(*module.split("."))
    for name in (rel.with_suffix(".py").as_posix(), (rel / "__init__.py").as_posix()):
        if name in shipped:
            return shipped[name]
    return None


def _load_time_imports(entries: set[str]) -> set[str]:
    """Third-party packages the shipped code imports when it loads, following app.* imports
    from the entry modules (imports inside functions are optional extras and are not followed)."""
    seen: set[str] = set()
    packages: set[str] = set()
    todo = [m for m in entries if m.split(".")[0] == "app"]
    packages.update(m.split(".")[0] for m in entries if m.split(".")[0] != "app")
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        parts = module.split(".")
        for i in range(2, len(parts)):  # parent packages run their __init__ first
            todo.append(".".join(parts[:i]))
        path = _module_file(module)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = list(tree.body)
        while nodes:
            node = nodes.pop()
            if isinstance(node, (ast.If, ast.Try)):
                nodes.extend(node.body)
                continue
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                if name.split(".")[0] == "app":
                    if _module_file(name) is not None:
                        todo.append(name)
                else:
                    packages.add(name.split(".")[0])
    return packages


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def requirements(bundle: dict) -> str:
    packages = set(ALWAYS)
    entries = _pickled_modules(bundle) | {"app.ml.inference"}
    if bundle.get("problem_type") == "forecasting":
        entries.add("app.ml.timeseries.bundle")
    for module in _load_time_imports(entries):
        if module in ("app", "builtins", "__main__", "__future__") or module in sys.stdlib_module_names:
            continue
        packages.add(PIP_NAMES.get(module, module))
    if bundle.get("text"):
        packages.update(TEXT_LIBRARIES)
    if bundle.get("vision"):
        packages.update(IMAGE_LIBRARIES)
    lines = []
    for package in sorted(packages, key=str.lower):
        version = _version(package)
        if version:
            lines.append(f"{package}=={version}")
    return "\n".join(lines) + "\n"


def pretrained_keys(bundle: dict) -> list[str]:
    """Pretrained models the saved model loads at prediction time."""
    keys = []
    text = bundle.get("text") or {}
    if (text.get("embedding_model") or {}).get("key"):
        keys.append(text["embedding_model"]["key"])
    prep = text.get("prep") or {}
    if prep.get("mask_names") and prep.get("ner_model"):
        keys.append(prep["ner_model"])
    backbone = ((bundle.get("vision") or {}).get("backbone") or {}).get("key")
    if backbone:
        keys.append(backbone)
    return list(dict.fromkeys(keys))


# ---------------------------------------------------------------------------
# Building the ZIP
# ---------------------------------------------------------------------------

def _code_files() -> dict[str, Path]:
    """Served path -> file: the real prediction code, then the stand-ins (which win)."""
    files: dict[str, Path] = {}
    for entry in REAL_FILES:
        source = BACKEND / entry
        if source.is_dir():
            for path in sorted(source.rglob("*.py")):
                if "__pycache__" not in path.parts:
                    files[path.relative_to(BACKEND).as_posix()] = path
        else:
            files[entry] = source
    for path in sorted(STUBS.rglob("*.py")):
        files[path.relative_to(STUBS).as_posix()] = path
    return files


def _example_row(schema: list[dict]) -> dict:
    return {c["name"]: c.get("example") for c in schema}


def _notebook(info: dict, folder: str) -> dict:
    problem = info["problem_type"]
    if problem == "forecasting":
        use = ["forecast = model.forecast()  # the trained horizon; model.forecast(N) for N steps", "forecast"]
    elif info.get("is_image"):
        use = ["# Upload a few images next to this notebook, then:",
               "# model.predict_images([\"cat.jpg\", \"dog.jpg\"])"]
    else:
        use = ["import pandas as pd", "",
               f"data = pd.read_csv(f\"{{FOLDER}}/example_input.csv\")  # or your own rows, same columns",
               "model.predict(data)"]

    def code(lines: list[str]) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": [line + "\n" for line in lines[:-1]] + lines[-1:]}

    def text(lines: list[str]) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in lines[:-1]] + lines[-1:]}

    scores = ", ".join(f"{k}: {v}" for k, v in (info.get("scores") or {}).items() if v is not None)
    cells = [
        text([f"# {info['name']} (v{info.get('version') or '-'})", "",
              f"**{info['algorithm_label']}**, {problem}" + (f", predicts **{info['target']}**" if info.get("target") else ""),
              "", f"Scores from training on ML Engine: {scores or 'see info.json'}.", "",
              "Works in Jupyter, Google Colab and Kaggle: put the unzipped folder (or the ZIP) next to this "
              "notebook, or upload it as a Kaggle dataset, then run the cells."]),
        code(["import glob, os, sys, zipfile", "",
              f"NAME = {folder!r}",
              "if not glob.glob(f\"{NAME}/mlengine_model.py\") and os.path.exists(f\"{NAME}.zip\"):",
              "    zipfile.ZipFile(f\"{NAME}.zip\").extractall(\".\")",
              "candidates = [\".\", NAME, f\"/content/{NAME}\", *glob.glob(f\"/kaggle/input/**/{NAME}\", recursive=True)]",
              "FOLDER = next(p for p in candidates if os.path.exists(os.path.join(p, \"mlengine_model.py\")))",
              "FOLDER"]),
        text(["Install the exact library versions the model was saved with (once). "
              "If Colab asks to restart the session, restart it and run the cells again."]),
        code(["%pip install -q -r {FOLDER}/requirements.txt"]),
        code(["sys.path.insert(0, FOLDER)", "import mlengine_model", "",
              "model = mlengine_model.load(FOLDER)", "model"]),
        code(use),
        text(["`model.info` has the input columns and scores, `model.example()` gives an example row, "
              "and `model.bundle[\"pipeline\"]` is the fitted scikit-learn pipeline."]),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def _readme(info: dict, folder: str) -> str:
    return (f"ML Engine model: {info['name']} (v{info.get('version') or '-'})\n"
            f"{'=' * 40}\n\n"
            f"{info['algorithm_label']}, {info['problem_type']}"
            + (f", predicts {info['target']}" if info.get("target") else "") + "\n\n"
            "Open example.ipynb in Jupyter, Google Colab or Kaggle and run the cells. Or, in Python:\n\n"
            "    pip install -r requirements.txt\n\n"
            "    import sys; sys.path.insert(0, \"" + folder + "\")\n"
            "    import mlengine_model\n"
            "    model = mlengine_model.load(\"" + folder + "\")\n"
            "    model.predict(rows)        # tables, text, anomalies, graphs\n"
            "    model.forecast(28)         # forecasting models\n"
            "    model.predict_images([\"a.jpg\"])  # image models\n\n"
            "Use the versions in requirements.txt: a saved model only loads with the library versions it\n"
            "was saved with. The folder app/ is ML Engine's own prediction code, so the results match the app.\n"
            "Only load model files you trust: a .joblib file can run code when it is opened.\n")


def build(bundle_path: Path, bundle: dict, *, name: str, version: int | None, scores: dict | None) -> Path:
    """Write the ZIP to a temporary file and return its path (the caller deletes it after sending)."""
    folder = folder_name(name, version)
    schema = bundle.get("input_schema") or []
    problem = bundle.get("problem_type")
    is_image = bool(bundle.get("vision"))
    keys = pretrained_keys(bundle)
    missing = [k for k in keys if not _pretrained_available(k)]
    if missing:
        from app.core.errors import Conflict

        raise Conflict(f"Pretrained model(s) {', '.join(missing)} are not installed on this server, "
                       "so they cannot be packed", code="pretrained_model_missing")
    info = {
        "name": name, "version": version, "algorithm": bundle.get("algorithm"),
        "algorithm_label": bundle.get("label") or bundle.get("algorithm"), "problem_type": problem,
        "target": bundle.get("target"), "classes": bundle.get("classes"), "metric": bundle.get("metric"),
        "scores": scores or {}, "input_schema": schema, "is_image": is_image,
        "pretrained_models": keys, "library_versions": bundle.get("library_versions"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if problem == "forecasting":
        info["forecast"] = {"horizon": bundle.get("horizon"), "frequency": bundle.get("frequency"),
                            "last_timestamp": str(bundle.get("last_timestamp"))}

    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    out = Path(tmp)
    try:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            def put_file(source: Path, arcname: str) -> None:
                kind = zipfile.ZIP_STORED if source.stat().st_size > STORED_ABOVE else zipfile.ZIP_DEFLATED
                z.write(source, f"{folder}/{arcname}", compress_type=kind)

            put_file(bundle_path, "model.joblib")
            for arcname, source in _code_files().items():
                put_file(source, arcname)
            put_file(KIT / "mlengine_model.py", "mlengine_model.py")
            z.writestr(f"{folder}/requirements.txt", requirements(bundle))
            z.writestr(f"{folder}/info.json", json.dumps(info, indent=2, default=str))
            z.writestr(f"{folder}/README.txt", _readme(info, folder))
            z.writestr(f"{folder}/example.ipynb", json.dumps(_notebook(info, folder), indent=1))
            if schema and problem != "forecasting" and not is_image:
                z.writestr(f"{folder}/example_input.csv", pd.DataFrame([_example_row(schema)]).to_csv(index=False))
            if keys:
                manifest = nlp_pretrained.manifest()
                z.writestr(f"{folder}/model_cache/{nlp_pretrained.MANIFEST}",
                           json.dumps({k: manifest[k] for k in keys}, indent=2))
                for key in keys:
                    root = nlp_pretrained.folder(key)
                    for path in sorted(p for p in root.rglob("*") if p.is_file()):
                        put_file(path, f"model_cache/{key}/{path.relative_to(root).as_posix()}")
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return out


def _pretrained_available(key: str) -> bool:
    if key in nlp_pretrained.EMBEDDERS or key in nlp_pretrained.SPACY_MODELS:
        return nlp_pretrained.available(key)
    from app.ml.vision import pretrained as vision_pretrained

    return key in vision_pretrained.BACKBONES and vision_pretrained.available(key)


def remove_later(path: Path) -> None:
    """Background task after the response: the temporary ZIP goes away."""
    shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
