"""
The runner download (Phase 10): one ZIP with the runner program, the server's own search code
(app/ml/...) and requirements pinned to the versions this server runs. The same code folder is
uploaded with a Kaggle CPU search, so all three places search with identical code.
"""

import importlib.metadata as md
import io
import json
import shutil
import zipfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
RUNNER_DIR = BACKEND / "runner"
CODE_FILES = ("app/ml/train.py", "app/ml/models.py", "app/ml/hyperparams.py", "app/ml/metrics.py", "app/ml/imbalance.py",
              "app/ml/transformers.py", "app/ml/preprocess.py", "app/ml/search.py", "app/jobs/signals.py",
              "app/ml/timeseries/models.py", "app/ml/timeseries/backtest.py", "app/ml/timeseries/series.py")
PACKAGES = {"app/__init__.py": "", "app/ml/__init__.py": '"""The search code of the ML Engine server."""\n',
            "app/jobs/__init__.py": "", "app/ml/timeseries/__init__.py": ""}
REQUIREMENTS = ("numpy", "pandas", "scikit-learn", "pyarrow", "optuna", "lightgbm", "xgboost", "catboost", "statsmodels",
                "scipy")
RUNNER_FILES = ("mlengine_runner.py", "setup.ps1", "README.txt")


def requirements() -> str:
    lines = []
    for name in REQUIREMENTS:
        try:
            lines.append(f"{name}=={md.version(name)}")
        except md.PackageNotFoundError:
            continue
    return "\n".join(lines) + "\n"


def code_files() -> dict[str, bytes]:
    files = {path: text.encode("utf-8") for path, text in PACKAGES.items()}
    for path in CODE_FILES:
        files[path] = (BACKEND / path).read_bytes()
    return files


def copy_code(dest: Path) -> None:
    """The search code as a folder (a Kaggle upload): dest/app/ml/..."""
    for path, data in code_files().items():
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def build_zip(server_url: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name in RUNNER_FILES:
            z.write(RUNNER_DIR / name, f"MLEngineRunner/{name}")
        z.writestr("MLEngineRunner/requirements.txt", requirements())
        z.writestr("MLEngineRunner/runner.json", json.dumps({"server": server_url}, indent=2))
        for path, data in code_files().items():
            z.writestr(f"MLEngineRunner/code/{path}", data)
    return buffer.getvalue()


def clear(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
