"""
"Download for notebook": a ZIP that runs a trained model outside the server (Jupyter, Colab, Kaggle).
Each export is unzipped into an empty folder and run by a separate Python process that cannot see
the server's code, the way a notebook would.
"""

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app.core.config import get_settings
from app.ml import inference
from app.ml.timeseries import bundle as ts_bundle
from app.services import model_export

from tests import test_timeseries
from tests.test_registry import _register, _trained


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


def _unzip(content: bytes, dest: Path) -> Path:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = z.namelist()
        assert all(not n.startswith(("/", "..")) and ".." not in n.split("/") for n in names)
        z.extractall(dest)
    (folder,) = {n.split("/")[0] for n in names}
    return dest / folder


def _run_outside(folder: Path, code: str) -> dict:
    """Runs `code` in a separate Python started in another folder (-I: no cwd, no PYTHONPATH)."""
    script = ("import json, sys\n"
              f"sys.path.insert(0, {str(folder)!r})\n"
              "import mlengine_model, app\n"
              f"model = mlengine_model.load({str(folder)!r})\n"
              "out = {'app_file': app.__file__}\n" + code +
              "\nprint(json.dumps(out, default=str))\n")
    result = subprocess.run([sys.executable, "-I", "-c", script], cwd=folder.parent, capture_output=True,
                            text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def same_answer_outside(client, user, model_id, records, tmp_path) -> list[dict]:
    """Exports version 1, runs it outside the server on `records` and checks it matches the app's API."""
    response = client.get(f"/api/v1/models/{model_id}/versions/1/export", headers=user.headers())
    assert response.status_code == 200, response.text
    folder = _unzip(response.content, tmp_path / "export")
    out = _run_outside(folder, f"out['raw'] = model.predict_raw({records!r})")
    api = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": records},
                      headers=user.headers()).json()
    assert out["raw"]["predictions"] == api["predictions"]
    return out["raw"]["predictions"]


def test_a_registered_model_runs_outside_the_server(client, register, tmp_path):
    alice = register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]

    response = client.get(f"/api/v1/models/{model_id}/versions/1/export", headers=alice.headers())
    assert response.status_code == 200, response.text
    assert "churn-v1.zip" in response.headers["content-disposition"]
    folder = _unzip(response.content, tmp_path)
    assert folder.name == "churn-v1"
    for name in ("model.joblib", "mlengine_model.py", "requirements.txt", "example.ipynb", "example_input.csv",
                 "info.json", "README.txt", "app/ml/inference.py", "app/ml/transformers.py"):
        assert (folder / name).exists(), name

    # the server-only parts are stand-ins: no settings from .env, no web server, no secrets
    assert "Stand-in" in (folder / "app/core/config.py").read_text(encoding="utf-8")
    assert "fastapi" not in (folder / "app/core/errors.py").read_text(encoding="utf-8")
    assert not list(folder.rglob(".env*"))
    shipped = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in folder.rglob("*.py"))
    assert get_settings().secret_key.get_secret_value() not in shipped

    requirements = (folder / "requirements.txt").read_text(encoding="utf-8").split()
    assert any(r.startswith("scikit-learn==") for r in requirements)
    assert not any(r.split("==")[0] in ("fastapi", "sqlalchemy", "pydantic", "torch") for r in requirements)
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    assert info["target"] == "Survived" and info["version"] == 1 and info["scores"]
    notebook = json.loads((folder / "example.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and any("mlengine_model.load" in "".join(c["source"]) for c in notebook["cells"])

    # outside the server: the same prediction as the app's API
    example = pd.read_csv(folder / "example_input.csv")
    out = _run_outside(folder, "import pandas as pd\n"
                               f"rows = pd.read_csv({str(folder / 'example_input.csv')!r})\n"
                               "out['raw'] = model.predict_raw(rows)\n"
                               "out['table'] = model.predict(rows).to_dict(orient='records')\n"
                               "out['repr'] = repr(model)")
    assert Path(out["app_file"]).resolve().is_relative_to(folder.resolve())  # the ZIP's code, not the server's
    records = example.astype(object).where(example.notna(), None).to_dict(orient="records")
    api = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": records},
                      headers=alice.headers()).json()
    assert out["raw"]["predictions"] == api["predictions"]
    assert set(out["table"][0]) >= {"prediction", "probabilities_0", "probabilities_1"}
    assert "churn" in out["repr"]


def test_a_forecasting_model_from_the_leaderboard(client, register, tmp_path):
    alice = register()
    _, run = test_timeseries._trained(client, alice)
    response = client.get(f"/api/v1/workflows/{run['id']}/models/ts_ets/export", headers=alice.headers())
    assert response.status_code == 200, response.text
    folder = _unzip(response.content, tmp_path)
    assert not (folder / "example_input.csv").exists()  # a forecast needs no input rows
    requirements = (folder / "requirements.txt").read_text(encoding="utf-8")
    assert "statsmodels==" in requirements and "optuna==" in requirements  # imported by the forecast code

    out = _run_outside(folder, "out['rows'] = model.forecast(5).astype({'timestamp': str}).to_dict(orient='records')")
    expected = ts_bundle.forecast(joblib.load(folder / "model.joblib"), 5)
    assert [round(r["forecast"], 4) for r in out["rows"]] == [round(r["forecast"], 4) for r in expected]
    assert len(out["rows"]) == 5 and {"lower_80", "upper_95"} <= set(out["rows"][0])


def test_other_tenants_cannot_export(client, register):
    alice, bob = register(), register()
    run = _trained(client, alice)
    model_id = _register(client, alice, run["id"])["model"]["id"]
    assert client.get(f"/api/v1/models/{model_id}/versions/1/export", headers=bob.headers()).status_code == 404
    assert client.get(f"/api/v1/workflows/{run['id']}/models/logistic_regression/export",
                      headers=bob.headers()).status_code == 404


def test_every_shipped_module_imports_without_the_server(tmp_path):
    """Covers every kind of model (tables, forecasts, anomalies, text, graphs, images): the stand-ins
    replace everything the prediction code needs from the server."""
    for arcname, source in model_export._code_files().items():
        target = tmp_path / "kit" / arcname
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    modules = sorted(p.with_suffix("").as_posix().replace("/", ".").removesuffix(".__init__")
                     for p in (Path(a) for a in model_export._code_files()))
    script = ("import importlib, sys\n"
              f"sys.path.insert(0, {str(tmp_path / 'kit')!r})\n"
              f"for name in {modules!r}:\n"
              "    module = importlib.import_module(name)\n"
              f"    assert module.__file__.startswith({str(tmp_path / 'kit')!r}), name\n"
              "print(len(sys.modules))\n")
    result = subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr
    assert "fastapi" not in result.stdout


def test_pretrained_models_are_packed_with_text_and_image_models(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    (cache / "minilm_en" / "1_Pooling").mkdir(parents=True)
    (cache / "minilm_en" / "config.json").write_text("{}", encoding="utf-8")
    (cache / "minilm_en" / "1_Pooling" / "config.json").write_text("{}", encoding="utf-8")
    from app.ml.nlp import pretrained

    manifest = {"minilm_en": {"version": pretrained.EMBEDDERS["minilm_en"].revision},
                "spacy_en": {"version": "other"}}
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(get_settings(), "nlp_model_dir", cache)

    bundle = {"problem_type": "classification", "algorithm": "nlp_embed_logreg", "label": "MiniLM + LR",
              "input_schema": [{"name": "review", "kind": "text", "example": "great"}],
              "text": {"embedding_model": {"key": "minilm_en"}, "prep": {"mask_names": False}}}
    saved = tmp_path / "model.joblib"
    joblib.dump(bundle, saved)
    zipped = model_export.build(saved, bundle, name="reviews", version=2, scores=None)
    try:
        with zipfile.ZipFile(zipped) as z:
            names = set(z.namelist())
            packed_manifest = json.loads(z.read("reviews-v2/model_cache/manifest.json"))
            requirements = z.read("reviews-v2/requirements.txt").decode()
    finally:
        zipped.unlink()
    assert {"reviews-v2/model_cache/minilm_en/config.json",
            "reviews-v2/model_cache/minilm_en/1_Pooling/config.json"} <= names
    assert set(packed_manifest) == {"minilm_en"}  # only what this model needs
    assert "sentence-transformers==" in requirements and "torch==" in requirements

    # a model whose pretrained model is not on this server cannot be packed
    bundle["text"]["prep"] = {"mask_names": True, "ner_model": "spacy_en"}
    joblib.dump(bundle, saved)
    with pytest.raises(Exception) as caught:
        model_export.build(saved, bundle, name="reviews", version=2, scores=None)
    assert getattr(caught.value, "code", None) == "pretrained_model_missing"
