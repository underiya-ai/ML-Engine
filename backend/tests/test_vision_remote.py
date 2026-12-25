"""
Phase 7e2: an image backbone fine-tuned on a remote GPU, with the offline fake of Kaggle.

The tiny random DINOv2 / ResNet of test_vision stand in for the real ones, so the real template
runs end to end without a download: package, fine-tune per fold, embeddings and weights back,
checks, CV scored here, the final model built from the returned weights (never trained again
here), a hidden-test score, a saved model that keeps its weights, and predict-image.
"""

import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app.core.config import get_settings
from app.ml.graph.remote import RemoteContext
from app.services.remote_gpu.fake import FakeProvider
from app.services.remote_gpu.provider import Credentials
from tests.test_vision import make_zip, picture, tiny_backbones  # noqa: F401 - the fixture is used by name

TOKEN = "KGAT_fake_token_alice"
TUNED = "vision_resnet18_finetuned"


def _store(tmp_path, n=36, big=False):
    folder = tmp_path / "store"
    (folder / "img").mkdir(parents=True)
    rows = []
    for i in range(n):
        colour = ("red", "blue", "green")[i % 3]
        blob = picture(colour, i, size=600 if big and i == 0 else 48)
        if big and i == 0:                                   # a large JPEG with a GPS tag
            image = Image.open(io.BytesIO(blob)).resize((600, 400))
            exif = Image.Exif()
            exif[0x8825] = {2: (51.0, 30.0, 0.0)}
            exif[0x010F] = "SecretCam"
            out = io.BytesIO()
            image.save(out, "JPEG", exif=exif)
            blob = out.getvalue()
        name = f"img/{colour}_holiday_{i}.{'jpg' if big and i == 0 else 'png'}"
        (folder / name).write_bytes(blob)
        rows.append({"image": name, "label": colour})
    return folder, pd.DataFrame(rows)


def _data(tmp_path, **kw):
    from app.ml.vision import train as VT

    folder, frame = _store(tmp_path, **kw)
    return VT.make_data(frame, target="label", groups=np.arange(len(frame)), root=folder, seed=2)


def _trainer(data, tmp_path):
    from app.ml.train import TrainingPlan
    from app.ml.vision import train as VT

    return VT.VisionTrainer(data, TrainingPlan([], "accuracy", 3, 30), 1, on_event=lambda *a, **k: None,
                            on_result=lambda r: None, should_stop=lambda: None,
                            cache_files={k: str(tmp_path / f"{k}.npz") for k in ("dinov2_small", "resnet18")})


def test_package_holds_only_shrunk_training_images(tiny_backbones, tmp_path):
    from app.ml.vision import remote as VR

    data = _data(tmp_path, big=True)
    splits = _trainer(data, tmp_path)._splits()
    paths = data.X_train["image"].tolist()
    out = tmp_path / "u"
    config = VR.package(paths, data.y_train.to_numpy(), splits, "resnet18", len(data.classes), data.seed,
                        {"epochs": 2}, out, 600)
    names = sorted(p.name for p in (out / "images").iterdir())
    assert names == [f"{i + 1:05d}.jpg" for i in range(len(paths))]           # numbers only, training split only
    assert len(names) == len(data.X_train) and len(data.X_test) > 0
    for name in names:
        with Image.open(out / "images" / name) as image:
            assert image.format == "JPEG" and min(image.size) <= VR.SIDE
            assert not image.getexif()                                         # no GPS, no camera
    everything = b"".join(p.read_bytes() for p in out.rglob("*") if p.is_file())
    for secret in (b"holiday", b"SecretCam", b"red", b"blue", b"green"):
        assert secret not in everything                                         # no file or class names
    assert np.load(out / "labels.npy").tolist() == data.y_train.tolist()
    with np.load(out / "folds.npz") as folds:
        assert [folds[f"train_{k}"].tolist() for k in range(3)] == [list(map(int, tr)) for tr, _ in splits]
    assert config["dim"] == 16 and config["epochs"] == 2 and config["classes"] == 3 and config["crop"] == 32


def test_fine_tuning_on_the_fake_gpu_is_scored_here(tiny_backbones, tmp_path, monkeypatch):
    from app.ml import evaluate as ml_eval, inference
    from app.ml.vision import bundle as VB, pretrained as V, remote as VR

    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    monkeypatch.setenv("MLE_MODEL_DIR", str(tiny_backbones / "resnet18"))
    data = _data(tmp_path)
    trainer = _trainer(data, tmp_path)
    splits = trainer._splits()
    saved, events = {}, []
    ctx = RemoteContext(provider=FakeProvider(), creds=Credentials(kind="api_token", token=TOKEN),
                        root=tmp_path / "gpu", run_id="abcd1234", load_state=lambda k: saved.get(k, {}),
                        save_state=lambda k, v: saved.__setitem__(k, v),
                        on_event=lambda m, **k: events.append(m), should_stop=lambda: None)
    info = VR.train(ctx, TUNED, data.X_train["image"].tolist(), data.y_train.to_numpy(), splits,
                    len(data.classes), data.seed, {"epochs": 2, "batch": 8, "flip": False}, 60)
    assert info["rescored_here"] and info["steps"] > 0 and info["settings"] == {
        "lr": 3e-5, "epochs": 2, "batch": 8, "flip": False}
    assert next(iter(ctx.provider.runs.values()))["internet"] is True        # the run may download the backbone
    output = VR.resolve(ctx.root, info["output"])
    embeddings = VR.fold_embeddings(output, 3, len(data.X_train), 16)
    mean, std = VR.cv_score(TUNED, {"m_C": 4.0}, data.y_train.to_numpy(), embeddings, splits, "accuracy", 3, 2)
    assert 0.0 <= mean <= 1.0 and std >= 0.0

    blob, digest = VR.read_weights("resnet18", VR.resolve(ctx.root, info["weights"]))
    assert digest == info["sha256"]
    trainer.remote[TUNED] = (blob, digest)
    assert trainer.cache_for(TUNED) != trainer.cache_for("vision_resnet18_logreg")   # never mixed with frozen
    pipe, report = ml_eval.final_fit(trainer, TUNED, {"m_C": 4.0})
    assert "accuracy" in report
    frozen = trainer._pipeline("vision_resnet18_logreg", {}).named_steps["features"].transform(data.X_test)
    tuned = pipe.named_steps["features"].transform(data.X_test)
    assert not np.allclose(frozen, tuned)                                       # the returned weights are used

    path = VB.save(pipe, algorithm=TUNED, label="Fine-tuned ResNet-18", classes=data.classes, metric="accuracy",
                   directory=tmp_path / "models")
    bundle = inference.load_verified(path, inference.sha256_of(path), 2)
    assert bundle["vision"]["fine_tuned"]["sha256"] == digest
    out = inference.predict(bundle, pd.DataFrame({"image": [picture("red", 999)]}))
    assert out["predictions"][0]["prediction"] in data.classes
    features = bundle["pipeline"].named_steps["features"]
    features.weights = features.weights[:-8] + b"\0" * 8                       # weights changed after training
    with pytest.raises(V.WeightsRejected, match="changed"):
        inference.predict(bundle, pd.DataFrame({"image": [picture("blue", 998)]}))


def test_bad_weights_and_embeddings_are_refused(tiny_backbones, tmp_path):
    import torch
    from safetensors.torch import save

    from app.ml.vision import pretrained as V, remote as VR

    model, _ = V.load("resnet18")
    state = {k: v.clone().contiguous() for k, v in model.state_dict().items()}
    good = save(state)
    assert V.load_tuned("resnet18", good, V.weights_sha256(good))[0] is not model
    key = next(k for k, v in state.items() if v.is_floating_point())
    for bad in ({k: v for k, v in state.items() if k != key}, {**state, key: torch.zeros(3, 3)},
                {**state, key: torch.full_like(state[key], float("nan"))}):
        blob = save(bad)
        with pytest.raises(V.WeightsRejected):
            V.load_tuned("resnet18", blob, V.weights_sha256(blob))
    with pytest.raises(V.WeightsRejected):
        V.load_tuned("resnet18", b"not weights", V.weights_sha256(b"not weights"))
    (tmp_path / "o").mkdir()
    np.save(tmp_path / "o" / "emb_0.npy", np.zeros((5, 10), dtype=np.float16))
    with pytest.raises(V.WeightsRejected, match="shape"):
        VR.fold_embeddings(tmp_path / "o", 1, 5, 16)
    with pytest.raises(V.WeightsRejected, match="did not finish"):
        VR.fold_embeddings(tmp_path / "o", 2, 5, 10)
    with pytest.raises(V.WeightsRejected, match="did not finish"):
        VR.read_weights("resnet18", tmp_path / "o" / "model.safetensors")


def test_api_fine_tuned_on_kaggle_while_frozen_trains_here(client, register, tiny_backbones, monkeypatch):
    """Gate rules, the Kaggle run in a thread while the frozen model trains here, CV and hidden test
    scored here, the leaderboard row, and predict-image from the registered model."""
    from app.agents.vision import training as vision_training
    from app.api.v1 import connections as connections_api
    from tests.test_remote_gpu import _allow_remote, _connect
    from tests.test_vision import _decide, _start

    provider = FakeProvider()
    monkeypatch.setattr(vision_training, "get_provider", lambda: provider)
    monkeypatch.setattr(connections_api, "get_provider", lambda: provider)
    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    monkeypatch.setenv("MLE_MODEL_DIR", str(tiny_backbones / "resnet18"))
    alice = register()
    files = {f"shapes/{c}/{c}_{i}.png": picture(c, i + 100 * n) for n, c in enumerate(("red", "blue", "green"))
             for i in range(12)}
    _, snap = _start(client, alice, make_zip(files))
    snap = _decide(client, alice, snap, plan={"backbones": ["resnet18"]})
    snap = _decide(client, alice, snap)                                  # the preparation plan as proposed
    plan = snap["interrupt"]
    assert plan["kind"] == "vision_training_plan"
    assert plan["remote"]["capable"] == [TUNED] and plan["remote"]["workspace_enabled"] is False
    error = _decide(client, alice, snap, expect=400, plan={"models": [TUNED], "where": {TUNED: "kaggle"},
                                                           "remote_consent": True})
    assert any("Remote GPU" in d["reason"] or "remote" in d["reason"].lower() for d in error["error"]["details"])
    _allow_remote(client, alice)
    _connect(client, alice)
    error = _decide(client, alice, snap, expect=400, plan={"models": [TUNED], "where": {TUNED: "kaggle"}})
    assert any("tick the box" in d["reason"] for d in error["error"]["details"])
    error = _decide(client, alice, snap, expect=400, plan={
        "models": ["vision_resnet18_logreg"], "where": {"vision_resnet18_logreg": "kaggle"}, "remote_consent": True})
    assert any("only the fine-tuned image models" in d["reason"] for d in error["error"]["details"])
    done = _decide(client, alice, snap, plan={
        "models": [TUNED, "vision_resnet18_logreg"], "budget_minutes": 1, "where": {TUNED: "kaggle"},
        "remote_consent": True, "hyperparams": {TUNED: {"epochs": {"mode": "fixed", "value": 2},
                                                        "batch": {"mode": "fixed", "value": 8}}}})
    assert done["status"] == "completed", done.get("error")
    rows = client.get(f"/api/v1/workflows/{done['id']}/models", headers=alice.headers()).json()
    board = {r["algorithm"]: r for r in (rows["items"] if isinstance(rows, dict) else rows)}
    tuned = board[TUNED]
    assert tuned["status"] == "trained", tuned.get("reason")
    assert tuned["params"]["where"] == "kaggle" and tuned["params"]["epochs"] == 2
    assert tuned["params_source"]["epochs"] == "user"
    assert tuned["cv_mean"] is not None and tuned["test_metrics"].get("accuracy") is not None
    assert board["vision_resnet18_logreg"]["status"] == "trained"
    assert len(provider.runs) == 1 and provider.deleted                        # cleaned up after the run
    leaderboard = {r["algorithm"]: r for r in done["report"]["evaluation"]["leaderboard"]}
    assert leaderboard[TUNED]["representation"] == "resnet18 (fine-tuned)"

    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": TUNED, "name": "tuned"},
                          headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    response = client.post(f"/api/v1/models/{model_id}/predict-image?version=1", headers=alice.headers(),
                           files=[("files", ("a.png", io.BytesIO(picture("green", 7000)), "image/png"))])
    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["prediction"] in ("red", "blue", "green")
