"""Phase 7e: image datasets (ZIP upload), pretrained image models and the Vision agent."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app.core.config import get_settings
from app.services.storage import get_storage


COLOURS = {"red": (220, 40, 40), "blue": (40, 60, 220), "green": (40, 180, 70)}


def picture(colour: str, seed: int, size: int = 48, fmt: str = "PNG") -> bytes:
    """A small coloured square with noise and a shape, so every image differs."""
    rng = np.random.default_rng(seed)
    base = np.array(COLOURS[colour], dtype=np.float32)
    pixels = np.clip(base + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
    x, y = rng.integers(4, size - 16, 2)
    pixels[y:y + 10, x:x + 10] = 255 - pixels[y:y + 10, x:x + 10]
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format=fmt)
    return out.getvalue()


def make_zip(files: dict[str, bytes], symlink: str | None = None) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, "../../etc/passwd")
    return out.getvalue()


def class_zip(per_class: int = 12, classes=("red", "blue"), root: str = "shapes") -> bytes:
    files = {f"{root}/{c}/{c}_{i}.png": picture(c, seed=hash((c, i)) % 10_000) for c in classes
             for i in range(per_class)}
    return make_zip(files)


def upload_zip(user, data: bytes, name: str = "shapes.zip"):
    return user.client.post("/api/v1/datasets/upload", headers=user.headers(),
                            files={"file": (name, io.BytesIO(data), "application/zip")})


def manifest_of(client, user, dataset_id: str, number: int = 1) -> pd.DataFrame:
    import uuid

    from sqlalchemy import select

    from app.db.session import get_sessionmaker
    from app.models import DatasetVersion

    with get_sessionmaker()() as db:
        version = db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == uuid.UUID(dataset_id),
                                                         DatasetVersion.version == number))
        return pd.read_parquet(get_storage().path(version.storage_key))


# --- V2: upload ---------------------------------------------------------------------------

def test_class_folder_zip_becomes_an_image_manifest(client, register):
    alice = register()
    files = {f"shapes/{c}/{c}_{i}.png": picture(c, i) for c in ("red", "blue") for i in range(3)}
    files.update({"shapes/red/broken.jpg": b"not really a jpeg", "__MACOSX/shapes/._red_0.png": b"x",
                  "shapes/notes.txt": b"hello", "shapes/blue/CON.png": picture("blue", 99)})
    response = upload_zip(alice, make_zip(files))
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["version"]["format"] == "parquet" and body["rows"] == 8
    frame = manifest_of(client, alice, body["id"])
    assert sorted(frame["label"].unique()) == ["blue", "red"]
    assert frame["broken"].sum() == 1 and "readable" in frame.loc[frame["broken"], "broken_reason"].iloc[0]
    assert all(p.rsplit("/", 1)[1][:6].isdigit() for p in frame["image"])      # new short names, never CON.png
    assert "shapes/blue/CON.png" in set(frame["original_name"])
    assert get_storage().path(frame["image"].iloc[0]).exists()
    key = frame["image"].iloc[0].rsplit("/images/", 1)[0] + "/original.zip"
    assert get_storage().path(key).exists()                                       # the upload is kept as is


@pytest.mark.parametrize("name, code", [("../evil.png", "unsafe_zip"), ("/abs/evil.png", "unsafe_zip"),
                                        ("C:/win/evil.png", "unsafe_zip")])
def test_unsafe_paths_are_refused(client, register, name, code):
    alice = register()
    response = upload_zip(alice, make_zip({"ok/a.png": picture("red", 1), name: picture("red", 2)}))
    assert response.status_code == 400 and response.json()["error"]["code"] == code, response.text
    assert client.get("/api/v1/datasets", headers=alice.headers()).json()["total"] == 0


def test_links_bombs_and_empty_zips_are_refused(client, register, monkeypatch):
    alice = register()
    response = upload_zip(alice, make_zip({"a/x.png": picture("red", 1)}, symlink="a/link.png"))
    assert response.json()["error"]["code"] == "unsafe_zip"
    bomb = make_zip({"a/zeros.png": b"\0" * (8 << 20)})                   # 8 MB of zeros packs ~1000x
    assert upload_zip(alice, bomb).json()["error"]["code"] == "unsafe_zip"
    assert upload_zip(alice, make_zip({"a/readme.txt": b"hi"})).json()["error"]["code"] == "no_images"
    assert upload_zip(alice, b"PK not a zip").json()["error"]["code"] == "invalid_zip"
    monkeypatch.setattr(get_settings(), "image_zip_max_images", 3)
    response = upload_zip(alice, class_zip(per_class=2))
    assert response.json()["error"]["code"] == "too_many_images"


def test_images_in_one_folder_have_no_labels(client, register):
    alice = register()
    body = upload_zip(alice, make_zip({f"photos/{i}.jpg": picture("green", i, fmt="JPEG") for i in range(4)})).json()
    frame = manifest_of(client, alice, body["id"])
    assert frame["label"].isna().all()


def test_decompression_bomb_and_odd_modes(monkeypatch):
    from app.ml.vision import images

    monkeypatch.setattr(get_settings(), "image_max_pixels", 1000)
    with pytest.raises(images.BadImage, match="megapixels"):
        images.inspect(picture("red", 1, size=48))
    monkeypatch.setattr(get_settings(), "image_max_pixels", 25_000_000)
    for mode in ("CMYK", "P", "LA", "I;16", "1"):
        out = io.BytesIO()
        Image.new("RGB", (20, 10), (10, 200, 30)).convert(mode if mode != "I;16" else "I").save(
            out, format="TIFF" if mode in ("CMYK", "I;16") else "PNG")
        assert images.open_rgb(out.getvalue()).mode == "RGB"
    assert images.thumbnail(picture("blue", 3))[:2] == b"\xff\xd8"           # always a fresh JPEG


# --- V3: thumbnails -----------------------------------------------------------------------

def test_thumbnails_are_fresh_jpegs_for_members_only(client, register):
    alice, bob = register(), register()
    body = upload_zip(alice, class_zip(per_class=2)).json()
    url = f"/api/v1/datasets/{body['id']}/versions/1/images/0/thumbnail?size=64"
    response = client.get(url, headers=alice.headers())
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(response.content)).size[0] <= 64
    assert client.get(url, headers=bob.headers()).status_code == 404               # another workspace
    assert client.get(url.replace("/0/", "/99/"), headers=alice.headers()).status_code == 404
    csv = alice.upload().json()["id"]                                              # a CSV dataset has no images
    assert client.get(f"/api/v1/datasets/{csv}/versions/1/images/0/thumbnail", headers=alice.headers()
                      ).status_code == 404


# --- V4: pretrained backbones and embeddings (tiny random models, no internet) -------------

@pytest.fixture
def tiny_backbones(tmp_path, monkeypatch):
    """Random one-layer DINOv2 and ResNet saved like the real ones, installed under their keys."""
    pytest.importorskip("torch")
    import json

    from transformers import Dinov2Config, Dinov2Model, ResNetConfig, ResNetModel

    from app.ml.nlp import pretrained as shared
    from app.ml.vision import pretrained as V

    root = tmp_path / "models"
    dino = Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                                    image_size=32, patch_size=8))
    dino.save_pretrained(root / "dinov2_small", safe_serialization=True)
    (root / "dinov2_small" / "preprocessor_config.json").write_text(json.dumps(
        {"size": {"shortest_edge": 40}, "crop_size": {"height": 32, "width": 32},
         "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}))
    resnet = ResNetModel(ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1]))
    resnet.save_pretrained(root / "resnet18", safe_serialization=True)
    (root / "resnet18" / "preprocessor_config.json").write_text(json.dumps(
        {"size": {"shortest_edge": 32}, "crop_pct": 0.875, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    (root / shared.MANIFEST).write_text(json.dumps({k: {"version": b.revision} for k, b in V.BACKBONES.items()}))
    monkeypatch.setattr(get_settings(), "nlp_model_dir", root)
    from app.ml.vision import train as VT

    monkeypatch.setattr(VT, "NEAR_DUPLICATE", 0.99999)   # random features make every same-colour image "alike"
    V.load.cache_clear()
    yield root
    V.load.cache_clear()


def test_backbones_embed_images_and_cache_them(tiny_backbones, tmp_path):
    from app.ml.vision import features as F, images, pretrained as V

    assert all(V.available(k) for k in V.BACKBONES)
    blobs = [picture("red", i) for i in range(5)]
    cache = tmp_path / "cache.npz"
    for key, dim in (("dinov2_small", 32), ("resnet18", 16)):
        vectors = F.embed(blobs, key, cache)
        assert vectors.shape == (5, dim) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert F.embed(blobs[:2], "dinov2_small", cache).shape == (2, 32)
    with pytest.raises(images.BadImage, match="not a file path"):
        F.ImageEmbedding("image", "resnet18").transform(pd.DataFrame({"image": ["C:/Windows/win.ini"]}))
    folder = tmp_path / "imgs"
    folder.mkdir()
    (folder / "a.png").write_bytes(blobs[0])
    step = F.ImageEmbedding("image", "resnet18", root=str(folder))
    assert step.transform(pd.DataFrame({"image": [str(folder / "a.png")]})).shape == (1, 16)
    with pytest.raises(images.BadImage, match="outside"):
        step.transform(pd.DataFrame({"image": [str(tmp_path / "cache.npz")]}))
    assert step.servable().root is None


# --- V7: groups, split and trainer --------------------------------------------------------

def test_duplicates_share_a_group_and_never_cross_the_split(tmp_path):
    from app.ml.vision import train as VT

    sha = ["a", "b", "a", "c", "d"]
    vectors = np.eye(5, dtype=np.float32)
    vectors[4] = vectors[3] * 0.999 + 0.001                       # a near copy of image 3
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    groups, pairs = VT.duplicate_groups(sha, vectors)
    assert groups[0] == groups[2] and groups[3] == groups[4] and len(set(groups)) == 3
    assert pairs and pairs[0][:2] == (3, 4)

    alike = np.ones((30, 4), dtype=np.float32) / 2              # 30 different pictures that all look the same
    groups, pairs = VT.duplicate_groups([str(i) for i in range(30)], alike)
    assert max(np.bincount(groups)) <= VT.MAX_NEAR_GROUP and len(set(groups)) >= 3

    rows = 60
    frame = pd.DataFrame({"image": [f"x/{i}.png" for i in range(rows)], "label": ["red", "blue"] * (rows // 2)})
    groups = np.repeat(np.arange(rows // 3), 3)                    # every picture three times
    data = VT.make_data(frame, target="label", groups=groups, root=tmp_path, seed=7)
    assert not set(groups[data.rows_train]) & set(groups[data.rows_test])
    assert 0.1 < len(data.rows_test) / rows < 0.35


def test_trainer_scores_tiny_backbones_with_group_folds(tiny_backbones, tmp_path):
    from app.ml.train import TrainingPlan
    from app.ml.vision import bundle as VB, models as VM, train as VT

    folder = tmp_path / "store"
    (folder / "img").mkdir(parents=True)
    rows = []
    for i in range(40):
        colour = "red" if i % 2 else "blue"
        (folder / "img" / f"{i}.png").write_bytes(picture(colour, i))
        rows.append({"image": f"img/{i}.png", "label": colour})
    frame = pd.DataFrame(rows)
    data = VT.make_data(frame, target="label", groups=np.arange(40), root=folder, seed=1)
    events = []
    frozen = [k for k in VM.ALGORITHMS if not VM.is_finetuned(k)]
    trainer = VT.VisionTrainer(data, TrainingPlan(frozen, "accuracy", 3, 30), 1,
                               on_event=lambda m, **k: events.append(m), on_result=lambda r: None,
                               should_stop=lambda: None, cache_files={k: str(tmp_path / f"{k}.npz") for k in
                                                                       ("dinov2_small", "resnet18")})
    results = trainer.run()
    assert all(r.status == "trained" for r in results.values()), {k: r.reason for k, r in results.items()}
    assert max(r.best for r in results.values()) > 0.8               # colour is easy even for random features
    pipe = trainer._pipeline("vision_resnet18_logreg", {}).fit(data.X_train, data.y_train)
    path = VB.save(pipe, algorithm="vision_resnet18_logreg", label="x", classes=data.classes, metric="accuracy",
                   directory=tmp_path / "models")
    from app.ml import inference

    bundle = inference.load_verified(path, inference.sha256_of(path), 2)
    out = inference.predict(bundle, pd.DataFrame({"image": [picture("red", 999)]}))
    assert out["predictions"][0]["prediction"] in ("red", "blue")
    from app.core.errors import BadRequest

    with pytest.raises(BadRequest, match="predict-image"):
        inference.predict(bundle, pd.DataFrame({"image": [str(folder / "img" / "1.png")]}))


# --- V5-V9: the Vision agent through the API ----------------------------------------------

def _start(client, user, data: bytes):
    dataset_id = upload_zip(user, data).json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id}, headers=user.headers())
    assert response.status_code in (200, 201), response.text
    return dataset_id, response.json()


def _decide(client, user, snap, expect=200, **body):
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", **body}, headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


def test_classification_from_class_folders_to_predict_image(client, register, tiny_backbones, tmp_path):
    alice = register()
    files = {f"shapes/{c}/{c}_{i}.png": picture(c, i + 100 * n) for n, c in enumerate(("red", "blue", "green"))
             for i in range(14)}
    files["shapes/red/copy.png"] = files["shapes/red/red_0.png"]          # an exact copy: dropped
    files["shapes/blue/clash.png"] = files["shapes/red/red_1.png"]        # one picture, two labels: dropped
    files["shapes/tiny/only.png"] = picture("red", 999)                   # a class with one image: left out
    dataset_id, snap = _start(client, alice, make_zip(files))
    assert snap["routing"]["modality"] == "image", snap.get("routing")
    review = snap["interrupt"]
    assert review["kind"] == "vision_review" and review["proposed"]["task"] == "classification"
    assert sorted(review["proposed"]["classes"]) == ["blue", "green", "red"]
    assert review["facts"]["conflicting_duplicates"] == 1
    error = _decide(client, alice, snap, expect=400, plan={"drop_duplicates": False})
    assert any(d["column"] == "drop_duplicates" for d in error["error"]["details"])
    error = _decide(client, alice, snap, expect=400, plan={"classes": ["red", "tiny"]})
    assert any(d["column"] == "tiny" for d in error["error"]["details"])
    snap = _decide(client, alice, snap)
    prep = snap["interrupt"]                                             # Phase 7e3: the preparation plan
    assert prep["kind"] == "vision_prepare_plan"
    assert prep["proposed"] == {"drop_augmented": False, "max_side": None, "test_split": "own"}
    assert next(o for o in prep["test_options"] if o["value"] == "dataset")["disabled"]
    snap = _decide(client, alice, snap)

    plan = snap["interrupt"]
    assert plan["kind"] == "vision_training_plan" and plan["features"]["images"] == 14 * 3 - 1
    options = {m["algorithm"]: m for m in plan["model_options"]}
    assert set(options) == {"vision_dinov2_small_logreg", "vision_dinov2_small_lightgbm", "vision_resnet18_logreg",
                            "vision_resnet18_lightgbm", "vision_dinov2_small_finetuned", "vision_resnet18_finetuned"}
    tuned = options["vision_resnet18_finetuned"]
    assert tuned["remote_only"] and not tuned["selected"] and "fine-tuning gains little" in tuned["warning"]
    assert {s["name"] for s in tuned["param_specs"]} == {"lr", "epochs", "batch", "flip", "m_C"}
    error = _decide(client, alice, snap, expect=400, plan={"models": ["vision_resnet18_finetuned"]})
    assert any("needs a GPU" in d["reason"] for d in error["error"]["details"])
    assert options["vision_dinov2_small_lightgbm"]["warning"] and options["vision_resnet18_logreg"]["param_specs"]
    models = ["vision_dinov2_small_logreg", "vision_resnet18_logreg"]
    done = _decide(client, alice, snap, plan={"models": models, "budget_minutes": 1,
                                              "hyperparams": {"vision_resnet18_logreg": {"m_C": {"mode": "fixed",
                                                                                             "value": 2.0}}}})
    assert done["status"] == "completed", done.get("error")
    evaluation = done["report"]["evaluation"]
    assert {r["algorithm"] for r in evaluation["leaderboard"]} == set(models)
    vision = evaluation["vision"]
    assert vision["prepared"]["dropped_copies"] == 1 and vision["prepared"]["dropped_conflicting"] == 2
    assert vision["majority_baseline"]["accuracy"] < 0.6 and vision["per_class"]
    assert vision["beats_baseline"] is True
    labels = [v["label"] for v in client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()]
    assert labels == ["original", "images_prepared"]

    best = evaluation["best"]
    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": best, "name": "colours"},
                          headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    upload = [("files", ("a.png", io.BytesIO(picture("green", 5000)), "image/png")),
              ("files", ("b.jpg", io.BytesIO(picture("red", 5001, fmt="JPEG")), "image/jpeg"))]
    response = client.post(f"/api/v1/models/{model_id}/predict-image?version=1", files=upload,
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    rows = response.json()["predictions"]
    assert [r["file"] for r in rows] == ["a.png", "b.jpg"] and set(rows[0]["probabilities"]) == {"blue", "green", "red"}
    bad = client.post(f"/api/v1/models/{model_id}/predict-image?version=1", headers=alice.headers(),
                      files=[("files", ("x.png", io.BytesIO(b"nope"), "image/png"))])
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_image"
    path = client.post(f"/api/v1/models/{model_id}/predict?version=1", headers=alice.headers(),
                       json={"records": [{"image": "C:/Windows/win.ini"}]})
    assert path.status_code == 400 and path.json()["error"]["code"] == "use_predict_image"

    # Download for notebook: the backbone is packed, and the model gives the same answer outside the server
    from tests.test_model_export import _run_outside, _unzip

    export = client.get(f"/api/v1/models/{model_id}/versions/1/export", headers=alice.headers())
    assert export.status_code == 200, export.text
    folder = _unzip(export.content, tmp_path / "export")
    backbone = "resnet18" if "resnet18" in best else "dinov2_small"
    assert (folder / "model_cache" / backbone / "config.json").exists()
    (folder.parent / "a.png").write_bytes(picture("green", 5000))
    (folder.parent / "b.jpg").write_bytes(picture("red", 5001, fmt="JPEG"))
    out = _run_outside(folder, f"out['rows'] = model.predict_images([{str(folder.parent / 'a.png')!r}, "
                               f"{str(folder.parent / 'b.jpg')!r}]).to_dict(orient='records')")
    assert [r["file"] for r in out["rows"]] == ["a.png", "b.jpg"]
    assert [r["prediction"] for r in out["rows"]] == [r["prediction"] for r in rows]


def test_images_without_labels_become_groups_and_odd_images(client, register, tiny_backbones):
    alice = register()
    files = {f"photos/{c}_{i}.png": picture(c, i + 50 * n) for n, c in enumerate(("red", "blue", "green"))
             for i in range(8)}
    dataset_id, snap = _start(client, alice, make_zip(files))
    review = snap["interrupt"]
    assert review["proposed"]["task"] == "explore"
    assert next(t for t in review["tasks"] if t["task"] == "classification")["disabled"]
    snap = _decide(client, alice, snap)
    assert snap["interrupt"]["kind"] == "vision_prepare_plan"
    snap = _decide(client, alice, snap)
    clusters = snap["interrupt"]
    assert clusters["kind"] == "vision_clusters" and clusters["suggested_k"] in [r["k"] for r in clusters["scan"]]
    error = _decide(client, alice, snap, expect=400, plan={"k": 99})
    assert error["error"]["details"][0]["column"] == "k"
    done = _decide(client, alice, snap, plan={"k": 3, "names": {"0": "Warm"}, "outlier_share": 0.1})
    assert done["status"] == "completed", done.get("error")
    vision = done["report"]["evaluation"]["vision"]
    assert vision["k"] == 3 and sum(g["size"] for g in vision["groups"]) == 24 and vision["odd_count"] == 2
    assert vision["groups"][0]["name"] == "Warm"
    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in versions] == ["original", "images_prepared", "images_clusters"]
    table = manifest_of(client, alice, dataset_id, 3)
    assert {"group", "group_name", "oddness", "is_odd"} <= set(table.columns)
