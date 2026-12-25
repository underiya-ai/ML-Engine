"""
Phase 7e3: Kaggle-style image uploads and the image preparation plan.

Uploads: shared top folders dropped, train/val/test folders become a split column, a labels CSV
gives the classes (by path, file name or file name without extension), augmented copies are
flagged from the CSV or their names. The preparation gate: augmented copies dropped (keeping them
is refused unless the dataset's own test split is the hidden test), large images shrunk into the
run's folder (version 1 untouched, thumbnails still served), and the dataset's test split used as
the hidden test with look-alike training images left out.
"""

import io

import pandas as pd
import pytest
from PIL import Image

from app.core.config import get_settings
from tests.test_vision import _decide, _start, make_zip, manifest_of, picture, tiny_backbones, upload_zip  # noqa: F401

COLOURS = ("red", "blue", "green")


def _kaggle_zip(per_split=(8, 3, 4), big=False, aug=2) -> bytes:
    """archive/Shapes/{train,val,test}/<colour>/..., a train.csv flagging augmented rows, and
    file names with _aug_ for some more."""
    files, rows, seed = {}, [], 0
    for split, count in zip(("train", "val", "test"), per_split):
        for colour in COLOURS:
            for i in range(count):
                seed += 1
                name = f"{colour}_{i}.png"
                files[f"archive/Shapes/{split}/{colour}/{name}"] = picture(colour, seed, size=1500 if big and seed == 1 else 48)
                if split == "train":
                    rows.append({"filepath": f"train/{colour}/{name}", "label": colour, "is_aug": 0})
            if split == "train":
                for j in range(aug):
                    seed += 1
                    name = f"{colour}_aug_{j}.png"
                    files[f"archive/Shapes/train/{colour}/{name}"] = picture(colour, seed)
                    rows.append({"filepath": f"train/{colour}/{name}", "label": colour, "is_aug": 1})
    files["archive/Shapes/train.csv"] = pd.DataFrame(rows).to_csv(index=False).encode()
    files["archive/Shapes/README.md"] = b"# shapes"
    return make_zip(files)


def test_split_folders_and_augmented_copies_are_understood(client, register):
    alice = register()
    response = upload_zip(alice, _kaggle_zip())
    assert response.status_code == 201, response.text
    manifest = manifest_of(client, alice, response.json()["id"])
    assert set(manifest["label"]) == set(COLOURS)                         # never "train" / "val" / "test"
    assert manifest["split"].value_counts().to_dict() == {"train": 30, "test": 12, "val": 9}
    assert int(manifest["augmented"].sum()) == 6
    assert manifest.loc[manifest["augmented"], "original_name"].str.contains("_aug_").all()


def test_a_labels_csv_gives_the_classes(client, register):
    alice = register()
    files, rows = {}, []
    for n in range(24):
        colour = COLOURS[n % 3]
        files[f"dataset/images/{n:03d}.jpg"] = picture(colour, n, fmt="JPEG")
        rows.append({"image_id": f"{n:03d}", "category": colour, "subset": "test" if n >= 18 else "train"})
    files["dataset/labels.csv"] = pd.DataFrame(rows).to_csv(index=False).encode()
    files["dataset/notes.csv"] = b"a,b\n1,2\n"                         # a CSV about something else: ignored
    response = upload_zip(alice, make_zip(files))
    assert response.status_code == 201, response.text
    manifest = manifest_of(client, alice, response.json()["id"])
    assert manifest["label"].value_counts().to_dict() == {c: 8 for c in COLOURS}
    assert manifest["split"].value_counts().to_dict() == {"train": 18, "test": 6}
    assert not manifest["augmented"].any()


def test_image_zips_may_be_bigger_than_csv_files(client, register, monkeypatch):
    alice = register()
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    csv = client.post("/api/v1/datasets/upload", headers=alice.headers(),
                      files={"file": ("a.csv", io.BytesIO(b"x,y\n1,2\n"), "text/csv")})
    assert csv.status_code == 400 and csv.json()["error"]["code"] == "file_too_large"
    assert upload_zip(alice, _kaggle_zip(aug=0)).status_code == 201


def test_preparation_plan_from_kaggle_layout_to_training(client, register, tiny_backbones):
    alice = register()
    dataset_id, snap = _start(client, alice, _kaggle_zip(big=True))
    assert snap["interrupt"]["kind"] == "vision_review"
    snap = _decide(client, alice, snap, plan={"backbones": ["resnet18"]})
    prep = snap["interrupt"]
    assert prep["kind"] == "vision_prepare_plan"
    assert prep["proposed"] == {"drop_augmented": True, "max_side": 1024, "test_split": "own"}
    assert prep["facts"]["augmented"] == 6 and prep["facts"]["large_images"] == 1
    assert prep["facts"]["splits"] == {"train": 30, "test": 12, "val": 9}
    assert not next(o for o in prep["test_options"] if o["value"] == "dataset")["disabled"]
    error = _decide(client, alice, snap, expect=400, plan={"drop_augmented": False})
    assert any("both sides" in d["reason"] for d in error["error"]["details"])
    error = _decide(client, alice, snap, expect=400, plan={"max_side": 64})
    assert any(d["column"] == "max_side" for d in error["error"]["details"])
    snap = _decide(client, alice, snap, plan={"test_split": "dataset"})
    assert snap["interrupt"]["kind"] == "vision_training_plan"
    done = _decide(client, alice, snap, plan={"models": ["vision_resnet18_logreg"], "budget_minutes": 1})
    assert done["status"] == "completed", done.get("error")
    vision = done["report"]["evaluation"]["vision"]
    assert vision["images_test"] == 12                                     # exactly the dataset's test folder
    prepared = vision["prepared"]
    assert prepared["dropped_augmented"] == 6 and prepared["resized"] == 1 and prepared["test_split"] == "dataset"

    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in versions] == ["original", "images_prepared"]
    original = manifest_of(client, alice, dataset_id, 1)
    assert int(original[["width", "height"]].max(axis=1).max()) == 1500   # version 1 never changes
    shrunk = manifest_of(client, alice, dataset_id, 2)
    row = int(shrunk[["width", "height"]].max(axis=1).idxmax())
    assert int(shrunk.loc[row, ["width", "height"]].max()) == 1024 and "/workflows/" in shrunk.loc[row, "image"]
    thumb = client.get(f"/api/v1/datasets/{dataset_id}/versions/2/images/{row}/thumbnail?size=64",
                       headers=alice.headers())
    assert thumb.status_code == 200 and Image.open(io.BytesIO(thumb.content)).format == "JPEG"


def test_dataset_test_split_needs_every_class(client, register, tiny_backbones):
    alice = register()
    files = {f"d/train/{c}/{i}.png": picture(c, i + 10 * n) for n, c in enumerate(COLOURS) for i in range(8)}
    files.update({f"d/test/red/t{i}.png": picture("red", 900 + i) for i in range(3)})   # blue / green missing
    _, snap = _start(client, alice, make_zip(files))
    snap = _decide(client, alice, snap, plan={"backbones": ["resnet18"]})
    option = next(o for o in snap["interrupt"]["test_options"] if o["value"] == "dataset")
    assert option["disabled"] and "no image in the dataset's test split" in option["reason"]
    error = _decide(client, alice, snap, expect=400, plan={"test_split": "dataset"})
    assert any(d["column"] == "test_split" for d in error["error"]["details"])


@pytest.mark.parametrize("name, expected", [("apple_aug_3.jpg", True), ("aug-1.png", True), ("augmented.png", True),
                                            ("august.png", False), ("sausage.png", False), ("plain.png", False)])
def test_augmented_file_names(name, expected):
    from pathlib import PurePosixPath

    from app.services.image_zip import AUG_IN_NAME

    assert bool(AUG_IN_NAME.search(PurePosixPath(name).stem)) is expected
