"""
An image dataset upload: a ZIP with one folder per class (cats/1.jpg, dogs/2.jpg), or images
without folders (no labels).

Phase 7e3: Kaggle-style layouts are understood too. Shared top folders (archive/Data/) are
dropped; split folders (train/, val/, test/ ...) become a `split` column with the class folder
below them; a labels CSV inside the ZIP gives the class when the folders do not (and may give a
split and an "augmented" flag); augmented copies are flagged from the CSV or their file name.

The ZIP is never extracted as is. Every entry is checked (no path tricks, no symlinks, no
encrypted entries, size and compression-ratio limits against zip bombs), every image is
decoded behind a pixel limit, and each one is written under a new short name
(images/000123.jpg). That avoids Windows reserved names (CON, PRN), the 260-character path
limit and case clashes (Cat.jpg vs cat.jpg). The original name stays in the manifest.

The result is a manifest table (one row per image) that becomes dataset version 1, so EDA,
profiles, versions and deletion work on image datasets unchanged.
"""

import hashlib
import io
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import pandas as pd

from app.core.config import get_settings
from app.core.errors import BadRequest
from app.ml.vision import images


IMAGES_FOLDER = "images"
JUNK_PARTS = {"__MACOSX", ".DS_Store", "Thumbs.db", "desktop.ini"}
DRIVE = re.compile(r"^[A-Za-z]:")
MIN_RATIO_CHECK_BYTES = 1 << 20     # tiny files compress very well; only check ratio above 1 MB
COLUMNS = ["image", "label", "original_name", "width", "height", "mode", "format", "bytes", "sha256", "broken",
           "broken_reason", "split", "augmented"]
SPLITS = {"train": "train", "training": "train", "trainset": "train", "val": "val", "valid": "val",
          "validation": "val", "dev": "val", "test": "test", "testing": "test", "testset": "test"}
CSV_EXTENSIONS = {".csv", ".tsv"}
CSV_MAX_BYTES = 20 * 1024 * 1024
CSV_MAX_FILES = 10
LABEL_NAMES = ("label", "labels", "class", "classes", "class_name", "classname", "category", "target", "species",
               "breed", "type", "y", "class_id", "label_id")
AUG_NAMES = ("is_aug", "augmented", "is_augmented", "aug", "augmentation")
SPLIT_NAMES = ("split", "subset", "set", "fold_type", "partition")
AUG_IN_NAME = re.compile(r"(^|[_\-.\s])aug(mented|mentation)?([_\-.\s\d]|$)", re.IGNORECASE)
TRUE = {"1", "true", "yes", "y", "t", "1.0"}
MATCH_SHARE = 0.8


def _unsafe(name: str) -> str | None:
    if name.startswith(("/", "\\")) or DRIVE.match(name) or name.startswith("//"):
        return "an absolute path"
    if ".." in PurePosixPath(name.replace("\\", "/")).parts:
        return "a '..' path"
    return None


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & 0o170000 == 0o120000


def _junk(parts: tuple[str, ...]) -> bool:
    return any(p in JUNK_PARTS or p.startswith("._") for p in parts)


def _read(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """At most the declared size + 1 byte: a header that lies about the size is caught."""
    with archive.open(info) as f:
        data = f.read(info.file_size + 1)
    if len(data) != info.file_size:
        raise BadRequest(f"'{info.filename}' is not the size its ZIP header says", code="invalid_zip")
    return data


def _layout(names: list[str]) -> tuple[list[str | None], list[str | None], str | None]:
    """(labels, splits, root). Shared top folders (archive/Data/) are dropped; a split folder
    (train/, val/, test/ ...) gives the split and the folder below it the class; otherwise the
    class is the first folder left. One single folder for every image means no label."""
    parts = [PurePosixPath(n).parts for n in names]
    dropped: list[str] = []
    while parts and all(len(p) >= 2 for p in parts) and len({p[0] for p in parts}) == 1 and \
            any(len(p) >= 3 for p in parts) and SPLITS.get(parts[0][0].lower()) is None:
        dropped.append(parts[0][0])
        parts = [p[1:] for p in parts]
    splits: list[str | None] = [None] * len(parts)
    folders = {p[0].lower() for p in parts if len(p) >= 2}
    if folders and all(f in SPLITS for f in folders):
        splits = [SPLITS[p[0].lower()] if len(p) >= 2 else None for p in parts]
        parts = [p[1:] if len(p) >= 2 else p for p in parts]
    labels = [p[0] if len(p) >= 2 else None for p in parts]
    root = "/".join(dropped) or None
    if len(set(labels)) == 1 and labels[0] is not None:   # every image in one folder: that is no label
        return [None] * len(labels), splits, f"{root}/{labels[0]}" if root else labels[0]
    return labels, splits, root


def _labels(names: list[str]) -> tuple[list[str | None], str | None]:
    labels, _, root = _layout(names)
    return labels, root


def _read_csv(data: bytes) -> pd.DataFrame | None:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            frame = pd.read_csv(io.BytesIO(data), dtype=str, sep=None, engine="python", encoding=encoding,
                                keep_default_na=False)
        except Exception:  # noqa: BLE001 - not a table: ignored
            continue
        return frame if frame.shape[1] >= 2 and len(frame) else None
    return None


def _keys(name: str) -> list[str]:
    """The ways a CSV may name an image: any tail of its path (Data/train/a.jpg, train/a.jpg,
    a.jpg) or its file name without extension."""
    parts = PurePosixPath(name.replace("\\", "/").strip().lstrip("./")).parts
    tails = ["/".join(parts[i:]).lower() for i in range(len(parts))]
    return tails + ([PurePosixPath(parts[-1]).stem.lower()] if parts else [])


def _find(lookup: dict[str, int], value: str) -> int | None:
    for key in _keys(value):            # the longest match first
        if key in lookup:
            return lookup[key]
    return None


def _file_column(frame: pd.DataFrame, lookup: dict[str, int]) -> tuple[str | None, int]:
    best, hits = None, 0
    for column in frame.columns:
        count = sum(_find(lookup, v) is not None for v in frame[column].astype(str).head(20_000))
        if count > hits:
            best, hits = column, count
    return best, hits


def _pick(frame: pd.DataFrame, names: tuple[str, ...], skip: set[str]) -> str | None:
    by_name = {str(c).strip().lower(): c for c in frame.columns if c not in skip}
    return next((by_name[n] for n in names if n in by_name), None)


def _label_column(frame: pd.DataFrame, skip: set[str], images: int) -> str | None:
    named = _pick(frame, LABEL_NAMES, skip)
    if named is not None:
        return named
    for column in frame.columns:
        if column in skip:
            continue
        unique = frame[column].nunique()
        if 2 <= unique <= max(2, images // 2):
            return column
    return None


def _csv_labels(archive: zipfile.ZipFile, csvs: list[zipfile.ZipInfo], names: list[str]) -> dict:
    """Labels / splits / augmented flags from CSV files in the ZIP (rules only). Returns
    {"label": [...], "split": [...], "augmented": [...], "used": [...], "columns": {...}} with None
    where a CSV says nothing; an empty dict when no CSV describes the images."""
    lookup: dict[str, int] = {}
    ambiguous: set[str] = set()
    for i, name in enumerate(names):
        for key in set(_keys(name)):
            if key in lookup and lookup[key] != i:
                ambiguous.add(key)
            lookup.setdefault(key, i)
    for key in ambiguous:                 # a bare file name shared by two images says nothing
        lookup.pop(key, None)
    tables = []
    for info in csvs[:CSV_MAX_FILES]:
        frame = _read_csv(_read(archive, info))
        if frame is None:
            continue
        column, hits = _file_column(frame, lookup)
        if column is None or hits < MATCH_SHARE * min(len(frame), 20_000):
            continue
        tables.append((info.filename, frame, column))
    if not tables:
        return {}
    out = {"label": [None] * len(names), "split": [None] * len(names), "augmented": [None] * len(names),
           "used": [], "columns": {}}
    for filename, frame, file_column in tables:
        skip = {file_column}
        label = _label_column(frame, skip | {c for c in frame.columns if str(c).strip().lower() in AUG_NAMES + SPLIT_NAMES},
                              len(names))
        split = _pick(frame, SPLIT_NAMES, skip)
        aug = _pick(frame, AUG_NAMES, skip)
        for _, row in frame.iterrows():
            index = _find(lookup, str(row[file_column]))
            if index is None:
                continue
            if label is not None and str(row[label]).strip():
                out["label"][index] = str(row[label]).strip()
            if split is not None:
                out["split"][index] = SPLITS.get(str(row[split]).strip().lower())
            if aug is not None:
                out["augmented"][index] = str(row[aug]).strip().lower() in TRUE
        out["used"].append(filename)
        out["columns"][filename] = {"file": file_column, "label": label, "split": split, "augmented": aug}
    return out


def extract(zip_path: Path, prefix: str, storage) -> tuple[pd.DataFrame, dict]:
    """(manifest, report). Raises BadRequest for an unsafe or unusable ZIP; nothing partial is kept by callers."""
    settings = get_settings()
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise BadRequest("The file is not a valid ZIP", code="invalid_zip")
    with archive:
        entries, csvs, junk, other = [], [], 0, Counter()
        total = 0
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            reason = _unsafe(name)
            if reason:
                raise BadRequest(f"The ZIP contains {reason} ('{info.filename[:120]}'); it was refused",
                                 code="unsafe_zip")
            if _is_symlink(info):
                raise BadRequest(f"The ZIP contains a link ('{info.filename[:120]}'); it was refused", code="unsafe_zip")
            parts = PurePosixPath(name).parts
            if _junk(parts):
                junk += 1
                continue
            suffix = PurePosixPath(name).suffix.lower()
            if suffix in CSV_EXTENSIONS and info.file_size <= CSV_MAX_BYTES and not info.flag_bits & 0x1 and \
                    not (info.file_size > MIN_RATIO_CHECK_BYTES and info.compress_size and
                         info.file_size / info.compress_size > settings.image_zip_max_ratio):
                csvs.append(info)                 # Phase 7e3: maybe a labels file
                continue
            if suffix not in images.EXTENSIONS:
                other[suffix or "(none)"] += 1
                continue
            if info.flag_bits & 0x1:
                raise BadRequest("The ZIP is password protected; upload it without a password", code="invalid_zip")
            if info.file_size > MIN_RATIO_CHECK_BYTES and info.compress_size and \
                    info.file_size / info.compress_size > settings.image_zip_max_ratio:
                raise BadRequest(f"'{name[:120]}' unpacks {info.file_size // info.compress_size}x larger than it is "
                                 "packed: that looks like a zip bomb", code="unsafe_zip")
            total += info.file_size
            entries.append((name, info))
        if not entries:
            found = ", ".join(f"{n} {ext}" for ext, n in other.most_common(5)) or "nothing"
            raise BadRequest(f"No images found in the ZIP (found {found}). Supported: "
                             + ", ".join(sorted(images.EXTENSIONS)), code="no_images")
        if len(entries) > settings.image_zip_max_images:
            raise BadRequest(f"The ZIP has {len(entries):,} images; at most {settings.image_zip_max_images:,} are "
                             "allowed", code="too_many_images")
        if total > settings.image_zip_max_unzipped_mb * 1024 * 1024:
            raise BadRequest(f"The images unpack to {total / 1024 ** 2:,.0f} MB; at most "
                             f"{settings.image_zip_max_unzipped_mb:,} MB are allowed", code="unsafe_zip")

        entries.sort(key=lambda e: e[0].lower())
        names = [n for n, _ in entries]
        labels, splits, root = _layout(names)
        table = _csv_labels(archive, sorted(csvs, key=lambda i: i.filename.lower()), names) if csvs else {}
        labels_from = "folders" if any(labels) else None
        if not labels_from and table and any(table["label"]):
            labels, labels_from = table["label"], "csv"
        if table and not any(splits) and any(table["split"]):
            splits = table["split"]
        flags = table.get("augmented") or [None] * len(names)
        augmented = [bool(f) if f is not None else bool(AUG_IN_NAME.search(PurePosixPath(n).stem))
                     for n, f in zip(names, flags)]
        rows = []
        for number, ((name, info), label) in enumerate(zip(entries, labels), start=1):
            data = _read(archive, info)
            suffix = PurePosixPath(name).suffix.lower().replace(".jpeg", ".jpg").replace(".tiff", ".tif")
            key = f"{prefix}/{IMAGES_FOLDER}/{number:06d}{suffix}"
            path = storage.path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            row = {"image": key, "label": label, "original_name": name, "bytes": len(data),
                   "sha256": hashlib.sha256(data).hexdigest(), "broken": False, "broken_reason": None,
                   "width": None, "height": None, "mode": None, "format": None, "split": splits[number - 1],
                   "augmented": augmented[number - 1]}
            try:
                info_ = images.inspect(data)
                row.update(width=info_.width, height=info_.height, mode=info_.mode, format=info_.format)
            except images.BadImage as exc:
                row.update(broken=True, broken_reason=str(exc))
            rows.append(row)

    manifest = pd.DataFrame(rows, columns=COLUMNS)
    for column in ("width", "height"):
        manifest[column] = manifest[column].astype("Int64")
    usable = manifest[~manifest["broken"]]
    if usable.empty:
        raise BadRequest("None of the images in the ZIP could be opened", code="no_images")
    classes = usable["label"].dropna().value_counts()
    duplicates = int(usable["sha256"].duplicated(keep=False).sum())
    report = {"images": int(len(manifest)), "broken": int(manifest["broken"].sum()),
              "labelled": int(usable["label"].notna().sum()), "unlabelled": int(usable["label"].isna().sum()),
              "classes": {str(k): int(v) for k, v in classes.items()}, "root_folder": root,
              "skipped_system_files": junk, "skipped_other_files": dict(other.most_common(10)),
              "duplicate_images": duplicates, "unzipped_mb": round(total / 1024 ** 2, 1),
              "layout": {"root_folder": root, "labels_from": labels_from,
                         "splits": {k: int(v) for k, v in manifest["split"].dropna().value_counts().items()},
                         "augmented": int(manifest["augmented"].sum()),
                         "csv_used": (table or {}).get("used", []), "csv_columns": (table or {}).get("columns", {}),
                         "csv_found": [i.filename for i in csvs][:CSV_MAX_FILES]}}
    return manifest, report
