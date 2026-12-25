"""
An image dataset upload: a ZIP with one folder per class (cats/1.jpg, dogs/2.jpg), or images
without folders (no labels).

The ZIP is never extracted as is. Every entry is checked (no path tricks, no symlinks, no
encrypted entries, size and compression-ratio limits against zip bombs), every image is
decoded behind a pixel limit, and each one is written under a new short name
(images/000123.jpg). That avoids Windows reserved names (CON, PRN), the 260-character path
limit and case clashes (Cat.jpg vs cat.jpg). The original name stays in the manifest.

The result is a manifest table (one row per image) that becomes dataset version 1, so EDA,
profiles, versions and deletion work on image datasets unchanged.
"""

import hashlib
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
           "broken_reason"]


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


def _labels(names: list[str]) -> tuple[list[str | None], str | None]:
    """Class = the folder an image sits in, after one shared top folder (dataset/cats/1.jpg) is dropped."""
    parts = [PurePosixPath(n).parts for n in names]
    root = None
    if parts and all(len(p) >= 2 for p in parts) and len({p[0] for p in parts}) == 1 and \
            any(len(p) >= 3 for p in parts):
        root = parts[0][0]
        parts = [p[1:] for p in parts]
    labels = [p[0] if len(p) >= 2 else None for p in parts]
    if len(set(labels)) == 1 and labels[0] is not None:   # every image in one folder: that is no label
        return [None] * len(labels), labels[0] if root is None else f"{root}/{labels[0]}"
    return labels, root


def extract(zip_path: Path, prefix: str, storage) -> tuple[pd.DataFrame, dict]:
    """(manifest, report). Raises BadRequest for an unsafe or unusable ZIP; nothing partial is kept by callers."""
    settings = get_settings()
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise BadRequest("The file is not a valid ZIP", code="invalid_zip")
    with archive:
        entries, junk, other = [], 0, Counter()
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
            if PurePosixPath(name).suffix.lower() not in images.EXTENSIONS:
                other[PurePosixPath(name).suffix.lower() or "(none)"] += 1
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
        labels, root = _labels([n for n, _ in entries])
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
                   "width": None, "height": None, "mode": None, "format": None}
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
              "duplicate_images": duplicates, "unzipped_mb": round(total / 1024 ** 2, 1)}
    return manifest, report
