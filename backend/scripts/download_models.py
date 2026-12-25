"""
Download the pretrained NLP models once, so the API and workers can run offline.

Each model goes into its own plain folder under NLP_MODEL_DIR (default storage/model_cache):
Hugging Face models at a pinned commit (real files, no symlinks), spaCy models from a pinned
wheel whose sha256 is checked. A manifest.json records repo, version, license and file hashes.

    python -m scripts.download_models                 # English text + image models (~240 MB)
    python -m scripts.download_models --multilingual  # also the multilingual ones (~480 MB more)
    python -m scripts.download_models --verify        # check the files on disk, download nothing
    python -m scripts.download_models --wheels D:\\pkgs  # spaCy wheels from a folder (offline servers)
"""

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from app.ml.nlp import pretrained as P
from app.ml.vision import pretrained as V


MAX_PATH = 240  # stay under the classic Windows 260-character limit


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)).replace("\\", "/"): _sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file() and ".cache" not in p.parts}


def _check_paths(root: Path) -> None:
    longest = max((len(str(p)) for p in root.rglob("*")), default=0)
    if longest > MAX_PATH:
        raise SystemExit(f"Model paths under {root} reach {longest} characters; choose a shorter NLP_MODEL_DIR")


def _embedder(model, target: Path) -> dict:
    """A Hugging Face model (text embedder or image backbone) at its pinned commit."""
    from huggingface_hub import snapshot_download

    snapshot_download(model.repo, revision=model.revision, local_dir=target, allow_patterns=list(model.files))
    shutil.rmtree(target / ".cache", ignore_errors=True)  # download bookkeeping, not part of the model
    return {"repo": model.repo, "version": model.revision}


def _fetch(url: str, attempts: int = 4) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (fixed https URL)
                return response.read()
        except OSError as e:
            if attempt == attempts:
                raise SystemExit(f"Download failed after {attempts} attempts: {url} ({e})")
            print(f"    attempt {attempt} failed ({type(e).__name__}), retrying")
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def _spacy(model: P.SpacyModel, target: Path, wheels: Path | None) -> dict:
    local = wheels / model.url.rsplit("/", 1)[1] if wheels else None
    data = local.read_bytes() if local and local.exists() else _fetch(model.url)
    digest = hashlib.sha256(data).hexdigest()
    if digest != model.sha256:
        raise SystemExit(f"{model.name}: sha256 mismatch ({digest}), refusing to install")
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        members = [m for m in wheel.namelist() if m.startswith(f"{model.name}/")]
        wheel.extractall(target, members=members)
    return {"repo": model.url, "version": model.version}


def _install(key: str, root: Path, manifest: dict, wheels: Path | None) -> None:
    target = root / key
    installed = V.available(key) if key in V.BACKBONES else P.available(key)
    if installed and target.is_dir():
        print(f"  {key}: already installed")
        return
    staging = Path(tempfile.mkdtemp(prefix=f"{key}-", dir=root))
    try:
        if key in P.EMBEDDERS or key in V.BACKBONES:
            model = P.EMBEDDERS.get(key) or V.BACKBONES[key]
            entry = _embedder(model, staging)
        else:
            model = P.SPACY_MODELS[key]
            entry = _spacy(model, staging, wheels)
        shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _check_paths(target)
    manifest[key] = {**entry, "license": model.license, "languages": model.languages,
                     "downloaded_at": datetime.now(timezone.utc).isoformat(), "files": _hashes(target)}
    print(f"  {key}: installed ({sum(p.stat().st_size for p in target.rglob('*') if p.is_file()) / 1e6:.0f} MB)")


def _verify(root: Path, manifest: dict) -> int:
    bad = 0
    for key, entry in manifest.items():
        found = _hashes(root / key) if (root / key).is_dir() else {}
        if found != entry.get("files"):
            bad += 1
            print(f"  {key}: files differ from the manifest")
        else:
            print(f"  {key}: ok ({len(found)} files)")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--multilingual", action="store_true", help="Also install the multilingual models")
    parser.add_argument("--verify", action="store_true", help="Check installed files against the manifest")
    parser.add_argument("--wheels", type=Path, help="Folder with spaCy model wheels (used instead of downloading)")
    args = parser.parse_args()

    root = P.model_dir()
    root.mkdir(parents=True, exist_ok=True)
    manifest = P.manifest()
    print(f"Model folder: {root}")
    if args.verify:
        return _verify(root, manifest)

    keys = ["minilm_en", "spacy_en", *V.BACKBONES] + (["minilm_multi", "spacy_multi"] if args.multilingual else [])
    for key in keys:
        _install(key, root, manifest, args.wheels)
        (root / P.MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done. The app loads these folders offline; nothing is downloaded at runtime.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
