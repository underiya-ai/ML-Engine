"""
The ONE place that reads and writes tables.

- Original upload: CSV, exactly as received (never rewritten).
- Derived versions (pipeline output): Parquet. Column types are preserved and files are
  smaller and faster. If Parquet cannot be written (e.g. a column mixing ints and text),
  it falls back to CSV; the format is stored on the version row, so readers always know.

The rest of the code never worries about format or encoding: it just calls read_table().
"""

import codecs
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)

PARQUET_SUFFIXES = {".parquet"}
ENCODING_SAMPLE_BYTES = 1024 * 1024
LATIN_SINGLE_BYTE = {"cp1250", "cp1252", "cp1254", "cp1257", "latin-1", "iso8859-1", "iso8859-2", "iso8859-9",
                     "iso8859-13", "iso8859-15", "mac-roman", "mac-latin2", "cp850", "cp437"}


# ---------------------------------------------------------------------------
# Streaming stats: size, SHA-256 and UTF-8 validity in ONE pass during upload
# ---------------------------------------------------------------------------

@dataclass
class StreamStats:
    size: int = 0
    sha256: str = ""
    utf8_valid: bool = True
    has_bom: bool = False
    _hash: "hashlib._Hash" = field(default_factory=hashlib.sha256, repr=False)
    _decoder: codecs.IncrementalDecoder = field(
        default_factory=lambda: codecs.getincrementaldecoder("utf-8")(), repr=False
    )

    def update(self, chunk: bytes) -> None:
        if self.size == 0 and chunk.startswith(codecs.BOM_UTF8):
            self.has_bom = True
        self.size += len(chunk)
        self._hash.update(chunk)
        if self.utf8_valid:
            try:
                self._decoder.decode(chunk)  # incremental: handles a character split across chunks
            except UnicodeDecodeError:
                self.utf8_valid = False

    def finish(self) -> "StreamStats":
        if self.utf8_valid:
            try:
                self._decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                self.utf8_valid = False
        self.sha256 = self._hash.hexdigest()
        return self


def file_stats(path: Path) -> StreamStats:
    stats = StreamStats()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            stats.update(chunk)
    return stats.finish()


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def _decodes(sample: bytes, encoding: str) -> bool:
    try:
        sample.decode(encoding)
        return True
    except (UnicodeDecodeError, LookupError):
        return False


def choose_encoding(path: Path, stats: StreamStats) -> str:
    """
    Whole file is valid UTF-8 -> utf-8 (utf-8-sig with a BOM).
    Otherwise (e.g. an Excel cp1252 CSV) -> charset-normalizer's guess -> cp1252 -> latin-1.
    latin-1 decodes every byte, so the last fallback always works.
    """
    if stats.utf8_valid:
        return "utf-8-sig" if stats.has_bom else "utf-8"

    with open(path, "rb") as f:
        sample = f.read(ENCODING_SAMPLE_BYTES)

    try:
        from charset_normalizer import from_bytes

        best = from_bytes(sample).best()
        if best is not None:
            guess = codecs.lookup(best.encoding).name
            # Single-byte Latin guesses (cp1250, latin-1, mac-roman, ...) are unreliable on small
            # files and differ only in a few letters; Excel on Western Windows writes cp1252.
            if guess in LATIN_SINGLE_BYTE and _decodes(sample, "cp1252"):
                return "cp1252"
            if not guess.startswith("utf") and _decodes(sample, guess):
                return guess
    except Exception:  # detection is only a hint; fall back if it fails
        logger.warning("Encoding detection failed for %s", path.name, exc_info=True)

    return "cp1252" if _decodes(sample, "cp1252") else "latin-1"


# ---------------------------------------------------------------------------
# Read / write
# ---------------------------------------------------------------------------

def is_parquet(path: Path | str) -> bool:
    return Path(path).suffix.lower() in PARQUET_SUFFIXES


def read_table(path: Path | str, *, encoding: str | None = None, nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.name}")

    if is_parquet(path):
        if nrows is None:
            return pd.read_parquet(path, engine="pyarrow")
        import pyarrow.parquet as pq

        batch = next(pq.ParquetFile(path).iter_batches(batch_size=nrows), None)
        if batch is None:
            return pd.read_parquet(path, engine="pyarrow").head(0)
        return batch.to_pandas()

    if encoding is None:
        encoding = choose_encoding(path, file_stats(path))
    return pd.read_csv(path, encoding=encoding, nrows=nrows)


def table_columns(path: Path | str, *, encoding: str | None = None) -> list[str]:
    """Column names only, without loading the data."""
    path = Path(path)
    if is_parquet(path):
        import pyarrow.parquet as pq

        return list(pq.ParquetFile(path).schema_arrow.names)
    return list(read_table(path, encoding=encoding, nrows=0).columns)


def replace_with_retry(src: Path, dst: Path, attempts: int = 5) -> None:
    """
    Atomic rename. Windows Defender locks a new file for a few ms while scanning it,
    and os.replace then raises PermissionError: wait briefly and retry.
    """
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1 * (2 ** attempt))


def write_table(df: pd.DataFrame, output_dir: Path | str, stem: str) -> Path:
    """Write Parquet (CSV as fallback). Writes a .part file first, then renames atomically."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target = output_dir / f"{stem}.parquet"
    tmp = output_dir / f"{stem}.parquet.part"
    try:
        df.to_parquet(tmp, index=False, engine="pyarrow")
        replace_with_retry(tmp, target)
        return target
    except Exception as e:
        import pyarrow as pa

        if not isinstance(e, (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError)):
            raise
        logger.warning("Parquet write failed for %s (%s); falling back to CSV", stem, e)
    finally:
        if tmp.exists():
            tmp.unlink()

    target = output_dir / f"{stem}.csv"
    tmp = output_dir / f"{stem}.csv.part"
    try:
        df.to_csv(tmp, index=False, encoding="utf-8")
        replace_with_retry(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def schema_of(df: pd.DataFrame) -> list[dict]:
    return [{"name": str(name), "dtype": str(dtype)} for name, dtype in df.dtypes.items()]


def parquet_shape_and_schema(path: Path) -> tuple[int, int, list[dict]]:
    """Rows/columns/schema from Parquet metadata, without reading the whole file."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    empty = pf.schema_arrow.empty_table().to_pandas()
    return pf.metadata.num_rows, len(empty.columns), schema_of(empty)
