"""Stand-in for the server file helpers in a downloaded model."""

import os
from pathlib import Path

import pandas as pd


def replace_with_retry(src: Path, dst: Path, attempts: int = 5) -> None:
    os.replace(src, dst)


def read_table(path, *, encoding: str | None = None, nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
        return frame.head(nrows) if nrows else frame
    return pd.read_csv(path, encoding=encoding or "utf-8", nrows=nrows)
