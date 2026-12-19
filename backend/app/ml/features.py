"""Feature engineering execution: stateless, row-wise formulas (safe to apply before the split)."""

import numpy as np
import pandas as pd


FEATURE_OPS = ("date_parts", "ratio", "difference", "sum", "product")
DATE_PARTS = ("year", "month", "day", "dayofweek")


def output_names(action: dict) -> list[str]:
    if action["op"] == "date_parts":
        return [f"{action['columns'][0]}_{part}" for part in DATE_PARTS]
    return [action["name"]]


def apply(df: pd.DataFrame, actions: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """Adds the planned columns; returns the frame and the names of the new columns."""
    df = df.copy()
    added = []
    for action in actions:
        op, cols = action["op"], action["columns"]
        if op == "date_parts":
            moment = pd.to_datetime(df[cols[0]], errors="coerce", format="mixed")
            for part, name in zip(DATE_PARTS, output_names(action)):
                df[name] = getattr(moment.dt, part).astype("float64")
                added.append(name)
            continue
        a = pd.to_numeric(df[cols[0]], errors="coerce").astype("float64")
        b = pd.to_numeric(df[cols[1]], errors="coerce").astype("float64")
        if op == "ratio":
            value = a / b.replace(0, np.nan)
        elif op == "difference":
            value = a - b
        elif op == "sum":
            value = a + b
        else:
            value = a * b
        df[action["name"]] = value.replace([np.inf, -np.inf], np.nan)
        added.append(action["name"])
    return df, added
