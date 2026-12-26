from pathlib import Path

import pandas as pd
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    MinMaxScaler,
    MaxAbsScaler
)

from app.services.tabular_io import read_table, write_table
from app.workflows.state import MLState


SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
    "maxabs": MaxAbsScaler,
}


def scaling_executor_node(state: MLState) -> dict:

    file_path = Path(state["encoded_file_path"])
    scaling_plan = state.get("scaling_plan", {}) or {}

    if not file_path.exists():
        raise FileNotFoundError(
            f"Encoded dataset not found: {file_path}"
        )

    df = read_table(file_path)
    original_columns = len(df.columns)

    changes = []
    warnings = []

    for action in scaling_plan.get("actions", []):

        column = action.get("column")
        method = action.get("method")

        if column not in df.columns:
            warnings.append(
                f"Skipped '{column}' because the column does not exist."
            )
            continue

        if method == "keep":
            continue

        if method == "drop":            # removed by the user at the scaling approval
            df = df.drop(columns=[column])
            changes.append({"column": column, "method": "drop"})
            continue

        scaler_class = SCALERS.get(method)

        if scaler_class is None:
            warnings.append(
                f"Skipped '{column}' because scaling method "
                f"'{method}' is not supported."
            )
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            warnings.append(
                f"Skipped '{column}' because it is not numeric."
            )
            continue

        df[[column]] = scaler_class().fit_transform(df[[column]])

        changes.append({
            "column": column,
            "method": method
        })

    scaled_path = write_table(df, state["output_dir"], "scaled")

    result = {
        "scaled_file_path": str(scaled_path),
        "changes": changes,
        "warnings": warnings,
        "original_columns": original_columns,
        "scaled_columns": len(df.columns)
    }

    return {
        "scaled_file_path": str(scaled_path),
        "scaling_state": result
    }
