from pathlib import Path

import pandas as pd

from app.services.tabular_io import read_table, write_table

from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    LabelEncoder
)


def categorical_handling_node(state):

    file_path = Path(state["cleaned_file_path"])
    encoding_plan = state["categorical_encoding_plan"]

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {file_path}"
        )

    df = read_table(file_path)

    original_columns = len(df.columns)

    changes = []
    warnings = []

    actions = encoding_plan.get("actions", [])

    for action in actions:

        column = action.get("column")
        method = action.get("method")

        if column not in df.columns:

            warnings.append(
                f"Skipped '{column}' because "
                f"the column does not exist."
            )

            continue

        if method == "keep":
            continue

        if method == "drop":            # removed by the user at the encoding approval
            df = df.drop(columns=[column])
            changes.append({"column": column, "method": "drop"})
            continue

        # One-hot encoding
        if method == "one_hot":

            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

            encoded = encoder.fit_transform(
                df[[column]]
            )

            encoded_columns = encoder.get_feature_names_out(
                [column]
            )

            encoded_df = pd.DataFrame(
                encoded,
                columns=encoded_columns,
                index=df.index
            )

            df = pd.concat(
                [
                    df.drop(columns=[column]),
                    encoded_df
                ],
                axis=1
            )

            changes.append({
                "column": column,
                "method": "one_hot",
                "new_columns": encoded_columns.tolist()
            })

        # Ordinal encoding
        elif method == "ordinal":

            encoder = OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)

            df[column] = encoder.fit_transform(df[[column]])

            changes.append({
                "column": column,
                "method": "ordinal"
            })

        # Label encoding
        elif method == "label":

            encoder = LabelEncoder()

            values = df[column].astype(str)

            df[column] = encoder.fit_transform(values)

            changes.append({
                "column": column,
                "method": "label"
            })

        # Frequency encoding
        elif method == "frequency":

            frequencies = (
                df[column]
                .value_counts(normalize=True)
            )

            df[column] = (df[column].map(frequencies).fillna(0))

            changes.append({
                "column": column,
                "method": "frequency"
            })

        # Binary encoding
        elif method == "binary":

            values = df[column].astype(str)

            categories = {
                value: index
                for index, value
                in enumerate(values.unique())
            }

            encoded_values = (
                values.map(categories)
                .astype(int)
            )

            binary_values = encoded_values.apply(
                lambda x: format(
                    x,
                    "b"
                )
            )

            max_length = binary_values.str.len().max()

            binary_columns = {}

            for i in range(max_length):

                binary_columns[
                    f"{column}_binary_{i}"
                ] = binary_values.apply(
                    lambda x: int(
                        x.zfill(max_length)[i]
                    )
                )

            binary_df = pd.DataFrame(
                binary_columns,
                index=df.index
            )

            df = pd.concat(
                [
                    df.drop(columns=[column]),
                    binary_df
                ],
                axis=1
            )

            changes.append({
                "column": column,
                "method": "binary",
                "new_columns": list(
                    binary_df.columns
                )
            })

        else:

            warnings.append(
                f"Skipped '{column}' because "
                f"encoding method '{method}' "
                f"is not supported."
            )

    encoded_path = write_table(df, state["output_dir"], "encoded")

    result = {
        "encoded_file_path": str(encoded_path),
        "changes": changes,
        "warnings": warnings,
        "original_columns": original_columns,
        "encoded_columns": len(df.columns)
    }

    # Return only MLState keys: LangGraph silently drops keys that are not in the state schema
    return {
        "encoded_file_path": str(encoded_path),
        "categorical_handling_state": result
    }