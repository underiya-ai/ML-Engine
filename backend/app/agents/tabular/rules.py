"""Small deterministic rules shared by several tabular agents."""

import re

TARGET_NAME_PATTERN = re.compile(
    r"^(target|label|labels|class|y|outcome|result|churn|churned|survived|default|fraud|is_fraud"
    r"|price|saleprice|sales|revenue)$",
    re.IGNORECASE,
)

CLASSIFICATION_MAX_UNIQUE = 15   # same threshold as the EDA target analysis
HIGH_MISSING_PCT = 60.0


def problem_type_for(column: dict | None) -> str:
    """Classification or regression from the column's EDA profile."""

    if not column:
        return "unknown"
    if column.get("kind") in ("categorical", "boolean"):
        return "classification"
    if column.get("kind") == "numeric":
        return "classification" if (column.get("unique") or 0) <= CLASSIFICATION_MAX_UNIQUE else "regression"
    return "unknown"


def kind_to_role(kind: str | None) -> str:
    return {
        "numeric": "numerical_feature",
        "categorical": "categorical_feature",
        "boolean": "boolean",
        "datetime": "datetime",
        "text": "text",
        "identifier": "identifier",
        "constant": "constant",
    }.get(kind or "", "categorical_feature")


def can_be_target(column: dict | None) -> bool:
    return bool(column) and column.get("kind") not in ("identifier", "constant", "text", "datetime")
