"""
Deterministic safety rules that no LLM answer can override.

Master spec: "Never allow an agent to silently remove a target variable or introduce
data leakage." The target column may only lose rows where it is missing (unlabelled
rows cannot be used for supervised learning); it is never dropped, filled, clipped,
transformed, encoded or scaled.
"""

TARGET_ALLOWED_ACTIONS = {"drop_missing_rows", "drop_rows", "keep"}


def split_target_actions(actions: list[dict], target: str | None, action_key: str) -> tuple[list[dict], list[dict]]:
    """Return (allowed, rejected). action_key is the field holding the operation name."""

    if not target:
        return actions, []

    allowed, rejected = [], []
    for action in actions:
        if action.get("column") == target and action.get(action_key) not in TARGET_ALLOWED_ACTIONS:
            rejected.append({"item": action, "reason": f"'{target}' is the target column and cannot be changed"})
        else:
            allowed.append(action)
    return allowed, rejected


def check_target_preserved(before_columns: list[str], after_columns: list[str], target: str | None) -> None:
    """Last line of defence after an executor ran: the target must still be there."""

    if target and target in before_columns and target not in after_columns:
        raise RuntimeError(f"Safety check failed: target column '{target}' was removed")
