"""
Remote GPU choices on a training approval, shared by every agent that can train on Kaggle
(Phase 7R graph neural networks, Phase 7R2 fine-tuned MiniLM, Phase 7e2 fine-tuned image backbones).

    plan["where"]           model -> "cpu" | "kaggle" | "local" (missing = cpu; local = the approver's
                            own computer running the ML Engine runner, Phase 10)
    plan["remote_consent"]  the approver allows uploading the training data to their own account

The remote job's bookkeeping lives in model_candidates.details.remote (see Details), so a retry
after a worker crash picks up the same run.
"""

from pathlib import Path

from app.agents.tabular import training as shared
from app.core.json_utils import to_jsonable
from app.services.remote_gpu import access as remote_access

WHERE = ("cpu", "kaggle", "local")
AWAY = ("kaggle", "local")       # the model trains away from this server
REMOTE_GATES = ("graph_training_plan", "nlp_training_plan", "vision_training_plan", "training_plan",
                "ts_training_plan")
KAGGLE_GPU = {"value": "kaggle", "label": "Kaggle GPU"}


def uses_remote(plan: dict) -> bool:
    return isinstance(plan, dict) and any(v in AWAY for v in (plan.get("where") or {}).values())


def uses(plan: dict, target: str) -> bool:
    return isinstance(plan, dict) and any(v == target for v in (plan.get("where") or {}).values())


def remote_keys(plan: dict, models: list[str], capable) -> list[str]:
    where = plan.get("where") or {}
    return [m for m in models if where.get(m) == "kaggle" and capable(m)]


def validate_where(state, plan: dict, capable, what: str, errors: list, allowed=("cpu", "kaggle")) -> None:
    """capable(model) -> True when the model may run away from this server; what = its name for errors."""
    where = plan.get("where") or {}
    names = " or ".join(f"'{a}'" for a in allowed)
    if not isinstance(where, dict):
        errors.append({"column": "where", "reason": f"where must map a model to {names}"})
        plan["where"] = {}
        return
    clean = {}
    for key, value in where.items():
        if value not in allowed:
            errors.append({"column": f"where.{key}", "reason": f"must be {names}"})
        elif key not in plan["models"]:
            continue                                   # a model that was unticked: ignore its choice
        elif value in AWAY and not capable(key):
            errors.append({"column": f"where.{key}", "reason": f"only {what} can run away from this server"})
        elif value in AWAY:
            clean[key] = value
    plan["where"] = clean
    kaggle = any(v == "kaggle" for v in clean.values())
    consent = plan.get("remote_consent") is True
    plan["remote_consent"] = consent and kaggle
    if kaggle and not consent:
        errors.append({"column": "remote_consent",
                       "reason": "tick the box that allows uploading the training data to your Kaggle account"})
    if clean and not remote_access.workspace_allows(state):
        errors.append({"column": "where", "reason": remote_access.REMOTE_OFF})


def payload(capable: list[str], suggested: list[str], note: str, enabled: bool, options: list[dict] | None = None) -> dict:
    """options: the places a capable model can go besides this server's CPU (default: Kaggle GPU)."""
    return {"provider": "kaggle", "label": "Kaggle GPU", "workspace_enabled": enabled, "capable": capable,
            "suggested": suggested, "note": note, "off_reason": None if enabled else remote_access.REMOTE_OFF,
            "options": options or [KAGGLE_GPU]}


class Details:
    """model_candidates.details per model, merged on write (the remote state lives in details.remote)."""

    def __init__(self, state):
        self.state = state
        self.values = {c.algorithm: dict(c.details or {}) for c in shared.candidates(state)}

    def remote(self, key: str) -> dict:
        return dict(self.values.get(key, {}).get("remote") or {})

    def save_remote(self, key: str, value: dict) -> None:
        merged = {**self.values.get(key, {}), "remote": to_jsonable(value)}
        self.values[key] = merged
        live = (value.get("job") or {}).get("phase") and not value.get("result")
        shared._upsert(self.state, key, details=merged, **({"status": "training"} if live else {}))


def remote_root(output_dir: Path) -> Path:
    return Path(output_dir) / "gpu"
