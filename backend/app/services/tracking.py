"""
MLflow experiment tracking (optional, best effort).

One MLflow experiment per workspace, one parent run per workflow and one child run per trained
model (params, CV score, holdout metrics, the model file). The registry and every number shown
in the app live in Postgres; MLflow is a side system, so a tracking failure never fails training.
MlflowClient with an explicit URI is used instead of the global fluent API (thread safety).
"""

import logging
import time
from pathlib import Path

from app.core.config import get_settings


logger = logging.getLogger(__name__)
PARAM_MAX = 500


def enabled() -> bool:
    return bool(get_settings().mlflow_tracking_uri)


def status() -> dict:
    settings = get_settings()
    return {"enabled": enabled(), "ui_url": settings.mlflow_ui_url if enabled() else None}


def _client():
    from mlflow.tracking import MlflowClient  # imported only when tracking is on (slow import)

    return MlflowClient(tracking_uri=get_settings().mlflow_tracking_uri)


def _artifact_location(organization_id, workspace_id) -> str | None:
    settings = get_settings()
    if settings.mlflow_artifact_root:
        return f"{settings.mlflow_artifact_root.rstrip('/')}/{organization_id}/{workspace_id}"
    if settings.mlflow_tracking_uri.startswith("sqlite"):  # local dev: keep artifacts inside storage
        return (Path(settings.storage_root).resolve() / "mlflow" / str(workspace_id)).as_uri()
    return None  # an MLflow server decides (its --artifacts-destination)


def _experiment(client, organization_id, workspace_id) -> str:
    name = f"{get_settings().mlflow_experiment_prefix}/{organization_id}/{workspace_id}"
    found = client.get_experiment_by_name(name)
    if found:
        return found.experiment_id
    try:
        return client.create_experiment(name, artifact_location=_artifact_location(organization_id, workspace_id))
    except Exception:  # another worker created it first
        found = client.get_experiment_by_name(name)
        if found:
            return found.experiment_id
        raise


def _scalars(values: dict | None) -> dict[str, float]:
    out = {}
    for key, value in (values or {}).items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            continue
        out[key] = float(value)
    return out


def log_workflow(*, organization_id, workspace_id, workflow_id, dataset_id, problem_type: str, target,
                 metric: str, rows_train: int, rows_test: int, models: list[dict]) -> dict[str, str]:
    """models: [{algorithm, label, params, cv_mean, cv_std, test_metrics, path}] -> {algorithm: run_id}."""
    from mlflow.entities import Metric, Param, RunTag

    client = _client()
    experiment_id = _experiment(client, organization_id, workspace_id)
    tags = {"aml.workflow_id": str(workflow_id), "aml.dataset_id": str(dataset_id),
            "aml.organization_id": str(organization_id)}
    parent = client.create_run(experiment_id, run_name=f"workflow {str(workflow_id)[:8]}", tags=tags)
    parent_id = parent.info.run_id
    client.log_batch(parent_id, params=[Param(k, str(v)) for k, v in {
        "problem_type": problem_type, "target": target, "metric": metric,
        "rows_train": rows_train, "rows_test": rows_test}.items()])
    now = int(time.time() * 1000)
    out = {}
    try:
        for model in models:
            run = client.create_run(experiment_id, run_name=model["label"], tags={
                **tags, "mlflow.parentRunId": parent_id, "aml.algorithm": model["algorithm"]})
            run_id = run.info.run_id
            metrics = {f"cv_{metric}": model.get("cv_mean"), "cv_std": model.get("cv_std")}
            metrics.update({f"test_{k}": v for k, v in _scalars(model.get("test_metrics")).items()})
            client.log_batch(
                run_id,
                metrics=[Metric(k, float(v), now, 0) for k, v in metrics.items() if v is not None],
                params=[Param(str(k)[:250], str(v)[:PARAM_MAX]) for k, v in (model.get("params") or {}).items()],
                tags=[RunTag("aml.label", model["label"])],
            )
            if model.get("path"):
                client.log_artifact(run_id, str(model["path"]), artifact_path="model")
            client.set_terminated(run_id)
            out[model["algorithm"]] = run_id
    finally:
        client.set_terminated(parent_id)
    return out
