"""
Training and Evaluation nodes (deterministic; run in the worker).

Training: CV + Optuna within the approved budget; every result goes to model_candidates as
it happens (the live leaderboard). If the job is retried (worker died, shutdown), models
that already finished are kept and only the rest is trained, within the remaining budget.

Evaluation: final fit of every trained model on the whole training split, holdout metrics,
the saved model file, and permutation importance for the best model.
"""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.agents.base import step_run
from app.agents.tabular import away as away_search
from app.agents.tabular import training_support as support
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.jobs import events, signals
from app.ml import evaluate as ml_eval
from app.ml import fit_check
from app.ml import hyperparams as HP
from app.ml import imbalance
from app.ml import metrics as M
from app.ml.models import ALGORITHMS
from app.ml.train import Result, Trainer, TrainingPlan
from app.models import ModelCandidate, Workflow
from app.services import tracking
from app.services.storage import get_storage


FINISHED = ("trained", "failed")


def _plan(state) -> dict:
    approved = state.approved.get("training_plan")
    if approved is None:
        raise RuntimeError("No approved training plan: training cannot run")
    return approved["actions"]


def _n_jobs() -> int:
    return int(os.environ.get("AML_WORKER_CPUS") or max(1, (os.cpu_count() or 2) - 1))


def _ids(state):
    return uuid.UUID(state.workflow_id), uuid.UUID(state.organization_id)


def _upsert(state, algorithm: str, **values) -> None:
    workflow_id, organization_id = _ids(state)
    row = {"id": uuid.uuid4(), "workflow_id": workflow_id, "organization_id": organization_id,
           "algorithm": algorithm, **values}
    stmt = insert(ModelCandidate).values(**row)
    stmt = stmt.on_conflict_do_update(constraint="uq_model_candidates_workflow_algorithm",
                                      set_={k: stmt.excluded[k] for k in values})
    with get_sessionmaker()() as db:
        db.execute(stmt)
        db.commit()


def candidates(state) -> list[ModelCandidate]:
    with get_sessionmaker()() as db:
        return db.scalars(select(ModelCandidate).where(ModelCandidate.workflow_id == _ids(state)[0])).all()


def _imbalance(plan: dict) -> dict:
    """The approved imbalance plan (older runs have none: Auto, no threshold)."""
    out = plan.get("imbalance") or {}
    return {"strategy": out.get("strategy") or "auto", "threshold": bool(out.get("threshold"))}


def _hyperparams(plan: dict, problem: str) -> dict:
    """The user's hyperparameters, plus the class-weight settings the imbalance strategy fixes
    (what the user set themselves wins)."""
    strategy = _imbalance(plan)["strategy"]
    chosen = dict(plan.get("hyperparams") or {})
    if problem != "classification" or strategy == "auto":
        return chosen
    for model in plan["models"]:
        names = {s["name"] for s in HP.specs_for("tabular", model, problem)}
        fixed = imbalance.weight_overrides(names, strategy)
        if fixed:
            chosen[model] = {**fixed, **(chosen.get(model) or {})}
    return chosen


def _data(state, plan):
    return support.prepare(state, support.features_named(state, plan["features"]), plan["exclude_columns"])


def training(state) -> dict:
    plan = _plan(state)
    metric = plan["metric"]
    with step_run("training", state) as step:
        data, pre = _data(state, plan)
        if len(data.X_train) < support.MIN_TRAIN_ROWS:
            summary = {"skipped": f"only {len(data.X_train)} training rows; at least {support.MIN_TRAIN_ROWS} "
                                  "are needed for meaningful scores", "metric": metric, "trained": []}
            events.emit_for(state, f"Training skipped: {summary['skipped']}", step="training", level="warning")
            step.output = summary
            return {"training": summary}
        earlier = {c.algorithm: c for c in candidates(state) if c.status in FINISHED}
        spent = sum(c.fit_seconds or 0 for c in earlier.values())
        todo = [m for m in plan["models"] if m not in earlier]
        for algorithm in todo:
            _upsert(state, algorithm, status="pending", metric=metric, reason=None)
        if earlier:
            events.emit_for(state, f"Continuing training: {len(earlier)} model(s) already finished are kept",
                            step="training")

        def on_result(result: Result) -> None:
            _upsert(state, result.algorithm, status="training" if result.status == "pending" else result.status,
                    reason=result.reason, metric=metric, cv_mean=M.to_display(metric, result.best),
                    cv_std=result.best_std, baseline_score=M.to_display(metric, result.baseline),
                    params=result.params, trials=result.trials, fit_seconds=round(result.seconds, 2))

        budget = max(plan["budget_minutes"] * 60 - spent, 5)
        cap = get_settings().training_budget_cap_seconds
        if cap:
            budget = min(budget, cap)
        # Phase 10: models the approver sent to their own computer or Kaggle CPU search there, at the same time
        here, local, kaggle = away_search.split(plan, todo)
        # the remote search uses the same class-weight settings and imbalance strategy as the server
        away = away_search.Away(state, data, {**plan, "hyperparams": _hyperparams(plan, data.problem_type),
                                              "imbalance": _imbalance(plan)}, metric, budget, on_result, _upsert)
        task_id = away.start_local(local) if local else None
        pool = ThreadPoolExecutor(max_workers=1) if kaggle else None
        kaggle_run = pool.submit(away.run_kaggle, kaggle) if pool else None
        try:
            trainer = Trainer(data, pre, TrainingPlan(here, metric, plan["cv_folds"], budget,
                                                      _hyperparams(plan, data.problem_type), _imbalance(plan)), _n_jobs(),
                              on_event=lambda message, level="info", data=None: events.emit_for(
                                  state, message, step="training", level=level, data=data),
                              on_result=on_result,
                              should_stop=lambda: signals.stop_reason(state.workflow_id))
            results = dict(trainer.run()) if here else {}
            if task_id:
                away.wait_local(task_id, local)
            if kaggle_run:
                kaggle_run.result()
        except BaseException:
            if task_id and signals.stop_reason(state.workflow_id) == "cancel":
                away.cancel_local(task_id)        # the user pressed Stop: tell their computer too
            raise
        finally:
            if pool:
                pool.shutdown(wait=True)
        results.update({m: None for m in local + kaggle})

        rows = candidates(state)
        summary = {
            "metric": metric, "problem_type": data.problem_type, "budget_minutes": plan["budget_minutes"],
            "trained": sorted(c.algorithm for c in rows if c.status == "trained"),
            "failed": sorted(c.algorithm for c in rows if c.status == "failed"),
            "stopped": sorted(c.algorithm for c in rows if c.status == "stopped"),
            "trials": sum(c.trials or 0 for c in rows), "rows_train": len(data.X_train),
            "rows_test": len(data.X_test) if data.X_test is not None else 0,
            "kept_from_earlier_attempt": sorted(earlier), "ran_now": sorted(results),
        }
        if not summary["trained"]:
            raise RuntimeError("No model could be trained: " + "; ".join(
                f"{c.algorithm}: {c.reason}" for c in rows if c.reason) )
        step.output = summary
    return {"training": summary}


def _sort_key(metric: str):
    lower = metric in M.LOWER_IS_BETTER
    return lambda c: (c.cv_mean if lower else -c.cv_mean)


def evaluation(state) -> dict:
    plan = _plan(state)
    metric = plan["metric"]
    with step_run("evaluation", state) as step:
        if (state.training or {}).get("skipped"):
            step.output = {"skipped": state.training["skipped"]}
            return {"evaluation": {"skipped": state.training["skipped"], "metric": metric, "leaderboard": []}}
        data, pre = _data(state, plan)
        trainer = Trainer(data, pre, TrainingPlan([], metric, plan["cv_folds"], 0, imbalance=_imbalance(plan)), _n_jobs(),
                          on_event=lambda *a, **k: None, on_result=lambda r: None, should_stop=lambda: None)
        trained = sorted((c for c in candidates(state) if c.status == "trained" and c.cv_mean is not None),
                         key=_sort_key(metric))
        model_dir = Path(state.output_dir) / "models"
        root = get_storage().path("")
        leaderboard, best_pipe, tracked, fits = [], None, [], {}
        guess = fit_check.dummy_score(trainer)
        for rank, candidate in enumerate(trained, start=1):
            signals.check(state.workflow_id)
            pipe, report = ml_eval.final_fit(trainer, candidate.algorithm, candidate.params or {})
            path = ml_eval.save(pipe, data, candidate.algorithm, metric, model_dir)
            if rank == 1:
                best_pipe = pipe
            # Fit check: train vs cv vs a guess; the best model also gets a learning curve
            fits[candidate.algorithm] = fit_check.check(trainer, pipe, candidate, guess, report, curve=rank == 1,
                                                        imbalance_fix=True)
            _upsert(state, candidate.algorithm, details={**(candidate.details or {}), "fit": fits[candidate.algorithm]})
            tracked.append({"algorithm": candidate.algorithm, "label": ALGORITHMS[candidate.algorithm].label,
                            "params": candidate.params, "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std,
                            "test_metrics": report, "path": path})
            _upsert(state, candidate.algorithm, rank=rank, test_metrics=report,
                    artifact_key=Path(path).resolve().relative_to(Path(root).resolve()).as_posix(),
                    finished_at=datetime.now(timezone.utc))
            events.emit_for(state, f"{ALGORITHMS[candidate.algorithm].label}: holdout {metric} "
                                   f"{report.get(metric)}", step="evaluation")
            leaderboard.append({"rank": rank, "algorithm": candidate.algorithm,
                                "label": ALGORITHMS[candidate.algorithm].label,
                                "family": ALGORITHMS[candidate.algorithm].family,
                                "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std,
                                "trials": candidate.trials, "fit_seconds": candidate.fit_seconds,
                                "holdout": {k: v for k, v in report.items() if not isinstance(v, (dict, list))},
                                "fit": {k: fits[candidate.algorithm].get(k) for k in ("verdict", "severity")}})
        _track(state, data, metric, tracked)
        importance = ml_eval.importance(best_pipe, data, metric) if best_pipe is not None else []
        if importance:  # merged: the details may also say where the search ran (Phase 10)
            _upsert(state, trained[0].algorithm, details={**(trained[0].details or {}), "fit": fits[trained[0].algorithm],
                                                          "importance": importance})
        summary = {"metric": metric, "lower_is_better": metric in M.LOWER_IS_BETTER,
                   "problem_type": data.problem_type, "leaderboard": leaderboard,
                   "best": leaderboard[0]["algorithm"] if leaderboard else None, "importance": importance,
                   "notes": data.notes, "excluded_columns": data.excluded, "new_features": data.new_features,
                   "classes": [str(c) for c in data.classes] if data.classes else None}
        step.output = summary
    return {"evaluation": summary}


def _track(state, data, metric: str, models: list[dict]) -> None:
    """MLflow is best effort: a failure becomes a warning in the live log, never a failed run."""
    if not models or not tracking.enabled():
        return
    signals.check(state.workflow_id)
    workflow_id, organization_id = _ids(state)
    try:
        with get_sessionmaker()() as db:
            workspace_id = db.get(Workflow, workflow_id).workspace_id
        run_ids = tracking.log_workflow(
            organization_id=organization_id, workspace_id=workspace_id, workflow_id=workflow_id,
            dataset_id=state.dataset_id, problem_type=data.problem_type, target=data.target, metric=metric,
            rows_train=len(data.X_train), rows_test=len(data.X_test) if data.X_test is not None else 0,
            models=models)
    except Exception as exc:  # noqa: BLE001 - tracking must not break training
        events.emit_for(state, f"MLflow tracking failed, training results are safe: {type(exc).__name__}: "
                               f"{str(exc)[:200]}", step="evaluation", level="warning")
        return
    for algorithm, run_id in run_ids.items():
        _upsert(state, algorithm, mlflow_run_id=run_id)
    events.emit_for(state, f"Logged {len(run_ids)} model(s) to MLflow", step="evaluation")
