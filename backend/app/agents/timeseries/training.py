"""
Time-series training and evaluation nodes (deterministic; run in the worker).

Training: rolling-origin backtest of every chosen forecaster on the series WITHOUT its last
`horizon` points (the holdout), Optuna for the best tunable ones, live leaderboard rows.

Evaluation: per trained model, (1) backtest errors with the best parameters -> interval widths,
(2) fit on everything before the holdout -> holdout metrics, (3) refit on the whole series ->
the saved model, whose forecast starts right after the latest data point.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.agents.base import step_run
from app.agents.tabular import away as away_search
from app.agents.tabular import training as shared
from app.agents.timeseries import context
from app.core.config import get_settings
from app.jobs import events, signals
from app.ml import fit_check, metrics as M
from app.ml import search
from app.ml.timeseries import backtest, bundle as ts_bundle, models as ts_models
from app.ml.train import Result
from app.services import tracking
from app.services.storage import get_storage


FORECAST_TAIL = 200
TASK_TARGET = "timeseries_search"


def _plan(state) -> dict:
    approved = state.approved.get("ts_training_plan")
    if approved is None:
        raise RuntimeError("No approved training plan: training cannot run")
    return approved["actions"]


def _split(state):
    series, note = context.trimmed(context.cleaned(state))
    horizon = int(context.choice(state)["horizon"])
    return series, series.iloc[:-horizon], horizon, note


def ts_training(state) -> dict:
    plan = _plan(state)
    metric = plan["metric"]
    with step_run("ts_training", state) as step:
        series, train, horizon, note = _split(state)
        if note:
            events.emit_for(state, note, step="ts_training")
        ctx = context.model_context(state, train, horizon)
        earlier = {c.algorithm: c for c in shared.candidates(state) if c.status in shared.FINISHED}
        spent = sum(c.fit_seconds or 0 for c in earlier.values())
        todo = [m for m in plan["models"] if m not in earlier]
        for algorithm in todo:
            shared._upsert(state, algorithm, status="pending", metric=metric, reason=None)
        if earlier:
            events.emit_for(state, f"Continuing training: {len(earlier)} model(s) already finished are kept",
                            step="ts_training")

        def on_result(result: Result) -> None:
            shared._upsert(state, result.algorithm,
                           status="training" if result.status == "pending" else result.status,
                           reason=result.reason, metric=metric, cv_mean=M.to_display(metric, result.best),
                           cv_std=result.best_std, baseline_score=M.to_display(metric, result.baseline),
                           params=result.params, trials=result.trials, fit_seconds=round(result.seconds, 2))

        budget = max(plan["budget_minutes"] * 60 - spent, 5)
        cap = get_settings().training_budget_cap_seconds
        if cap:
            budget = min(budget, cap)
        # Phase 10: models the approver sent to their own computer or Kaggle CPU search there, at the same time
        here, local, kaggle = away_search.split(plan, todo)
        hyperparams = plan.get("hyperparams") or {}
        trainer = backtest.TsTrainer(
            train, ctx, backtest.TsPlan(here, metric, plan["backtest_windows"], budget, hyperparams),
            on_event=lambda message, level="info", data=None: events.emit_for(
                state, message, step="ts_training", level=level, data=data),
            on_result=on_result, should_stop=lambda: signals.stop_reason(state.workflow_id))
        away = away_search.Away(
            state, None, plan, metric, budget, on_result, shared._upsert, step="ts_training", kind="ts_training_plan",
            registry=ts_models.ALGORITHMS, target=TASK_TARGET,
            make_spec=lambda models: search.make_ts_spec(train, ctx, models, metric, plan["backtest_windows"], budget,
                                                         hyperparams),
            write=lambda folder, spec: search.write_ts_inputs(folder, train, spec))
        task_id = away.start_local(local) if local else None
        pool = ThreadPoolExecutor(max_workers=1) if kaggle else None
        kaggle_run = pool.submit(away.run_kaggle, kaggle) if pool else None
        try:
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

        rows = shared.candidates(state)
        summary = {"metric": metric, "problem_type": "forecasting", "budget_minutes": plan["budget_minutes"],
                   "horizon": horizon, "backtest_windows": len(trainer.splits),
                   "trained": sorted(c.algorithm for c in rows if c.status == "trained"),
                   "failed": sorted(c.algorithm for c in rows if c.status == "failed"),
                   "stopped": sorted(c.algorithm for c in rows if c.status == "stopped"),
                   "trials": sum(c.trials or 0 for c in rows), "rows_train": len(train), "rows_test": horizon,
                   "kept_from_earlier_attempt": sorted(earlier), "ran_now": sorted(results)}
        if not summary["trained"]:
            raise RuntimeError("No forecaster could be trained: " + "; ".join(
                f"{c.algorithm}: {c.reason}" for c in rows if c.reason))
        step.output = summary
    return {"training": summary}


def _fit_predict(algorithm, params, ctx, history, horizon):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ts_models.build(algorithm, params, ctx).fit(history)
        return model, np.asarray(model.predict(horizon), dtype=float)


def ts_evaluation(state) -> dict:
    plan = _plan(state)
    metric = plan["metric"]
    with step_run("ts_evaluation", state) as step:
        series, train, horizon, _ = _split(state)
        ctx = context.model_context(state, train, horizon)
        full_ctx = context.model_context(state, series, horizon)
        trained = sorted((c for c in shared.candidates(state) if c.status == "trained" and c.cv_mean is not None),
                         key=lambda c: c.cv_mean)  # every forecasting metric: lower is better
        choice = context.choice(state)
        info = {k: choice.get(k) for k in ("timestamp_column", "target_column", "series_column", "series_value",
                                           "aggregation")}
        freq = context.frequency(state)
        model_dir = context.output_dir(state) / "models"
        root = Path(get_storage().path("")).resolve()
        actual = series.to_numpy(dtype=float)[-horizon:]
        leaderboard, tracked, forecasts = [], [], {}
        never_out = lambda: None  # noqa: E731 - evaluation has no budget, only Stop
        guess = _naive_backtest(train, ctx, metric, plan["backtest_windows"])

        for rank, candidate in enumerate(trained, start=1):
            signals.check(state.workflow_id)
            params = candidate.params or {}
            trainer = backtest.TsTrainer(train, ctx, backtest.TsPlan([], metric, plan["backtest_windows"], 1e9),
                                         on_event=lambda *a, **k: None, on_result=lambda r: None,
                                         should_stop=never_out)
            _, _, abs_errors = trainer.backtest(candidate.algorithm, params, check=False)
            widths = backtest.interval_widths(abs_errors, horizon)
            _, holdout_pred = _fit_predict(candidate.algorithm, params, ctx, train, horizon)
            report = backtest.report(actual, holdout_pred, train.to_numpy(dtype=float), ctx.season)
            final_model, future = _fit_predict(candidate.algorithm, params, full_ctx, series, horizon)
            path = ts_bundle.save(final_model, series, algorithm=candidate.algorithm, metric=metric, horizon=horizon,
                                  freq_alias=freq.alias, frequency=freq.name, widths=widths, series_info=info,
                                  directory=model_dir)
            label = ts_models.ALGORITHMS[candidate.algorithm].label
            # Fit check: the backtest periods it was tuned on vs the hidden last points vs "same as last season"
            fit = (fit_check.diagnose(metric, candidate.cv_mean, report.get(metric), guess, candidate.cv_std,
                                      seen="the backtest periods it was tuned on",
                                      unseen=f"the last {horizon} points it never saw")
                   if ts_models.ALGORITHMS[candidate.algorithm].family != "baseline" else
                   {"verdict": "baseline", "message": "A simple baseline: other models are compared with it."})
            forecasts[candidate.algorithm] = {"holdout": [round(float(v), 6) for v in holdout_pred],
                                              "future": ts_bundle.forecast(_loaded(path), horizon)}
            shared._upsert(state, candidate.algorithm, rank=rank, test_metrics=report,
                           artifact_key=Path(path).resolve().relative_to(root).as_posix(),
                           details={**(candidate.details or {}), "interval_widths": widths, "fit": fit},
                           finished_at=datetime.now(timezone.utc))
            events.emit_for(state, f"{label}: holdout {metric} {report.get(metric)}", step="ts_evaluation")
            tracked.append({"algorithm": candidate.algorithm, "label": label, "params": params,
                            "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "test_metrics": report,
                            "path": path})
            leaderboard.append({"rank": rank, "algorithm": candidate.algorithm, "label": label,
                                "family": ts_models.ALGORITHMS[candidate.algorithm].family,
                                "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "trials": candidate.trials,
                                "fit_seconds": candidate.fit_seconds, "holdout": report,
                                "fit": {k: fit.get(k) for k in ("verdict", "severity")}})
        _track(state, series, metric, tracked)

        best = leaderboard[0]["algorithm"] if leaderboard else None
        tail = series.iloc[-FORECAST_TAIL:]
        summary = {
            "metric": metric, "lower_is_better": True, "problem_type": "forecasting", "leaderboard": leaderboard,
            "best": best, "importance": [], "notes": [], "excluded_columns": {}, "new_features": [], "classes": None,
            "horizon": horizon, "frequency": freq.name,
            "forecast": {
                "history": {"timestamps": [t.isoformat() for t in tail.index], "values": tail.round(6).tolist()},
                "holdout_start": series.index[-horizon].isoformat(),
                "models": forecasts,
            } if best else None,
        }
        step.output = {k: v for k, v in summary.items() if k != "forecast"}
    return {"evaluation": summary}


def _naive_backtest(train, ctx, metric: str, windows: int) -> float | None:
    """The backtest error of "the same as last season" (or "the last value"): what a model must beat."""
    key = "ts_seasonal_naive" if (ctx.season or 1) > 1 else "ts_naive"
    trainer = backtest.TsTrainer(train, ctx, backtest.TsPlan([], metric, windows, 1e9), on_event=lambda *a, **k: None,
                                 on_result=lambda r: None, should_stop=lambda: None)
    try:
        return round(float(trainer.backtest(key, {}, check=False)[0]), 6)
    except Exception:  # noqa: BLE001 - without a baseline the check still compares backtest and holdout
        return None


def _loaded(path: Path) -> dict:
    import joblib
    return joblib.load(path)  # our own file, just written by this node


def _track(state, series, metric: str, models: list[dict]) -> None:
    """MLflow is best effort, exactly like tabular training."""
    if not models or not tracking.enabled():
        return

    horizon = int(context.choice(state)["horizon"])
    data = SimpleNamespace(problem_type="forecasting", target=series.name,  # the shape tabular tracking reads
                           X_train=series.iloc[:-horizon], X_test=series.iloc[-horizon:])
    shared._track(state, data, metric, models)
