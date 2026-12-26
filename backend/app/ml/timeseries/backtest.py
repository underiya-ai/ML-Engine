"""
Rolling-origin backtesting under a time budget.

    |------ train (expanding) ------|-- test (horizon) --|          window 1
    |---------- train ----------------------|-- test --|          window 2 ...
                                                        | holdout | (never used here)

Every test point comes AFTER every training point of its window, so no future value leaks
into a fit. Scores are "higher is better" inside (the negated error), like the tabular trainer.
"""

import logging
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import optuna
import pandas as pd

from app.jobs.signals import JobStopped
from app.ml import hyperparams as H
from app.ml.timeseries import models as ts_models
from app.ml.train import Result


logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.ERROR)

METRICS = ("mase", "mae", "rmse", "smape")
TOP_K = 3
INTERVALS = (80, 95)


# --- metrics -------------------------------------------------------------------------

def mase_scale(train: np.ndarray, season: int | None) -> float | None:
    """Mean absolute error of the in-sample (seasonal) naive forecast: MASE's denominator."""
    m = season if season and len(train) > season else 1
    if len(train) <= m:
        return None
    scale = float(np.mean(np.abs(train[m:] - train[:-m])))
    return scale if scale > 0 else None


def errors(metric: str, actual: np.ndarray, pred: np.ndarray, scale: float | None) -> float | None:
    actual, pred = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    if not np.all(np.isfinite(pred)):
        raise ValueError("the forecast contains NaN or infinite values")
    diff = actual - pred
    if metric == "mae":
        return float(np.mean(np.abs(diff)))
    if metric == "rmse":
        return float(np.sqrt(np.mean(diff ** 2)))
    if metric == "smape":
        denominator = np.abs(actual) + np.abs(pred)
        safe = np.where(denominator == 0, 1.0, denominator)
        return float(100 * np.mean(np.where(denominator == 0, 0.0, 2 * np.abs(diff) / safe)))
    if metric == "mase":
        return None if scale is None else float(np.mean(np.abs(diff)) / scale)
    raise ValueError(f"unknown metric {metric}")


def report(actual, pred, train: np.ndarray, season: int | None) -> dict:
    scale = mase_scale(train, season)
    return {m: (None if (v := errors(m, actual, pred, scale)) is None else round(v, 6)) for m in METRICS}


# --- windows -------------------------------------------------------------------------

def windows(length: int, horizon: int, count: int, min_train: int) -> list[tuple[int, int]]:
    """(train_end, test_end) positions; test = [train_end, test_end). Oldest window first."""
    out = []
    for k in range(count, 0, -1):
        test_end = length - (k - 1) * horizon
        train_end = test_end - horizon
        if train_end >= min_train:
            out.append((train_end, test_end))
    return out


def min_train_points(ctx: ts_models.Context) -> int:
    """Shortest history of a backtest window. Season-dependent models check their own needs and fail
    as a candidate (not the whole run) when a window is too short for them."""
    lags, windows_ = ts_models.default_lags(ctx)
    return max(max(lags + windows_) + 10, 12)


# --- trainer -------------------------------------------------------------------------

@dataclass
class TsPlan:
    algorithms: list[str]
    metric: str
    windows: int
    budget_seconds: float
    hyperparams: dict = field(default_factory=dict)   # model -> the user's choices (Phase 7H)


class _OutOfTime(Exception):
    pass


class TsTrainer:
    def __init__(self, series: pd.Series, ctx: ts_models.Context, plan: TsPlan,
                 on_event: Callable[..., None], on_result: Callable[[Result], None],
                 should_stop: Callable[[], str | None]):
        self.series, self.ctx, self.plan = series, ctx, plan
        self.on_event, self.on_result, self.should_stop = on_event, on_result, should_stop
        self.deadline = time.monotonic() + plan.budget_seconds
        self.results = {a: Result(a) for a in plan.algorithms}
        self.splits = windows(len(series), ctx.horizon, plan.windows, min_train_points(ctx))
        if not self.splits:
            raise ValueError(f"The series ({len(series)} points) is too short for a {ctx.horizon}-step backtest")
        self.y = series.to_numpy(dtype=float)

    def _check(self) -> None:
        reason = self.should_stop()
        if reason:
            raise JobStopped(reason)
        if time.monotonic() > self.deadline:
            raise _OutOfTime()

    def backtest(self, algorithm: str, params: dict, check: bool = True) -> tuple[float, float, np.ndarray]:
        """Mean and std of the metric over the windows, plus absolute errors (windows x horizon)."""
        scores, abs_errors = [], []
        for train_end, test_end in self.splits:
            if check:
                self._check()
            train = self.series.iloc[:train_end]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = ts_models.build(algorithm, params, self.ctx).fit(train).predict(test_end - train_end)
            actual = self.y[train_end:test_end]
            value = errors(self.plan.metric, actual, pred, mase_scale(train.to_numpy(dtype=float), self.ctx.season))
            if value is None:
                raise ValueError(f"{self.plan.metric} is undefined for this series (constant history)")
            scores.append(value)
            abs_errors.append(np.abs(actual - pred))
        return float(np.mean(scores)), float(np.std(scores)), np.vstack(abs_errors)

    def _label(self, algorithm: str) -> str:
        return ts_models.ALGORITHMS[algorithm].label

    def _overrides(self, algorithm: str) -> dict:
        return (self.plan.hyperparams or {}).get(algorithm) or {}

    def run(self) -> dict[str, Result]:
        self.on_event(f"Training {len(self.results)} forecaster(s), metric {self.plan.metric}, "
                      f"{len(self.splits)} backtest window(s) of {self.ctx.horizon} step(s), "
                      f"budget {self.plan.budget_seconds / 60:.1f} min")
        try:
            self._baselines()
            self._tune()
        except _OutOfTime:
            pass
        for result in self.results.values():
            if result.status == "pending":
                result.status, result.reason = "stopped", "time budget used up before this model could run"
                self.on_result(result)
        return self.results

    def _baselines(self) -> None:
        for algorithm, result in self.results.items():
            started = time.perf_counter()
            fixed = H.fixed_values(self._overrides(algorithm))
            try:
                mean, std, _ = self.backtest(algorithm, fixed)
            except (_OutOfTime, JobStopped):
                raise
            except Exception as e:  # noqa: BLE001 - one model failing must not stop the others
                result.status, result.reason = "failed", f"{type(e).__name__}: {str(e)[:300]}"
                result.seconds += time.perf_counter() - started
                self.on_result(result)
                self.on_event(f"{self._label(algorithm)} failed: {result.reason}", level="warning")
                continue
            result.status, result.baseline, result.best, result.best_std = "trained", -mean, -mean, std
            result.trials, result.seconds = 1, result.seconds + time.perf_counter() - started
            result.params = dict(fixed)
            self.on_result(result)
            self.on_event(f"{self._label(algorithm)} backtest {self.plan.metric} {mean:.4f} (±{std:.4f}, "
                          f"{result.seconds:.1f}s)", level="progress",
                          data={"algorithm": algorithm, "score": round(mean, 6)})

    def _tune(self) -> None:
        tunable = [r for r in self.results.values()
                   if r.status == "trained" and ts_models.ALGORITHMS[r.algorithm].space is not None
                   and not H.all_fixed(H.describe(ts_models.ALGORITHMS[r.algorithm].space, self.ctx),
                                       self._overrides(r.algorithm))]
        survivors = sorted(tunable, key=lambda r: r.best, reverse=True)[:TOP_K]
        if not survivors:
            return
        remaining = self.deadline - time.monotonic()
        if remaining <= 2:
            return
        share = remaining / len(survivors)
        self.on_event("Tuning " + ", ".join(self._label(r.algorithm) for r in survivors) + f" ({share:.0f}s each)")
        for result in survivors:
            self._optimize(result, share)

    def _optimize(self, result: Result, seconds: float) -> None:
        algo = ts_models.ALGORITHMS[result.algorithm]
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.ctx.seed))

        def objective(trial):
            params = algo.space(H.OverrideTrial(trial, self._overrides(result.algorithm)), self.ctx)
            mean, std, _ = self.backtest(result.algorithm, params)
            trial.set_user_attr("std", std)
            trial.set_user_attr("params", params)
            return -mean

        def after_trial(study_, trial):
            if trial.state != optuna.trial.TrialState.COMPLETE:
                return
            result.trials += 1
            if result.best is None or trial.value > result.best:
                result.best, result.best_std = trial.value, trial.user_attrs.get("std")
                result.params = trial.user_attrs.get("params", trial.params)
                result.raw = dict(trial.params)       # what a search away from the server sends back
                self.on_result(result)
                self.on_event(f"{algo.label} trial {result.trials}: new best {self.plan.metric} {-trial.value:.4f}",
                              level="progress", data={"algorithm": result.algorithm, "score": round(-trial.value, 6)})

        started = time.perf_counter()
        try:
            study.optimize(objective, timeout=max(seconds, 1), callbacks=[after_trial],
                           catch=(ValueError, ArithmeticError, np.linalg.LinAlgError))
        except _OutOfTime:
            pass
        finally:
            result.seconds += time.perf_counter() - started
            self.on_result(result)


# --- intervals ------------------------------------------------------------------------

def interval_widths(abs_errors: np.ndarray, horizon: int) -> dict[str, list[float]]:
    """
    Empirical interval half-widths per horizon step from backtest errors. Step j pools the
    errors of steps 1..j (more samples, widths never shrink further out).
    """
    out = {}
    for level in INTERVALS:
        widths, running = [], 0.0
        for j in range(horizon):
            pooled = abs_errors[:, : j + 1].ravel()
            running = max(running, float(np.quantile(pooled, level / 100)))
            widths.append(round(running, 6))
        out[str(level)] = widths
    return out


def extend_widths(widths: list[float], horizon: int) -> list[float]:
    """Beyond the trained horizon the uncertainty keeps growing (square-root rule)."""
    if horizon <= len(widths):
        return widths[:horizon]
    base = widths[-1]
    n = len(widths)
    return widths + [round(base * math.sqrt((n + i + 1) / n), 6) for i in range(horizon - n)]
