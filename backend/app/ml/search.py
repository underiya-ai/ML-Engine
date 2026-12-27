"""
The hyperparameter search of a tabular model, portable (Phase 10).

The same code runs on this server, on the user's own computer (the local runner ships this file)
and on Kaggle CPU. Only the search runs away from the server, on the TRAINING split: what comes
back is, per model, Optuna's raw choices and the cross-validated score. The server never loads
a model file from outside; it checks every returned choice against the model's search space
(ReplayTrial), rebuilds the parameters itself and does the final fit and the holdout score.

Files of one search (a folder):
    spec.json       columns, approved plans, metric, folds, budget, the user's hyperparameters, seed
    train.parquet   the training rows (+ __target__); the holdout rows are never written

A time-series search (spec "agent": "timeseries") has the same files: the series before its
holdout (__time__, __target__) and the model context (frequency, season, horizon...).
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from app.ml import hyperparams as H
from app.ml.models import ALGORITHMS
from app.ml.preprocess import build_preprocessor
from app.ml.train import Result, Trainer, TrainingPlan

SPEC_VERSION = 1
TARGET = "__target__"
TIME = "__time__"
AGENTS = ("tabular", "timeseries")
SPEC_FILE, DATA_FILE, RESULTS_FILE = "spec.json", "train.parquet", "results.json"
STATUSES = ("trained", "failed", "stopped")
MAX_SCORE = 1e12
MAX_TRIALS = 1_000_000
MAX_SECONDS = 7 * 24 * 3600
APPROVED_KEYS = ("cleaning_plan", "scaling_plan")


def _plain(value):
    """numpy scalars -> Python (class labels in the spec)."""
    return value.item() if hasattr(value, "item") else value


def make_spec(data, approved: dict, models: list[str], metric: str, folds: int, budget_seconds: float,
              hyperparams: dict | None, imbalance: dict | None = None) -> dict:
    return {
        "version": SPEC_VERSION, "agent": "tabular", "problem_type": data.problem_type,
        "classes": [_plain(c) for c in data.classes] if data.classes else None,
        "numeric": list(data.numeric), "categorical": dict(data.categorical),
        "new_features": list(data.new_features), "seed": int(data.seed),
        "approved": {k: approved.get(k) for k in APPROVED_KEYS if approved.get(k) is not None},
        "plan": {"models": list(models), "metric": metric, "folds": int(folds),
                 "budget_seconds": float(budget_seconds),
                 "hyperparams": {m: (hyperparams or {}).get(m) or {} for m in models},
                 "imbalance": dict(imbalance or {})},
        "rows": int(len(data.X_train)),
    }


def write_inputs(folder: Path, data, spec: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame = data.X_train.copy()
    frame.columns = [str(c) for c in frame.columns]
    if data.y_train is not None:
        frame[TARGET] = data.y_train.to_numpy()
    frame.to_parquet(folder / DATA_FILE, index=False)
    (folder / SPEC_FILE).write_text(json.dumps(spec), encoding="utf-8")


def load_inputs(folder: Path):
    spec = _spec(folder)
    frame = pd.read_parquet(Path(folder) / DATA_FILE)
    y = frame.pop(TARGET) if TARGET in frame.columns else None
    data = SimpleNamespace(problem_type=spec["problem_type"], target=TARGET, X_train=frame, y_train=y,
                           X_test=None, y_test=None, classes=spec["classes"], numeric=spec["numeric"],
                           categorical=spec["categorical"], new_features=spec["new_features"],
                           seed=spec["seed"], column_plans={})
    return spec, data, build_preprocessor(data, spec["approved"])


def result_dict(result: Result) -> dict:
    return {"algorithm": result.algorithm, "status": result.status, "reason": result.reason,
            "baseline": result.baseline, "best": result.best, "best_std": result.best_std,
            "raw": result.raw, "trials": result.trials, "seconds": round(result.seconds, 2)}


def _spec(folder: Path) -> dict:
    spec = json.loads((Path(folder) / SPEC_FILE).read_text(encoding="utf-8"))
    if spec.get("version") != SPEC_VERSION:
        raise ValueError(f"this runner understands search version {SPEC_VERSION}, not {spec.get('version')}")
    if spec.get("agent", "tabular") not in AGENTS:
        raise ValueError(f"this runner cannot search for {str(spec.get('agent'))[:40]!r}")
    return spec


def run(folder: Path, n_jobs: int, on_event, on_result, should_stop) -> list[dict]:
    """The search itself. on_result gets a result dict every time a model improves."""
    if _spec(folder).get("agent") == "timeseries":
        return run_ts(folder, n_jobs, on_event, on_result, should_stop)
    spec, data, pre = load_inputs(folder)
    plan = spec["plan"]
    trainer = Trainer(data, pre, TrainingPlan(plan["models"], plan["metric"], plan["folds"], plan["budget_seconds"],
                                              plan["hyperparams"], plan.get("imbalance") or {}), n_jobs,
                      on_event=on_event, on_result=lambda r: on_result(result_dict(r)), should_stop=should_stop)
    return [result_dict(r) for r in trainer.run().values()]


# --- time series -------------------------------------------------------------------------------

CONTEXT_KEYS = ("freq_alias", "season", "calendar", "trend", "seed", "length", "horizon")


def make_ts_spec(train, ctx, models: list[str], metric: str, windows: int, budget_seconds: float,
                 hyperparams: dict | None) -> dict:
    """train = the series WITHOUT its holdout; ctx = its model context (app.ml.timeseries.models)."""
    return {
        "version": SPEC_VERSION, "agent": "timeseries",
        "context": {"freq_alias": ctx.freq_alias, "season": ctx.season, "calendar": list(ctx.calendar),
                    "trend": bool(ctx.trend), "seed": int(ctx.seed), "length": int(ctx.length),
                    "horizon": int(ctx.horizon)},
        "plan": {"models": list(models), "metric": metric, "windows": int(windows),
                 "budget_seconds": float(budget_seconds),
                 "hyperparams": {m: (hyperparams or {}).get(m) or {} for m in models}},
        "rows": int(len(train)),
    }


def write_ts_inputs(folder: Path, train, spec: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({TIME: train.index, TARGET: train.to_numpy(dtype=float)})
    frame.to_parquet(folder / DATA_FILE, index=False)
    (folder / SPEC_FILE).write_text(json.dumps(spec), encoding="utf-8")


def ts_context(spec: dict, n_jobs: int = 1):
    from app.ml.timeseries import models as ts_models
    c = spec["context"]
    return ts_models.Context(freq_alias=str(c["freq_alias"]), season=c["season"], calendar=tuple(c["calendar"]),
                             trend=bool(c["trend"]), seed=int(c["seed"]), n_jobs=int(n_jobs),
                             length=int(c["length"]), horizon=int(c["horizon"]))


def run_ts(folder: Path, n_jobs: int, on_event, on_result, should_stop) -> list[dict]:
    from app.ml.timeseries import backtest
    spec = _spec(folder)
    frame = pd.read_parquet(Path(folder) / DATA_FILE)
    ctx = ts_context(spec, n_jobs)
    index = pd.DatetimeIndex(pd.to_datetime(frame[TIME]))
    series = pd.Series(frame[TARGET].to_numpy(dtype=float), index=index, name=TARGET).asfreq(ctx.freq_alias)
    if series.isna().any():
        raise ValueError("the series has gaps; it must be the cleaned, regular series")
    plan = spec["plan"]
    trainer = backtest.TsTrainer(series, ctx, backtest.TsPlan(plan["models"], plan["metric"], plan["windows"],
                                                              plan["budget_seconds"], plan["hyperparams"]),
                                 on_event=on_event, on_result=lambda r: on_result(result_dict(r)),
                                 should_stop=should_stop)
    return [result_dict(r) for r in trainer.run().values()]


# --- checking what came back (on the server) ----------------------------------------------------

class ReplayTrial:
    """Answers the search space's suggest calls from returned raw choices, each inside its range."""

    def __init__(self, raw: dict):
        if not isinstance(raw, dict):
            raise ValueError("raw choices must be an object")
        self.raw, self.used = raw, set()

    def _get(self, name):
        if name not in self.raw:
            raise ValueError(f"no value for {name}")
        self.used.add(name)
        return self.raw[name]

    def suggest_int(self, name, low, high, step=1, log=False):
        v = self._get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or float(v) != int(v):
            raise ValueError(f"{name} must be a whole number")
        v = int(v)
        if not low <= v <= high or (step and (v - low) % step):
            raise ValueError(f"{name}={v} is outside {low}..{high}")
        return v

    def suggest_float(self, name, low, high, *, step=None, log=False):
        v = self._get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a number")
        slack = 1e-9 * max(abs(low), abs(high), 1.0)
        if not low - slack <= v <= high + slack:
            raise ValueError(f"{name}={v} is outside {low}..{high}")
        return float(min(max(v, low), high))

    def suggest_categorical(self, name, choices):
        v = self._get(name)
        for choice in choices:
            if (v is choice) or (type(v) is type(choice) and v == choice):
                return choice
        raise ValueError(f"{name}={v!r} is not one of the options")

    def report(self, *a, **k):
        pass

    def should_prune(self) -> bool:
        return False

    def set_user_attr(self, *a, **k):
        pass


def replay(problem, algorithm: str, raw: dict | None, overrides: dict | None, registry=ALGORITHMS) -> dict:
    """The model's parameters, built here from the returned choices (None = the baseline fit).
    problem: the problem type (tabular) or the model context (time series): what the space reads."""
    if raw is None:
        return H.fixed_values(overrides)
    algo = registry[algorithm]
    if algo.space is None:
        raise ValueError(f"{algorithm} has nothing to tune, so it cannot return tuned choices")
    trial = ReplayTrial(raw)
    params = algo.space(H.OverrideTrial(trial, overrides or {}), problem)
    extra = set(raw) - trial.used
    if extra:
        raise ValueError(f"unknown choice(s): {', '.join(sorted(map(str, extra)))[:200]}")
    return params


def _number(value, name: str, optional: bool = True):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or abs(value) > MAX_SCORE:
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def check_result(spec: dict, item, registry=None) -> Result:
    """One returned result -> a Result with parameters rebuilt here. Raises ValueError when invalid."""
    timeseries = spec.get("agent") == "timeseries"
    if registry is None:
        if timeseries:
            from app.ml.timeseries.models import ALGORITHMS as registry
        else:
            registry = ALGORITHMS
    if not isinstance(item, dict):
        raise ValueError("a result must be an object")
    algorithm = item.get("algorithm")
    if algorithm not in spec["plan"]["models"] or algorithm not in registry:
        raise ValueError(f"unexpected model {str(algorithm)[:60]!r}")
    status = item.get("status")
    if status not in STATUSES:
        raise ValueError(f"{algorithm}: unknown status")
    trials, seconds = item.get("trials") or 0, item.get("seconds") or 0
    if isinstance(trials, bool) or not isinstance(trials, int) or not 0 <= trials <= MAX_TRIALS:
        raise ValueError(f"{algorithm}: bad trial count")
    seconds = _number(seconds, "seconds", optional=False)
    if not 0 <= seconds <= MAX_SECONDS:
        raise ValueError(f"{algorithm}: bad duration")
    result = Result(algorithm, status=status, reason=str(item.get("reason") or "")[:500] or None,
                    baseline=_number(item.get("baseline"), "baseline"), best=_number(item.get("best"), "best"),
                    best_std=_number(item.get("best_std"), "best_std"), trials=trials, seconds=seconds)
    if status == "trained":
        if result.best is None:
            raise ValueError(f"{algorithm}: a trained model needs a score")
        overrides = spec["plan"]["hyperparams"].get(algorithm) or {}
        result.raw = item.get("raw")
        problem = ts_context(spec) if timeseries else spec["problem_type"]
        result.params = replay(problem, algorithm, result.raw, overrides, registry)
    return result
