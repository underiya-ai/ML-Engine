"""
Training under a time budget: a cheap baseline for every chosen model, then successive
halving with Optuna (strong models get more trials, weak ones stop early).

- Budget: no new fold / trial starts after the deadline; a fit already running finishes.
- Stop: `should_stop()` is checked between folds and trials (cooperative, keeps results).
- Every score is cross-validated on the TRAINING split; the holdout set is not touched here.
"""

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from app.jobs.signals import JobStopped
from app.ml import hyperparams as H
from app.ml import imbalance
from app.ml import metrics as M
from app.ml.models import ALGORITHMS


logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

CV_MAX_ROWS = 200_000
CLUSTER_MAX_ROWS = 20_000
TOP_K = 4


@dataclass
class TrainingPlan:
    algorithms: list[str]
    metric: str
    folds: int
    budget_seconds: float
    hyperparams: dict = field(default_factory=dict)   # model -> the user's choices (Phase 7H); empty = Auto
    imbalance: dict = field(default_factory=dict)     # {"strategy": auto|class_weight|smote|undersample|none, "threshold": bool}


@dataclass
class Result:
    algorithm: str
    status: str = "pending"            # trained | failed | stopped
    reason: str | None = None
    baseline: float | None = None      # internal score (higher is better)
    best: float | None = None
    best_std: float | None = None
    params: dict = field(default_factory=dict)
    raw: dict | None = None            # Optuna's own choices for params (None = the baseline fit)
    trials: int = 0
    seconds: float = 0.0


class _OutOfTime(Exception):
    pass


class Trainer:
    """
    Specialists reuse this class: a subclass sets `registry` (its own algorithms, same fields:
    label, space) and overrides `_pipeline` (how one candidate turns raw columns into a model).
    """
    registry = ALGORITHMS

    def __init__(self, data, preprocessor, plan: TrainingPlan, n_jobs: int,
                 on_event: Callable[..., None], on_result: Callable[[Result], None],
                 should_stop: Callable[[], str | None]):
        self.data, self.pre, self.plan, self.n_jobs = data, preprocessor, plan, n_jobs
        self.on_event, self.on_result, self.should_stop = on_event, on_result, should_stop
        self.problem = data.problem_type
        self.n_classes = len(data.classes) if data.classes else None
        self.deadline = time.monotonic() + plan.budget_seconds
        self.results = {a: Result(a) for a in plan.algorithms}
        X, y = data.X_train, data.y_train
        limit = CLUSTER_MAX_ROWS if self.problem == "clustering" else CV_MAX_ROWS
        if len(X) > limit:
            idx = np.random.default_rng(data.seed).choice(len(X), size=limit, replace=False)
            X, y = X.iloc[idx], (y.iloc[idx] if y is not None else None)
            on_event(f"Tuning uses a {limit:,}-row sample of {len(data.X_train):,} training rows; "
                     "the final models are fitted on all of them")
        self.X, self.y = X, y

    # --- helpers --------------------------------------------------------------

    def _check(self, allow_overtime: bool = False) -> None:
        reason = self.should_stop()
        if reason:
            raise JobStopped(reason)
        if not allow_overtime and time.monotonic() > self.deadline:
            raise _OutOfTime()

    def _strategy(self) -> str:
        return (self.plan.imbalance or {}).get("strategy") or "auto"

    def _pipeline(self, algorithm: str, params: dict) -> Pipeline:
        algo = self.registry[algorithm]
        strategy = self._strategy()
        if self.problem == "classification" and self.y is not None:
            params = imbalance.class_weight_params(algorithm, params, strategy, self.y)
        model = algo.build(self.problem, params, self.data.seed, self.n_jobs, self.n_classes or 0)
        names = {s["name"] for s in self._specs(algorithm)} if self.problem == "classification" else set()
        model = imbalance.wrap(model, self.problem, strategy, names, self.data.seed)
        return Pipeline([("pre", clone(self.pre)), ("model", model)])

    def _splits(self):
        folds = self.plan.folds
        if self.problem == "classification" and self.y.value_counts().min() >= folds:
            return list(StratifiedKFold(folds, shuffle=True, random_state=self.data.seed).split(self.X, self.y))
        return list(KFold(folds, shuffle=True, random_state=self.data.seed).split(self.X))

    def evaluate(self, algorithm: str, params: dict, trial: optuna.Trial | None = None) -> tuple[float, float]:
        """Cross-validated score (higher is better) and its std."""
        if self.problem == "clustering":
            self._check()
            pipe = self._pipeline(algorithm, params)
            labels = pipe.fit_predict(self.X)
            transformed = pipe.named_steps["pre"].transform(self.X)
            return M.clustering_score(np.asarray(transformed, dtype=float), labels, self.data.seed), 0.0
        scores = []
        for step, (train_idx, test_idx) in enumerate(self.splits):
            self._check()
            model = self._pipeline(algorithm, params).fit(self.X.iloc[train_idx], self.y.iloc[train_idx])
            scores.append(M.score(self.plan.metric, model, self.X.iloc[test_idx], self.y.iloc[test_idx],
                                  self.n_classes))
            if trial is not None:
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores)), float(np.std(scores))

    def _overrides(self, algorithm: str) -> dict:
        return (self.plan.hyperparams or {}).get(algorithm) or {}

    def _specs(self, algorithm: str) -> list[dict]:
        return H.describe(self.registry[algorithm].space, self.problem)

    def _show(self, score: float | None) -> str:
        return "n/a" if score is None else f"{M.to_display(self.plan.metric, score):.4f}"

    # --- stages ---------------------------------------------------------------

    def run(self) -> dict[str, Result]:
        self.splits = [] if self.problem == "clustering" else self._splits()
        self.on_event(f"Training {len(self.results)} model(s), metric {self.plan.metric}, "
                      f"{self.plan.folds}-fold CV, budget {self.plan.budget_seconds / 60:.1f} min")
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
            if fixed:
                result.params = dict(fixed)
            try:
                mean, std = self.evaluate(algorithm, fixed)
            except (_OutOfTime, JobStopped):
                raise
            except Exception as e:
                result.status, result.reason = "failed", f"{type(e).__name__}: {str(e)[:300]}"
                result.seconds += time.perf_counter() - started
                self.on_result(result)
                self.on_event(f"{self.registry[algorithm].label} failed: {result.reason}", level="warning")
                continue
            result.status, result.baseline, result.best, result.best_std = "trained", mean, mean, std
            result.trials, result.seconds = 1, result.seconds + time.perf_counter() - started
            self.on_result(result)
            self.on_event(f"{self.registry[algorithm].label} baseline {self.plan.metric} {self._show(mean)} "
                          f"(±{std:.4f}, {result.seconds:.1f}s)", level="progress",
                          data={"algorithm": algorithm, "score": M.to_display(self.plan.metric, mean)})

    def _tune(self) -> None:
        trained = [r for r in self.results.values() if r.status == "trained"]
        fixed = [r for r in trained if not getattr(self.registry[r.algorithm], "tunable", True)]
        for result in fixed:  # a fixed recipe (e.g. fine-tuning): repeating it would only cost time
            self.on_event(f"{self.registry[result.algorithm].label}: fixed recipe, not tuned")
        trained = [r for r in trained if r not in fixed]
        set_by_user = [r for r in trained if H.all_fixed(self._specs(r.algorithm), self._overrides(r.algorithm))]
        for result in set_by_user:
            self.on_event(f"{self.registry[result.algorithm].label}: every hyperparameter set by you, not tuned")
        trained = [r for r in trained if r not in set_by_user]
        survivors = sorted(trained, key=lambda r: r.best, reverse=True)[:TOP_K]
        for dropped in sorted(trained, key=lambda r: r.best, reverse=True)[TOP_K:]:
            self.on_event(f"{self.registry[dropped.algorithm].label}: kept at baseline (not in the top {TOP_K})")
        studies = {r.algorithm: optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.data.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3)) for r in survivors}

        round_no = 0
        while survivors:
            remaining = self.deadline - time.monotonic()
            if remaining <= 1:
                break
            round_no += 1
            share = remaining * (0.5 if len(survivors) > 1 else 1.0) / len(survivors)
            names = ", ".join(self.registry[r.algorithm].label for r in survivors)
            self.on_event(f"Tuning round {round_no}: {names} ({share:.0f}s each)")
            for result in survivors:
                self._optimize(studies[result.algorithm], result, share)
            if len(survivors) == 1:
                break
            survivors.sort(key=lambda r: r.best, reverse=True)
            keep = math.ceil(len(survivors) / 2)
            for dropped in survivors[keep:]:
                self.on_event(f"{self.registry[dropped.algorithm].label} stops tuning (weaker after round {round_no})")
            survivors = survivors[:keep]

    def _optimize(self, study: optuna.Study, result: Result, seconds: float) -> None:
        algo = self.registry[result.algorithm]

        def objective(trial: optuna.Trial) -> float:
            params = algo.space(H.OverrideTrial(trial, self._overrides(result.algorithm)), self.problem)
            mean, std = self.evaluate(result.algorithm, params, trial)
            trial.set_user_attr("std", std)
            trial.set_user_attr("params", params)
            return mean

        def after_trial(study_: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            if trial.state != optuna.trial.TrialState.COMPLETE:
                return
            result.trials += 1
            if result.best is None or trial.value > result.best:
                result.best, result.best_std = trial.value, trial.user_attrs.get("std")
                result.params = trial.user_attrs.get("params", trial.params)
                result.raw = dict(trial.params)
                self.on_result(result)
                self.on_event(f"{algo.label} trial {result.trials}: new best {self.plan.metric} "
                              f"{self._show(trial.value)}", level="progress",
                              data={"algorithm": result.algorithm, "score": M.to_display(self.plan.metric, trial.value)})

        started = time.perf_counter()
        try:
            study.optimize(objective, timeout=max(seconds, 1), callbacks=[after_trial],
                           catch=(ValueError, ArithmeticError))
        except _OutOfTime:
            pass  # the global budget ended inside this model's slice
        finally:
            result.seconds += time.perf_counter() - started
            self.on_result(result)
