"""
Training anomaly detectors under a time budget.

With a label (evaluation only): the label is split off first. 70% of rows = tuning part,
scored with 3 stratified folds (fit on the fold's train rows WITHOUT the label, PR-AUC etc. on
its other rows); Optuna tunes the best tunable models. 30% = holdout, which tuning never sees.

Without a label: no accuracy exists. Each model is fit on 3 different 80% subsamples and the
scores they give the same rows are compared (stability). No tuning: there is nothing honest
to tune against.
"""

import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from app.jobs.signals import JobStopped
from app.ml import hyperparams as H
from app.ml.anomaly import models as ad_models, prep as ad_prep, scores
from app.ml.train import Result


optuna.logging.set_verbosity(optuna.logging.ERROR)

FIT_CAP = 50_000           # rows a detector learns from (scoring always covers every row)
STABILITY_ROWS = 20_000    # rows compared between subsample fits
SUBSAMPLES = 3
SUBSAMPLE_SHARE = 0.8
FOLDS = 3
HOLDOUT_SHARE = 0.3
TOP_K = 3
MAX_TRIALS = 40
PERFECT = 0.999  # nothing left to gain by tuning
MIN_ROWS = 50
MIN_POSITIVES_FOR_FOLDS = 6


@dataclass
class AdData:
    X: pd.DataFrame                    # every row, coerced feature columns
    numeric: list[str]
    categorical: list[str]
    levels: dict[str, int]
    plan: ad_prep.PrepPlan
    seed: int
    n_jobs: int
    y: np.ndarray | None = None        # 0/1 label, evaluation only
    fit_rows: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    tune_rows: np.ndarray | None = None
    holdout_rows: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def labelled(self) -> bool:
        return self.y is not None

    def prep(self):
        return ad_prep.build(self.plan, self.numeric, self.categorical, self.levels)


def make_data(X: pd.DataFrame, numeric: list[str], categorical: list[str], plan: ad_prep.PrepPlan, seed: int,
              n_jobs: int, y: np.ndarray | None = None) -> AdData:
    if len(X) < MIN_ROWS:
        raise ValueError(f"Anomaly detection needs at least {MIN_ROWS} rows (got {len(X)})")
    levels = {c: int(X[c].nunique(dropna=True)) for c in categorical}
    data = AdData(X=X.reset_index(drop=True), numeric=numeric, categorical=categorical, levels=levels, plan=plan,
                  seed=seed, n_jobs=n_jobs, y=None if y is None else np.asarray(y, dtype=int))
    rng = np.random.default_rng(seed)
    everything = np.arange(len(X))
    if data.labelled:
        positives = int(data.y.sum())
        if positives < MIN_POSITIVES_FOR_FOLDS or positives == len(X):
            data.notes.append(f"The label has {positives} positive row(s): too few to measure quality, "
                              "so models are compared by stability instead")
            data.y = None
        else:
            tune, holdout = train_test_split(everything, test_size=HOLDOUT_SHARE, stratify=data.y, random_state=seed)
            data.tune_rows, data.holdout_rows = np.sort(tune), np.sort(holdout)
    fit = everything if len(X) <= FIT_CAP else np.sort(rng.choice(everything, FIT_CAP, replace=False))
    data.fit_rows = fit
    if len(X) > FIT_CAP:
        data.notes.append(f"Detectors learn from {FIT_CAP:,} sampled rows; all {len(X):,} rows are scored")
    return data


def fit(data: AdData, algorithm: str, params: dict, rows: np.ndarray) -> ad_models.Detector:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ad_models.build(algorithm, data.prep(), params, data.seed, data.n_jobs).fit(data.X.iloc[rows])


def score_rows(detector: ad_models.Detector, data: AdData, rows: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return detector.raw_scores(data.X.iloc[rows])


@dataclass
class AdPlan:
    algorithms: list[str]
    metric: str
    budget_seconds: float
    hyperparams: dict = field(default_factory=dict)   # model -> the user's choices (Phase 7H)


class _OutOfTime(Exception):
    pass


class AdTrainer:
    def __init__(self, data: AdData, plan: AdPlan, on_event: Callable[..., None],
                 on_result: Callable[[Result], None], should_stop: Callable[[], str | None]):
        self.data, self.plan = data, plan
        self.on_event, self.on_result, self.should_stop = on_event, on_result, should_stop
        self.deadline = time.monotonic() + plan.budget_seconds
        self.results = {a: Result(a) for a in plan.algorithms}

    def _check(self) -> None:
        reason = self.should_stop()
        if reason:
            raise JobStopped(reason)
        if time.monotonic() > self.deadline:
            raise _OutOfTime()

    def evaluate(self, algorithm: str, params: dict, check: bool = True) -> tuple[float, float]:
        """Mean and std of the plan's metric (higher is better for every anomaly metric)."""
        d = self.data
        values = []
        if d.labelled:
            y_tune = d.y[d.tune_rows]
            folds = StratifiedKFold(FOLDS, shuffle=True, random_state=d.seed)
            for train, test in folds.split(d.tune_rows, y_tune):
                if check:
                    self._check()
                detector = fit(d, algorithm, params, d.tune_rows[train])
                value = scores.metric_value(self.plan.metric, y_tune[test],
                                            score_rows(detector, d, d.tune_rows[test]))
                if value is None:
                    raise ValueError(f"{self.plan.metric} is undefined on a fold without positives")
                values.append(value)
            return float(np.mean(values)), float(np.std(values))
        rng = np.random.default_rng(d.seed)
        compare = d.fit_rows if len(d.fit_rows) <= STABILITY_ROWS else \
            np.sort(rng.choice(d.fit_rows, STABILITY_ROWS, replace=False))
        sets = []
        for _ in range(SUBSAMPLES):
            if check:
                self._check()
            rows = np.sort(rng.choice(d.fit_rows, int(len(d.fit_rows) * SUBSAMPLE_SHARE), replace=False))
            sets.append(score_rows(fit(d, algorithm, params, rows), d, compare))
        return scores.stability(sets)

    def _overrides(self, algorithm: str) -> dict:
        return (self.plan.hyperparams or {}).get(algorithm) or {}

    def _label(self, algorithm: str) -> str:
        return ad_models.ALGORITHMS[algorithm].label

    def run(self) -> dict[str, Result]:
        how = "3 stratified folds on the labelled tuning rows" if self.data.labelled else \
            "stability over 3 subsamples (no label)"
        self.on_event(f"Training {len(self.results)} detector(s), metric {self.plan.metric}, {how}, "
                      f"budget {self.plan.budget_seconds / 60:.1f} min")
        try:
            self._defaults()
            if self.data.labelled:
                self._tune()
        except _OutOfTime:
            pass
        for result in self.results.values():
            if result.status == "pending":
                result.status, result.reason = "stopped", "time budget used up before this model could run"
                self.on_result(result)
        return self.results

    def _defaults(self) -> None:
        for algorithm, result in self.results.items():
            started = time.perf_counter()
            fixed = H.fixed_values(self._overrides(algorithm))
            try:
                mean, std = self.evaluate(algorithm, fixed)
            except (_OutOfTime, JobStopped):
                raise
            except Exception as e:  # noqa: BLE001 - one model failing must not stop the others
                result.status, result.reason = "failed", f"{type(e).__name__}: {str(e)[:300]}"
                result.seconds += time.perf_counter() - started
                self.on_result(result)
                self.on_event(f"{self._label(algorithm)} failed: {result.reason}", level="warning")
                continue
            result.status, result.baseline, result.best, result.best_std = "trained", mean, mean, std
            result.trials, result.seconds = 1, result.seconds + time.perf_counter() - started
            result.params = dict(fixed)
            self.on_result(result)
            self.on_event(f"{self._label(algorithm)} {self.plan.metric} {mean:.4f} (±{std:.4f}, "
                          f"{result.seconds:.1f}s)", level="progress",
                          data={"algorithm": algorithm, "score": round(mean, 6)})

    def _tune(self) -> None:
        tunable = [r for r in self.results.values()
                   if r.status == "trained" and ad_models.ALGORITHMS[r.algorithm].space is not None
                   and r.best < PERFECT
                   and not H.all_fixed(H.describe(ad_models.ALGORITHMS[r.algorithm].space),
                                       self._overrides(r.algorithm))]
        survivors = sorted(tunable, key=lambda r: r.best, reverse=True)[:TOP_K]
        remaining = self.deadline - time.monotonic()
        if not survivors or remaining <= 2:
            return
        share = remaining / len(survivors)
        self.on_event("Tuning " + ", ".join(self._label(r.algorithm) for r in survivors) + f" ({share:.0f}s each)")
        for result in survivors:
            self._optimize(result, share)

    def _optimize(self, result: Result, seconds: float) -> None:
        algo = ad_models.ALGORITHMS[result.algorithm]
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.data.seed))

        def objective(trial):
            params = algo.space(H.OverrideTrial(trial, self._overrides(result.algorithm)))
            mean, std = self.evaluate(result.algorithm, params)
            trial.set_user_attr("std", std)
            trial.set_user_attr("params", params)
            return mean

        def after_trial(study_, trial):
            if trial.state != optuna.trial.TrialState.COMPLETE:
                return
            result.trials += 1
            if result.best is None or trial.value > result.best:
                result.best, result.best_std = trial.value, trial.user_attrs.get("std")
                result.params = trial.user_attrs.get("params", trial.params)
                self.on_result(result)
                self.on_event(f"{algo.label} trial {result.trials}: new best {self.plan.metric} {trial.value:.4f}",
                              level="progress", data={"algorithm": result.algorithm, "score": round(trial.value, 6)})

        started = time.perf_counter()
        try:
            study.optimize(objective, n_trials=MAX_TRIALS, timeout=max(seconds, 1), callbacks=[after_trial],
                           catch=(ValueError, ArithmeticError, np.linalg.LinAlgError))
        except _OutOfTime:
            pass
        finally:
            result.seconds += time.perf_counter() - started
            self.on_result(result)
