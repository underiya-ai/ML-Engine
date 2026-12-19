"""
Forecasters with one interface: fit(series) -> self, predict(horizon) -> np.ndarray.

`series` is a float pd.Series on a regular DatetimeIndex without NaN. Lag-based ML models
forecast recursively (each prediction becomes the next step's lag), so they only ever see the
past, in training and in forecasting alike.
"""

import logging
import math
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from app.ml.timeseries.series import future_index


@dataclass(frozen=True)
class Context:
    """What the models need to know about the series."""
    freq_alias: str
    season: int | None        # main seasonal period (None = no clear season)
    calendar: tuple[str, ...]
    trend: bool
    seed: int
    n_jobs: int
    length: int
    horizon: int


class Forecaster:
    def fit(self, series: pd.Series) -> "Forecaster":
        raise NotImplementedError

    def predict(self, horizon: int) -> np.ndarray:
        raise NotImplementedError


# --- baselines ---------------------------------------------------------------------

class Naive(Forecaster):
    def fit(self, series):
        self.last = float(series.iloc[-1])
        return self

    def predict(self, horizon):
        return np.full(horizon, self.last)


class SeasonalNaive(Forecaster):
    def __init__(self, season: int):
        self.season = season

    def fit(self, series):
        if len(series) < self.season:
            raise ValueError(f"needs at least one full season ({self.season} points)")
        self.tail = series.to_numpy(dtype=float)[-self.season:]
        return self

    def predict(self, horizon):
        return np.array([self.tail[i % self.season] for i in range(horizon)])


# --- statistical -------------------------------------------------------------------

class ETS(Forecaster):
    def __init__(self, trend: str | None, damped: bool, seasonal: str | None, season: int | None):
        self.trend, self.damped, self.seasonal, self.season = trend, damped, seasonal, season

    def fit(self, series):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        seasonal = self.seasonal if self.season and len(series) >= 2 * self.season else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(series.to_numpy(dtype=float), trend=self.trend,
                                         damped_trend=bool(self.trend and self.damped), seasonal=seasonal,
                                         seasonal_periods=self.season if seasonal else None,
                                         initialization_method="estimated")
            self.result = model.fit(optimized=True)
        return self

    def predict(self, horizon):
        return np.asarray(self.result.forecast(horizon), dtype=float)


class SARIMA(Forecaster):
    def __init__(self, order: tuple, seasonal_order: tuple):
        self.order, self.seasonal_order = tuple(order), tuple(seasonal_order)

    def fit(self, series):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(series.to_numpy(dtype=float), order=self.order, seasonal_order=self.seasonal_order,
                            trend="c" if self.order[1] == 0 and self.seasonal_order[1] == 0 else None,
                            enforce_stationarity=False, enforce_invertibility=False)
            self.result = model.fit(disp=False, maxiter=60)
        return self

    def predict(self, horizon):
        return np.asarray(self.result.forecast(horizon), dtype=float)


def _quiet_prophet() -> None:
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)


class ProphetModel(Forecaster):
    """Prophet; pickled through its own JSON format (the Stan backend object is not picklable)."""

    def __init__(self, freq_alias: str, changepoint_prior_scale: float, seasonality_prior_scale: float,
                 seasonality_mode: str):
        self.freq_alias = freq_alias
        self.params = {"changepoint_prior_scale": changepoint_prior_scale,
                       "seasonality_prior_scale": seasonality_prior_scale, "seasonality_mode": seasonality_mode}
        self.model = None

    def fit(self, series):
        _quiet_prophet()
        from prophet import Prophet

        frame = pd.DataFrame({"ds": series.index, "y": series.to_numpy(dtype=float)})
        self.model = Prophet(**self.params, uncertainty_samples=0)
        self.model.fit(frame)
        self.last = series.index[-1]
        return self

    def predict(self, horizon):
        future = pd.DataFrame({"ds": future_index(self.last, self.freq_alias, horizon)})
        return self.model.predict(future)["yhat"].to_numpy(dtype=float)

    def __getstate__(self):
        from prophet.serialize import model_to_json

        state = dict(self.__dict__)
        state["model"] = model_to_json(self.model) if self.model is not None else None
        return state

    def __setstate__(self, state):
        from prophet.serialize import model_from_json

        _quiet_prophet()
        self.__dict__.update(state)
        if isinstance(self.model, str):
            self.model = model_from_json(self.model)


# --- ML on lags ----------------------------------------------------------------------

def default_lags(ctx: Context) -> tuple[list[int], list[int]]:
    """Lags 1..k plus the season; rolling-mean windows. Bounded so enough rows remain to learn from."""
    room = max(2, (ctx.length - ctx.horizon) // 3)
    short = list(range(1, min(ctx.season or 7, 14, room) + 1))
    extra = [m for m in ((ctx.season, 2 * ctx.season) if ctx.season else ()) if m and m <= room]
    lags = sorted(set(short + extra))
    windows = sorted({w for w in (3, 7, ctx.season or 0) if 2 <= w <= room})
    return lags, windows


_CYCLES = {"second": 60, "minute": 60, "hour": 24, "dayofweek": 7, "month": 12, "weekofyear": 52, "quarter": 4}


def calendar_features(index: pd.DatetimeIndex, names: tuple[str, ...]) -> np.ndarray:
    columns = []
    for name in names:
        values = (index.isocalendar().week.to_numpy(dtype=float) if name == "weekofyear"
                  else np.asarray(getattr(index, name), dtype=float))
        angle = 2 * math.pi * values / _CYCLES[name]
        columns += [np.sin(angle), np.cos(angle)]
    return np.column_stack(columns) if columns else np.empty((len(index), 0))


class LagRegressor(Forecaster):
    """Estimator named by kind (not a function object), so the fitted forecaster pickles cleanly."""

    def __init__(self, kind: str, params: dict, seed: int, n_jobs: int, lags: list[int], windows: list[int],
                 calendar: tuple[str, ...], freq_alias: str, difference: bool):
        self.kind, self.params, self.seed, self.n_jobs = kind, dict(params), seed, n_jobs
        self.lags, self.windows = list(lags), list(windows)
        self.calendar, self.freq_alias, self.difference = tuple(calendar), freq_alias, difference

    def _row(self, history: np.ndarray) -> list[float]:
        return [history[-lag] for lag in self.lags] + [float(np.mean(history[-w:])) for w in self.windows]

    def fit(self, series):
        y = series.to_numpy(dtype=float)
        start = max(self.lags + self.windows)
        if len(y) - start < 10:
            raise ValueError(f"series too short for lags up to {start}")
        frame = pd.Series(y)
        columns = [frame.shift(lag) for lag in self.lags]
        columns += [frame.shift(1).rolling(w).mean() for w in self.windows]
        X = np.column_stack([c.to_numpy() for c in columns])[start:]
        X = np.hstack([X, calendar_features(series.index[start:], self.calendar)])
        target = y[start:] - y[start - 1:-1] if self.difference else y[start:]
        self.estimator = ESTIMATORS[self.kind](self.params, self.seed, self.n_jobs)
        self.estimator.fit(X, target)
        self.history, self.last = y[-start:].copy(), series.index[-1]
        return self

    def predict(self, horizon):
        history = list(self.history)
        calendar = calendar_features(future_index(self.last, self.freq_alias, horizon), self.calendar)
        out = []
        for step in range(horizon):
            row = np.array(self._row(np.asarray(history)) + list(calendar[step]), dtype=float).reshape(1, -1)
            value = float(self.estimator.predict(row)[0])
            if self.difference:
                value += history[-1]
            out.append(value)
            history.append(value)
        return np.array(out)


# --- algorithm registry --------------------------------------------------------------

@dataclass(frozen=True)
class TsAlgorithm:
    key: str
    label: str
    family: str
    build: Callable[[dict, Context], Forecaster]
    defaults: Callable[[Context], dict]
    space: Callable[[object, Context], dict] | None = None  # Optuna search space (None = nothing to tune)
    needs_season: bool = False
    package: str | None = None
    notes: tuple[str, ...] = field(default=())


def _package_ok(name: str | None) -> bool:
    if name is None:
        return True
    try:
        __import__(name)
        return True
    except Exception:  # noqa: BLE001 - a broken install counts as missing
        return False


def _ets_defaults(ctx):
    return {"trend": "add" if ctx.trend else None, "damped": True, "seasonal": "add" if ctx.season else None}


def _ets_space(trial, ctx):
    params = {"trend": trial.suggest_categorical("trend", [None, "add"]),
              "damped": trial.suggest_categorical("damped", [True, False])}
    params["seasonal"] = trial.suggest_categorical("seasonal", [None, "add"]) if ctx.season else None
    return params


def _sarima_season(ctx) -> int:
    return ctx.season if ctx.season and ctx.season <= 52 else 0


def _sarima_defaults(ctx):
    m = _sarima_season(ctx)
    return {"p": 1, "d": 1, "q": 1, "P": 0, "D": 1 if m else 0, "Q": 1 if m else 0}


def _sarima_space(trial, ctx):
    m = _sarima_season(ctx)
    params = {"p": trial.suggest_int("p", 0, 3), "d": trial.suggest_int("d", 0, 2), "q": trial.suggest_int("q", 0, 3)}
    params.update({"P": trial.suggest_int("P", 0, 1), "D": trial.suggest_int("D", 0, 1),
                   "Q": trial.suggest_int("Q", 0, 1)} if m else {"P": 0, "D": 0, "Q": 0})
    return params


def _sarima_build(params, ctx):
    m = _sarima_season(ctx)
    return SARIMA((params["p"], params["d"], params["q"]),
                  (params["P"], params["D"], params["Q"], m) if m else (0, 0, 0, 0))


def _prophet_defaults(ctx):
    return {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0, "seasonality_mode": "additive"}


def _prophet_space(trial, ctx):
    return {"changepoint_prior_scale": trial.suggest_float("changepoint_prior_scale", 0.001, 0.5, log=True),
            "seasonality_prior_scale": trial.suggest_float("seasonality_prior_scale", 0.01, 10.0, log=True),
            "seasonality_mode": trial.suggest_categorical("seasonality_mode", ["additive", "multiplicative"])}


def _ridge(params, seed, n_jobs):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=params.get("alpha", 1.0)))


def _lightgbm(params, seed, n_jobs):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(random_state=seed, n_jobs=n_jobs, verbose=-1, **params)


def _xgboost(params, seed, n_jobs):
    from xgboost import XGBRegressor
    return XGBRegressor(random_state=seed, n_jobs=n_jobs, tree_method="hist", **params)


ESTIMATORS = {"ridge": _ridge, "lightgbm": _lightgbm, "xgboost": _xgboost}


def _lag_build(kind: str):
    def build(params, ctx):
        lags, windows = default_lags(ctx)
        model_params = {k: v for k, v in params.items() if k != "difference"}
        return LagRegressor(kind, model_params, ctx.seed, ctx.n_jobs, lags, windows, ctx.calendar, ctx.freq_alias,
                            bool(params.get("difference", ctx.trend)))
    return build


def _diff(trial, ctx):
    return trial.suggest_categorical("difference", [True, False])


ALGORITHMS: dict[str, TsAlgorithm] = {a.key: a for a in (
    TsAlgorithm("ts_naive", "Naive (last value)", "baseline", lambda p, c: Naive(), lambda c: {}),
    TsAlgorithm("ts_seasonal_naive", "Seasonal Naive", "baseline", lambda p, c: SeasonalNaive(c.season),
                lambda c: {}, needs_season=True),
    TsAlgorithm("ts_ets", "ETS (Holt-Winters)", "statistical",
                lambda p, c: ETS(p.get("trend"), p.get("damped", True), p.get("seasonal"), c.season),
                _ets_defaults, _ets_space),
    TsAlgorithm("ts_sarima", "SARIMA", "statistical", _sarima_build, _sarima_defaults, _sarima_space),
    TsAlgorithm("ts_prophet", "Prophet", "statistical",
                lambda p, c: ProphetModel(c.freq_alias, **p), _prophet_defaults, _prophet_space, package="prophet"),
    TsAlgorithm("ts_ridge_lags", "Ridge on lags", "linear", _lag_build("ridge"),
                lambda c: {"alpha": 1.0, "difference": c.trend},
                lambda t, c: {"alpha": t.suggest_float("alpha", 1e-3, 100, log=True), "difference": _diff(t, c)}),
    TsAlgorithm("ts_lightgbm_lags", "LightGBM on lags", "boosting", _lag_build("lightgbm"),
                lambda c: {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 10,
                           "difference": c.trend},
                lambda t, c: {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                              "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                              "num_leaves": t.suggest_int("num_leaves", 8, 64, log=True),
                              "min_child_samples": t.suggest_int("min_child_samples", 5, 50),
                              "difference": _diff(t, c)}, package="lightgbm"),
    TsAlgorithm("ts_xgboost_lags", "XGBoost on lags", "boosting", _lag_build("xgboost"),
                lambda c: {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "difference": c.trend},
                lambda t, c: {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                              "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                              "max_depth": t.suggest_int("max_depth", 2, 8),
                              "subsample": t.suggest_float("subsample", 0.6, 1.0),
                              "difference": _diff(t, c)}, package="xgboost"),
)}


def available(key: str) -> bool:
    return _package_ok(ALGORITHMS[key].package)


def build(key: str, params: dict, ctx: Context) -> Forecaster:
    algo = ALGORITHMS[key]
    merged = {**algo.defaults(ctx), **(params or {})}
    return algo.build(merged, ctx)
