"""Label and family of any algorithm key, tabular or forecasting (for leaderboards and the registry)."""

from app.ml.models import ALGORITHMS as TABULAR
from app.ml.timeseries.models import ALGORITHMS as FORECASTING


def describe(key: str) -> tuple[str, str | None]:
    algo = TABULAR.get(key) or FORECASTING.get(key)
    return (algo.label, algo.family) if algo else (key, None)
