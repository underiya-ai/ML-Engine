"""Label and family of any algorithm key, tabular, forecasting or anomaly (for leaderboards and the registry)."""

from app.ml.anomaly.models import ALGORITHMS as ANOMALY
from app.ml.models import ALGORITHMS as TABULAR
from app.ml.timeseries.models import ALGORITHMS as FORECASTING


def describe(key: str) -> tuple[str, str | None]:
    algo = TABULAR.get(key) or FORECASTING.get(key) or ANOMALY.get(key)
    return (algo.label, algo.family) if algo else (key, None)
