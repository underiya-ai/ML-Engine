"""Label and family of any algorithm key: tabular, forecasting, anomaly, text or graph (leaderboards, registry)."""

from app.ml.anomaly.models import ALGORITHMS as ANOMALY
from app.ml.graph.models import ALGORITHMS as GRAPH
from app.ml.models import ALGORITHMS as TABULAR
from app.ml.nlp.models import ALGORITHMS as TEXT
from app.ml.timeseries.models import ALGORITHMS as FORECASTING


TOPICS_KEY = "nlp_topics_kmeans"
EXTRA = {TOPICS_KEY: ("Topics (K-Means)", "clustering")}


def describe(key: str) -> tuple[str, str | None]:
    if key in EXTRA:
        return EXTRA[key]
    algo = TABULAR.get(key) or FORECASTING.get(key) or ANOMALY.get(key) or TEXT.get(key) or GRAPH.get(key)
    return (algo.label, algo.family) if algo else (key, None)
