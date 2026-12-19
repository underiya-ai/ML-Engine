"""
Time-Series Analysis (rules): frequency, missing timestamps, trend, seasonality,
stationarity and outliers of the series the human chose at the review.
"""

from app.agents.base import AgentSpec
from app.agents.schemas import TsAnalysisSummary
from app.agents.timeseries import context
from app.ml.timeseries import analysis, series as ts


def analyze(state) -> dict:
    raw, notes = context.load_raw(state)
    freq = ts.infer_frequency(raw.index)
    regular = ts.regularize(raw, freq)
    result = analysis.analyse(raw, regular, freq)
    result["notes"] = notes
    return result


def _findings(e: dict) -> list[str]:
    out = [f"{e['points']} {e['frequency']} points from {e['start'][:10]} to {e['end'][:10]}"]
    if e["missing_timestamps"]:
        out.append(f"{e['missing_timestamps']} missing timestamp(s) on the regular timeline")
    if e["missing_values"] > e["missing_timestamps"]:
        out.append(f"{e['missing_values'] - e['missing_timestamps']} timestamp(s) without a value")
    season = e["seasonality"]
    if season["period"]:
        out.append(f"seasonal pattern every {season['period']} steps (strength {season['strength']})"
                   + (f"; also every {', '.join(map(str, season['also']))} steps" if season.get("also") else ""))
    else:
        out.append("no clear seasonal pattern")
    if e["trend"]["direction"] != "flat":
        out.append(f"trend goes {e['trend']['direction']} (strength {e['trend']['strength']})")
    stat = e["stationarity"]
    if stat.get("stationary") is False:
        out.append(f"not stationary (ADF p={stat['adf_p']}, KPSS p={stat['kpss_p']}); models handle this by "
                   "differencing or a trend term")
    if e["outliers"]["count"]:
        out.append(f"{e['outliers']['count']} unusual value(s) compared with their neighbours")
    return out + list(e.get("notes") or [])


def fallback(state, e: dict) -> TsAnalysisSummary:
    return TsAnalysisSummary(frequency=e["frequency"], points=e["points"], missing_timestamps=e["missing_timestamps"],
                             season_period=e["seasonality"]["period"], trend=e["trend"]["direction"],
                             stationary=e["stationarity"].get("stationary"), outliers=e["outliers"]["count"],
                             findings=_findings(e))


def validate(state, e: dict, out: TsAnalysisSummary):
    if e["points"] < context.MIN_POINTS:
        raise ValueError(f"The series has {e['points']} points; forecasting needs at least {context.MIN_POINTS}")
    return out, []


SPEC = AgentSpec(name="ts_analysis", version=1, output_model=TsAnalysisSummary, analyze=analyze, fallback=fallback,
                 validate=validate)
