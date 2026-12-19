"""
Phase 7a: Time-Series Lead Agent. Units (frequency, gaps, backtest windows, metrics,
intervals, picklable forecasters) and the API end to end: routing, review, cleaning version,
training, holdout forecast, registry and /forecast.
"""

import io

import joblib
import numpy as np
import pandas as pd
import pytest

from app.ml import inference
from app.ml.timeseries import backtest, models as ts_models, series as ts


def _daily_csv(days=200, drop=(40, 41, 90), seed=0, stores=None) -> str:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rows = []
    for store in (stores or [None]):
        shift = 0 if store in (None, "A") else 50
        values = 100 + shift + 0.3 * np.arange(days) + 12 * np.sin(2 * np.pi * np.arange(days) / 7) \
            + rng.normal(0, 2, days)
        for i, (d, v) in enumerate(zip(dates, values)):
            if i in drop:
                continue
            row = {"Date": d.strftime("%Y-%m-%d"), "Sales": round(float(v), 2), "Promo": int(i % 5 == 0)}
            if store:
                row["Store"] = store
            rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False)


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


# --- units ---------------------------------------------------------------------------

@pytest.mark.parametrize("dates,name,alias", [
    (pd.date_range("2020-01-01", periods=40, freq="D"), "daily", "D"),
    (pd.date_range("2020-01-06", periods=40, freq="W-MON"), "weekly", "W-MON"),
    (pd.date_range("2020-01-31", periods=40, freq="ME"), "monthly", "ME"),
    (pd.date_range("2020-02-01", periods=40, freq="QS-FEB"), "quarterly", "QS-FEB"),
    (pd.date_range("2020-01-01", periods=40, freq="h"), "hourly", "h"),
])
def test_frequency_is_found_and_the_grid_matches(dates, name, alias):
    freq = ts.infer_frequency(dates.delete([5, 6]))  # gaps do not confuse it
    assert (freq.name, freq.alias) == (name, alias)
    regular = ts.regularize(pd.Series(1.0, index=dates.delete([5, 6])), freq)
    assert len(regular) == len(dates) and int(regular.isna().sum()) == 2


def test_gaps_are_filled_by_the_chosen_method():
    s = pd.Series([1.0, np.nan, 3.0, np.nan], index=pd.date_range("2020-01-01", periods=4, freq="D"))
    assert ts.fill_gaps(s, "linear").tolist() == [1.0, 2.0, 3.0, 3.0]
    assert ts.fill_gaps(s, "ffill").tolist() == [1.0, 1.0, 3.0, 3.0]
    assert ts.fill_gaps(s, "zero").tolist() == [1.0, 0.0, 3.0, 0.0]


def test_backtest_windows_never_train_on_the_future():
    splits = backtest.windows(length=100, horizon=7, count=3, min_train=20)
    assert splits == [(79, 86), (86, 93), (93, 100)]
    assert all(train_end + 7 == test_end for train_end, test_end in splits)
    assert backtest.windows(length=30, horizon=7, count=3, min_train=25) == []


def test_metrics_and_interval_widths():
    train = np.array([1.0, 2, 3, 4, 5])
    assert backtest.mase_scale(train, None) == 1.0
    assert backtest.errors("mase", np.array([6.0, 7]), np.array([6.5, 7.5]), 1.0) == 0.5
    assert backtest.errors("smape", np.array([0.0]), np.array([0.0]), None) == 0.0
    widths = backtest.interval_widths(np.array([[1.0, 3, 2], [2, 1, 5]]), 3)
    assert all(a <= b for a, b in zip(widths["80"], widths["80"][1:]))
    assert all(a <= b for a, b in zip(widths["80"], widths["95"]))
    assert backtest.extend_widths([1.0, 2.0], 4)[2] > 2.0


@pytest.mark.parametrize("key", list(ts_models.ALGORITHMS))
def test_every_forecaster_fits_predicts_and_pickles(key):
    index = pd.date_range("2025-01-01", periods=120, freq="D")
    y = pd.Series(50 + 10 * np.sin(2 * np.pi * np.arange(120) / 7) + 0.1 * np.arange(120), index=index)
    ctx = ts_models.Context("D", 7, ("dayofweek",), True, 1, 1, 120, 7)
    model = ts_models.build(key, {}, ctx).fit(y)
    first = model.predict(7)
    copy = joblib.load(io.BytesIO(_dump(model)))
    assert first.shape == (7,) and np.all(np.isfinite(first))
    assert np.allclose(copy.predict(7), first)


def _dump(obj) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getvalue()


# --- API end to end -------------------------------------------------------------------

def _start(client, user, csv, **body):
    dataset_id = user.upload(csv, name="sales.csv").json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, **body}, headers=user.headers())
    assert response.status_code in (200, 201), response.text
    return dataset_id, response.json()


def _decide(client, user, snap, expect=200, **body):
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", **body}, headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


def _until_training(client, user, csv=None, review=None):
    dataset_id, snap = _start(client, user, csv or _daily_csv())
    assert snap["modality"] == "time_series" and snap["current_step"] == "approve_ts_review", snap.get("error")
    snap = _decide(client, user, snap, plan=review or {"horizon": 7})
    assert snap["current_step"] == "approve_ts_cleaning", snap.get("error")
    snap = _decide(client, user, snap)
    assert snap["current_step"] == "approve_ts_training", snap.get("error")
    return dataset_id, snap


FAST = ["ts_naive", "ts_seasonal_naive", "ts_ets", "ts_ridge_lags"]


def _trained(client, user):
    dataset_id, snap = _until_training(client, user)
    done = _decide(client, user, snap, plan={"models": FAST, "budget_minutes": 1, "backtest_windows": 2})
    assert done["status"] == "completed", done["error"]
    return dataset_id, done


def test_time_series_end_to_end(client, register):
    alice = register()
    dataset_id, snap = _start(client, alice, _daily_csv())
    review = snap["interrupt"]
    assert review["kind"] == "ts_review" and "tabular" in snap["routing"]["suggestions"]
    assert review["proposed"]["timestamp_column"] == "Date" and review["proposed"]["target_column"] == "Sales"
    assert review["proposed"]["horizon"] == 14 and review["horizon_range"][1] >= 14

    snap = _decide(client, alice, snap, plan={"horizon": 7})
    assert snap["target_column"] == "Sales" and snap["review"]["problem_type"] == "forecasting"
    analysis = snap["agents"]["ts_analysis"]["output"]
    assert analysis["season_period"] == 7 and analysis["missing_timestamps"] == 3 and analysis["trend"] == "up"
    cleaning = snap["interrupt"]
    assert cleaning["kind"] == "ts_cleaning_plan" and cleaning["missing_values"] == 3

    snap = _decide(client, alice, snap, plan={"fill_method": "ffill"})
    stage = snap["stages"]["ts_cleaned"]
    assert stage["points"] == 200 and stage["gaps_filled"] == 3 and stage["fill_method"] == "ffill"
    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in versions][-1] == "ts_cleaned" and len(versions) == 2  # the original is kept

    plan = snap["interrupt"]
    options = {m["algorithm"]: m for m in plan["model_options"]}
    assert plan["kind"] == "ts_training_plan" and plan["metric"] == "mase" and plan["horizon"] == 7
    assert options["ts_naive"]["selected"] and not options["ts_seasonal_naive"]["disabled"]

    done = _decide(client, alice, snap, plan={"models": FAST, "budget_minutes": 1, "backtest_windows": 2})
    assert done["status"] == "completed", done["error"]
    report = done["report"]
    assert report["problem_type"] == "forecasting" and report["evaluation"]["lower_is_better"]
    board = report["evaluation"]["leaderboard"]
    assert {r["algorithm"] for r in board} <= set(FAST) and board[0]["cv_mean"] <= board[-1]["cv_mean"]
    assert board[0]["holdout"]["mase"] is not None
    forecast = report["evaluation"]["forecast"]
    best = forecast["models"][board[0]["algorithm"]]
    assert len(best["holdout"]) == 7 and len(best["future"]) == 7
    assert best["future"][0]["timestamp"].startswith("2025-07-20")  # the day after the last data point
    assert all(r["lower_95"] <= r["lower_80"] <= r["forecast"] <= r["upper_80"] <= r["upper_95"] for r in best["future"])
    assert report["recommendation"]["algorithm"] in {r["algorithm"] for r in board}

    models = client.get(f"/api/v1/workflows/{done['id']}/models", headers=alice.headers()).json()
    assert models[0]["label"] in {"Naive (last value)", "Seasonal Naive", "ETS (Holt-Winters)",
                                            "Ridge on lags"}


def test_registered_forecaster_serves_forecasts(client, register):
    alice = register()
    _, done = _trained(client, alice)
    best = done["report"]["evaluation"]["best"]
    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": best, "name": "daily-sales"},
                          headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    assert created.json()["model"]["problem_type"] == "forecasting"

    response = client.post(f"/api/v1/models/{model_id}/forecast?version=1", json={"horizon": 10},
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["forecast"]) == 10 and body["target"] == "Sales" and body["frequency"] == "daily"
    workflow_future = done["report"]["evaluation"]["forecast"]["models"][best]["future"]
    assert body["forecast"][0]["forecast"] == pytest.approx(workflow_future[0]["forecast"])

    too_far = client.post(f"/api/v1/models/{model_id}/forecast?version=1", json={"horizon": 22}, headers=alice.headers())
    assert too_far.status_code == 400  # at most 3x the trained horizon of 7
    wrong = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": [{"a": 1}]},
                        headers=alice.headers())
    assert wrong.status_code == 400 and wrong.json()["error"]["code"] == "use_forecast"
    card = client.get(f"/api/v1/models/{model_id}/versions/1/card", headers=alice.headers()).json()
    assert card["forecast"]["horizon"] == 7 and "/forecast" in card["usage"]["api"]


def test_review_edits_are_validated(client, register):
    alice = register()
    _, snap = _start(client, alice, _daily_csv())
    for plan, field in (({"horizon": 500}, "horizon"), ({"target_column": "Date"}, "target_column"),
                        ({"timestamp_column": "Sales"}, "timestamp_column"), ({"aggregation": "max"}, "aggregation")):
        error = _decide(client, alice, snap, expect=400, plan=plan)
        assert error["error"]["code"] == "invalid_plan"
        assert any(d["column"] == field for d in error["error"]["details"]), error


def test_several_series_need_a_choice(client, register):
    alice = register()
    _, snap = _start(client, alice, _daily_csv(days=120, drop=(), stores=["A", "B"]))
    review = snap["interrupt"]
    assert [s["column"] for s in review["series_options"]] == ["Store"]
    assert set(review["series_options"][0]["top_values"]) == {"A", "B"}
    assert review["proposed"]["aggregation"] == "sum"
    error = _decide(client, alice, snap, expect=400, plan={"series_column": "Store", "horizon": 7})
    assert any(d["column"] == "series_value" for d in error["error"]["details"])
    snap = _decide(client, alice, snap, plan={"series_column": "Store", "series_value": "B", "horizon": 7})
    evidence = snap["agents"]["ts_analysis"]["evidence"]
    assert evidence["points"] == 120 and evidence["stats"]["min"] > 120  # only store B (shifted by 50)


def test_reject_at_review_cancels(client, register):
    alice = register()
    _, snap = _start(client, alice, _daily_csv())
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "reject", "comment": "wrong file"}, headers=alice.headers())
    assert response.status_code == 200, response.text
    assert response.json()["workflow"]["status"] == "cancelled"


def test_user_can_still_run_a_timeline_as_a_table(client, register):
    alice = register()
    _, snap = _start(client, alice, _daily_csv(), modality="tabular")
    assert snap["modality"] == "tabular" and snap["current_step"] == "human_review"
