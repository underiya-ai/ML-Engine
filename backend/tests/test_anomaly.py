"""
Phase 7b: Anomaly Detection Lead Agent.

Unit tests of the scores, thresholds, reasons and detectors, then the API end to end: goal
"anomaly" -> review -> preparation -> training -> threshold -> scored version -> registry ->
/predict on new rows.
"""

import io
import pickle

import numpy as np
import pandas as pd
import pytest

from app.ml import inference
from app.ml.anomaly import explain, models as ad_models, prep as ad_prep, scores, train as ad_train

PLANTED = 12


def _frame(rows=600, seed=0, label=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "txn_id": np.arange(1, rows + 1),
        "amount": rng.lognormal(3, 0.4, rows).round(2),
        "items": rng.integers(1, 6, rows),
        "channel": rng.choice(["web", "app", "store"], rows, p=[0.5, 0.4, 0.1]),
    })
    planted = rng.choice(rows, PLANTED, replace=False)
    frame.loc[planted, "amount"] = (frame.loc[planted, "amount"] * 25).round(2)
    frame.loc[planted, "items"] = 40
    if label:
        frame["is_fraud"] = 0
        frame.loc[planted, "is_fraud"] = 1
    frame.attrs["planted"] = sorted(int(i) for i in planted)
    return frame


def _csv(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False)


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


# --- units ----------------------------------------------------------------------------

def test_percentile_and_thresholds_follow_the_real_distribution():
    rng = np.random.default_rng(1)
    raw = np.concatenate([rng.normal(0, 1, 990), rng.normal(9, 0.5, 10)])
    qs = scores.quantiles(raw)
    level = scores.percentile(np.array([raw.min() - 1, np.median(raw), raw.max() + 1]), qs)
    assert level[0] == 0 and level[1] == pytest.approx(0.5, abs=0.01) and level[2] == 1
    suggestion = scores.suggest(raw, 0.01)
    assert suggestion["suggested"]["rule"] == "gap" and suggestion["suggested"]["share"] == pytest.approx(0.01)
    assert scores.share_for_threshold(raw, scores.threshold_for_share(raw, 0.05)) == pytest.approx(0.05, abs=0.002)


def test_label_metrics_and_stability():
    y = np.array([0] * 95 + [1] * 5)
    perfect = np.arange(100, dtype=float)
    m = scores.label_metrics(y, perfect)
    assert m["pr_auc"] == 1 and m["roc_auc"] == 1 and m["precision_at_k"] == 1
    assert scores.label_metrics(np.zeros(10, int), perfect[:10])["pr_auc"] is None  # no positives: no number
    mean, std = scores.stability([perfect, perfect + 1, perfect * 2])
    assert mean == pytest.approx(1) and std == pytest.approx(0)
    agree = scores.consensus({"a": perfect, "b": perfect, "d": perfect, "c": -perfect})
    assert agree["a"] > 0 > agree["c"]


def test_reasons_name_the_unusual_values():
    frame = _frame(label=False)
    X = ad_prep.coerce(frame, ["amount", "items"], ["channel"])
    base = explain.baseline(X, ["amount", "items"], ["channel"])
    row = X.iloc[frame.attrs["planted"][0]]
    texts = " ".join(r["text"] for r in explain.reasons(row, base))
    assert "amount" in texts and "unusually high" in texts
    assert explain.reasons(X.iloc[[i for i in range(len(X)) if i not in frame.attrs["planted"]][0]], base) == [] \
        or all(r["strength"] >= explain.MIN_STRENGTH for r in explain.reasons(X.iloc[0], base))


@pytest.mark.parametrize("key", list(ad_models.ALGORITHMS))
def test_every_detector_ranks_planted_rows_high_and_pickles(key):
    frame = _frame(label=False)
    X = ad_prep.coerce(frame, ["amount", "items"], ["channel"])
    data = ad_train.make_data(X, ["amount", "items"], ["channel"], ad_prep.PrepPlan(log_columns=["amount"]), 3, 1)
    detector = ad_train.fit(data, key, {}, data.fit_rows)
    raw = detector.fit_scores()
    top = set(np.argsort(-raw)[:PLANTED * 2].tolist())
    assert len(top & set(frame.attrs["planted"])) >= PLANTED * 0.75, key  # higher = more unusual, every library
    again = pickle.loads(pickle.dumps(detector))
    assert np.allclose(again.raw_scores(X.iloc[:20]), detector.raw_scores(X.iloc[:20]))


def test_label_rows_are_split_before_anything_is_fit():
    frame = _frame()
    X = ad_prep.coerce(frame, ["amount", "items"], ["channel"])
    data = ad_train.make_data(X, ["amount", "items"], ["channel"], ad_prep.PrepPlan(), 3, 1,
                              y=frame["is_fraud"].to_numpy())
    assert set(data.tune_rows).isdisjoint(data.holdout_rows)
    assert data.y[data.holdout_rows].sum() >= 3 and "is_fraud" not in data.X.columns


# --- API end to end -------------------------------------------------------------------

def _start(client, user, csv, **body):
    dataset_id = user.upload(csv, name="transactions.csv").json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, **body}, headers=user.headers())
    assert response.status_code in (200, 201), response.text
    return dataset_id, response.json()


def _decide(client, user, snap, expect=200, **body):
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", **body}, headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


FAST = ["ad_isolation_forest", "ad_ecod", "ad_hbos"]


def _until_threshold(client, user, frame, review=None):
    dataset_id, snap = _start(client, user, _csv(frame), modality="anomaly")
    assert snap["modality"] == "anomaly" and snap["current_step"] == "approve_anomaly_review", snap.get("error")
    snap = _decide(client, user, snap, plan=review or {})
    assert snap["current_step"] == "approve_anomaly_prep", snap.get("error")
    snap = _decide(client, user, snap)
    assert snap["current_step"] == "approve_anomaly_training", snap.get("error")
    snap = _decide(client, user, snap, plan={"models": FAST, "budget_minutes": 1})
    assert snap["current_step"] == "approve_anomaly_threshold", snap.get("error")
    return dataset_id, snap


def test_anomaly_end_to_end_with_a_label(client, register):
    alice = register()
    frame = _frame()
    dataset_id, snap = _start(client, alice, _csv(frame))
    assert snap["modality"] == "tabular" and "anomaly" in snap["routing"]["suggestions"]  # only a suggestion

    dataset_id, snap = _start(client, alice, _csv(frame), modality="anomaly")
    review = snap["interrupt"]
    assert review["kind"] == "anomaly_review"
    assert review["proposed"]["label_column"] == "is_fraud" and "is_fraud" not in review["proposed"]["features"]
    assert "txn_id" in review["excluded"] and set(review["proposed"]["features"]) == {"amount", "items", "channel"}
    assert review["proposed"]["expected_share"] == pytest.approx(PLANTED / len(frame), abs=0.002)

    snap = _decide(client, alice, snap)
    prep = snap["interrupt"]
    assert prep["kind"] == "anomaly_prep_plan" and "amount" in prep["log_options"]
    snap = _decide(client, alice, snap, plan={"log_columns": ["amount"]})

    plan = snap["interrupt"]
    options = {m["algorithm"]: m for m in plan["model_options"]}
    assert plan["metric"] == "pr_auc" and plan["labelled"] and set(plan["metrics"]) == set(scores.LABEL_METRICS)
    assert options["ad_isolation_forest"]["selected"]
    snap = _decide(client, alice, snap, plan={"models": FAST, "budget_minutes": 1})

    gate = snap["interrupt"]
    assert gate["kind"] == "anomaly_threshold" and gate["labelled"]
    assert len(gate["histogram"]["counts"]) == scores.HISTOGRAM_BINS and gate["share_table"][0]["positives"] == PLANTED
    done = _decide(client, alice, snap, plan={"share": 0.02})
    assert done["status"] == "completed", done["error"]

    report = done["report"]
    evaluation = report["evaluation"]
    assert report["problem_type"] == "anomaly_detection" and not evaluation["lower_is_better"]
    board = evaluation["leaderboard"]
    assert {r["algorithm"] for r in board} <= set(FAST) and board[0]["cv_mean"] >= board[-1]["cv_mean"]
    assert board[0]["holdout"]["pr_auc"] > 0.5 and "holdout_recall" in board[0]["holdout"]
    anomaly = evaluation["anomaly"]
    assert anomaly["flagged"] == 12 and anomaly["share"] == 0.02  # 2% of 600
    assert anomaly["label_summary"]["caught"] >= 9 and anomaly["top_rows"][0]["reasons"]
    assert report["recommendation"]["algorithm"] in {r["algorithm"] for r in board}

    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in versions][-1] == "anomaly_scored" and len(versions) == 2  # the original is kept
    scored = client.get(f"/api/v1/datasets/{dataset_id}/versions/{versions[-1]['version']}/download",
                        headers=alice.headers())
    assert scored.status_code == 200, scored.text
    table = pd.read_csv(io.StringIO(scored.text))
    assert {"anomaly_score", "is_anomaly", "is_fraud"} <= set(table.columns) and table["is_anomaly"].sum() == 12


def test_without_a_label_no_accuracy_is_shown(client, register):
    alice = register()
    _, snap = _until_threshold(client, alice, _frame(label=False))
    assert not snap["interrupt"]["labelled"]
    done = _decide(client, alice, snap)
    assert done["status"] == "completed", done["error"]
    evaluation = done["report"]["evaluation"]
    assert evaluation["metric"] == "stability" and not evaluation["labelled"]
    for row in evaluation["leaderboard"]:
        assert not set(row["holdout"]) & {"pr_auc", "roc_auc", "precision_at_k", "accuracy"}
        assert "consensus" in row["holdout"]
    caught = {r["row"] - 1 for r in evaluation["anomaly"]["top_rows"][:PLANTED * 2]}
    assert len(caught & set(_frame(label=False).attrs["planted"])) >= PLANTED * 0.75

    # a new run on the scored version must not learn from the earlier run's output
    dataset_id = done["dataset_id"]
    again = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, "modality": "anomaly"},
                        headers=alice.headers()).json()
    review = again["interrupt"]
    assert {"anomaly_score", "is_anomaly"} <= set(review["excluded"])
    assert not {"anomaly_score", "is_anomaly"} & set(review["proposed"]["features"])


def test_label_can_never_be_a_feature(client, register):
    alice = register()
    _, snap = _start(client, alice, _csv(_frame()), modality="anomaly")
    error = _decide(client, alice, snap, expect=400, plan={"features": ["amount", "is_fraud"], "label_column": "is_fraud"})
    assert any(d["column"] == "is_fraud" for d in error["error"]["details"]), error
    error = _decide(client, alice, snap, expect=400, plan={"features": ["txn_id"]})
    assert any(d["column"] == "txn_id" for d in error["error"]["details"])
    error = _decide(client, alice, snap, expect=400, plan={"expected_share": 0.5})
    assert any(d["column"] == "expected_share" for d in error["error"]["details"])


def test_registered_detector_scores_new_rows(client, register, tmp_path):
    alice = register()
    _, snap = _until_threshold(client, alice, _frame(label=False))
    done = _decide(client, alice, snap, plan={"share": 0.05})
    best = done["report"]["evaluation"]["best"]
    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": best, "name": "txn-watch"},
                          headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    assert created.json()["model"]["problem_type"] == "anomaly_detection"

    records = [{"amount": 20.5, "items": 2, "channel": "web"}, {"amount": 9000, "items": 40, "channel": "web"}]
    response = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": records},
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    normal, odd = response.json()["predictions"]
    assert odd["is_anomaly"] and not normal["is_anomaly"] and odd["anomaly_score"] > normal["anomaly_score"]
    assert any("amount" in r for r in odd["reasons"])
    card = client.get(f"/api/v1/models/{model_id}/versions/1/card", headers=alice.headers()).json()
    assert card["anomaly"]["share"] == 0.05 and "anomaly_score" in card["usage"]["api"]

    batch = client.post(f"/api/v1/models/{model_id}/predict-file?version=1",
                        files={"file": ("new.csv", pd.DataFrame(records).to_csv(index=False), "text/csv")},
                        headers=alice.headers())
    assert batch.status_code == 200, batch.text
    out = pd.read_csv(io.StringIO(batch.text))
    assert list(out["is_anomaly"]) == [False, True]

    from tests.test_model_export import same_answer_outside  # Download for notebook

    assert [r["is_anomaly"] for r in same_answer_outside(client, alice, model_id, records, tmp_path)] == [False, True]


def test_reject_at_threshold_cancels(client, register):
    alice = register()
    _, snap = _until_threshold(client, alice, _frame(label=False))
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "reject", "comment": "too many"}, headers=alice.headers())
    assert response.status_code == 200 and response.json()["workflow"]["status"] == "cancelled"
