"""
Anomaly training, threshold and evaluation nodes (deterministic; run in the worker).

Training: every approved detector, scored with the label (folds on the tuning rows) or by
stability (no label); Optuna only with a label. Live leaderboard rows as in Phase 5.

Threshold: the best detector scores every row; the suggestion comes from that real
distribution and the human approves the share at the next gate.

Evaluation: per detector, (1) with a label: fit on the tuning rows, metrics on the holdout
rows; (2) fit on the training sample, score every row, threshold at the approved share,
saved bundle. The best one also writes the new dataset version with a score per row.
"""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.agents.anomaly import context
from app.agents.base import step_run
from app.agents.tabular import training as shared
from app.core.config import get_settings
from app.core.json_utils import to_jsonable
from app.jobs import events, signals
from app.ml.anomaly import bundle as ad_bundle, explain, models as ad_models, scores, train as ad_train
from app.ml import fit_check
from app.ml.train import Result
from app.services.storage import get_storage
from app.services.tabular_io import write_table


TOP_ROWS = 50


def anomaly_training(state) -> dict:
    plan = context.training_plan(state)
    metric = plan["metric"]
    with step_run("anomaly_training", state) as step:
        data = context.data(state)
        for note in data.notes:
            events.emit_for(state, note, step="anomaly_training")
        if metric in scores.LABEL_METRICS and not data.labelled:
            metric = "stability"  # the label turned out too thin (see the note above)
        earlier = {c.algorithm: c for c in shared.candidates(state) if c.status in shared.FINISHED}
        spent = sum(c.fit_seconds or 0 for c in earlier.values())
        todo = [m for m in plan["models"] if m not in earlier]
        for algorithm in todo:
            shared._upsert(state, algorithm, status="pending", metric=metric, reason=None)
        if earlier:
            events.emit_for(state, f"Continuing training: {len(earlier)} model(s) already finished are kept",
                            step="anomaly_training")

        def on_result(result: Result) -> None:
            shared._upsert(state, result.algorithm,
                           status="training" if result.status == "pending" else result.status,
                           reason=result.reason, metric=metric, cv_mean=result.best, cv_std=result.best_std,
                           baseline_score=result.baseline, params=result.params, trials=result.trials,
                           fit_seconds=round(result.seconds, 2))

        budget = max(plan["budget_minutes"] * 60 - spent, 5)
        cap = get_settings().training_budget_cap_seconds
        if cap:
            budget = min(budget, cap)
        trainer = ad_train.AdTrainer(
            data, ad_train.AdPlan(todo, metric, budget, plan.get("hyperparams") or {}),
            on_event=lambda message, level="info", data=None: events.emit_for(
                state, message, step="anomaly_training", level=level, data=data),
            on_result=on_result, should_stop=lambda: signals.stop_reason(state.workflow_id))
        results = trainer.run() if todo else {}

        rows = shared.candidates(state)
        summary = {"metric": metric, "problem_type": "anomaly_detection", "budget_minutes": plan["budget_minutes"],
                   "labelled": data.labelled, "trained": sorted(c.algorithm for c in rows if c.status == "trained"),
                   "failed": sorted(c.algorithm for c in rows if c.status == "failed"),
                   "stopped": sorted(c.algorithm for c in rows if c.status == "stopped"),
                   "trials": sum(c.trials or 0 for c in rows), "rows_train": len(data.fit_rows),
                   "rows_test": len(data.holdout_rows) if data.holdout_rows is not None else 0,
                   "kept_from_earlier_attempt": sorted(earlier), "ran_now": sorted(results), "notes": data.notes}
        if not summary["trained"]:
            raise RuntimeError("No detector could be trained: " + "; ".join(
                f"{c.algorithm}: {c.reason}" for c in rows if c.reason))
        step.output = summary
    return {"training": to_jsonable(summary)}


def anomaly_threshold(state) -> dict:
    """Rules: score every row with the best detector and suggest where 'unusual' starts."""
    with step_run("anomaly_threshold", state) as step:
        data = context.data(state)
        best = context.best_trained(state, shared.candidates(state))[0]
        detector = ad_train.fit(data, best.algorithm, best.params or {}, data.fit_rows)
        raw = context.all_scores(detector, data)
        expected = float(context.choice(state)["expected_share"])
        suggestion = scores.suggest(raw, expected)
        table = scores.share_table(raw)
        if data.y is not None:
            for row in table:
                row.update({k: v for k, v in scores.at_threshold(data.y, raw, row["threshold"]).items()
                            if k in ("caught", "positives")})
        out = {"algorithm": best.algorithm, "label": ad_models.ALGORITHMS[best.algorithm].label,
               "rows": len(raw), "expected_share": expected, "suggested": suggestion["suggested"],
               "options": suggestion["options"], "histogram": scores.histogram(raw), "share_table": table,
               "labelled": data.y is not None}
        step.output = {k: v for k, v in out.items() if k not in ("histogram", "share_table")}
    return {"agents": {"anomaly_threshold": {"source": "rules", "output": to_jsonable(out)}}}


def anomaly_evaluation(state) -> dict:
    plan = context.training_plan(state)
    share = context.threshold_share(state)
    with step_run("anomaly_evaluation", state) as step:
        frame = context.load_frame(state)
        data = context.data(state, frame)
        metric = (state.training or {}).get("metric") or plan["metric"]
        review = context.choice(state)
        label = {"column": review.get("label_column"), "positive_value": review.get("positive_value")} \
            if data.labelled else None
        model_dir = Path(state.output_dir) / "models"
        root = Path(get_storage().path("")).resolve()
        trained = context.best_trained(state, shared.candidates(state))
        all_raw, reports, tracked, leaderboard, fits = {}, {}, [], [], {}

        for rank, candidate in enumerate(trained, start=1):
            signals.check(state.workflow_id)
            params = candidate.params or {}
            report = {}
            fit = NO_LABEL_FIT
            if data.labelled:  # fit without the label on the tuning rows, judge on rows tuning never saw
                tuned = ad_train.fit(data, candidate.algorithm, params, data.tune_rows)
                cut = scores.threshold_for_share(tuned.fit_scores(), share)
                held = ad_train.score_rows(tuned, data, data.holdout_rows)
                y_held = data.y[data.holdout_rows]
                report = {**{k: v for k, v in scores.label_metrics(y_held, held).items() if k in scores.LABEL_METRICS},
                          **{f"holdout_{k}": v for k, v in scores.at_threshold(y_held, held, cut).items()}}
                fit = _fit(tuned, data, metric, candidate, report)
            detector = ad_train.fit(data, candidate.algorithm, params, data.fit_rows)
            fit_scores = detector.fit_scores()
            raw = context.all_scores(detector, data)
            threshold = scores.threshold_for_share(raw, share)
            all_raw[candidate.algorithm] = raw
            report.update({"flagged": int((raw >= threshold).sum()), "flagged_share": round(float((raw >= threshold).mean()), 6)})
            reports[candidate.algorithm] = (report, threshold)
            path = ad_bundle.save(detector, X_fit=data.X.iloc[data.fit_rows], numeric=data.numeric,
                                  categorical=data.categorical, fit_scores=fit_scores, threshold=threshold,
                                  share=share, metric=metric, label=label, directory=model_dir)
            label_text = ad_models.ALGORITHMS[candidate.algorithm].label
            tracked.append({"algorithm": candidate.algorithm, "label": label_text, "params": params,
                            "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "test_metrics": report,
                            "path": path})
            shared._upsert(state, candidate.algorithm, rank=rank,
                           artifact_key=Path(path).resolve().relative_to(root).as_posix(),
                           details={"threshold": threshold, "share": share, "fit": fit},
                           finished_at=datetime.now(timezone.utc))
            fits[candidate.algorithm] = fit
            events.emit_for(state, f"{label_text}: {report['flagged']:,} row(s) flagged"
                                   + (f", holdout {metric} {report.get(metric)}" if data.labelled else ""),
                            step="anomaly_evaluation")

        agreement = scores.consensus(all_raw)
        for rank, candidate in enumerate(trained, start=1):
            report, _ = reports[candidate.algorithm]
            if agreement:
                report["consensus"] = agreement[candidate.algorithm]
            shared._upsert(state, candidate.algorithm, test_metrics=report)
            leaderboard.append({"rank": rank, "algorithm": candidate.algorithm,
                                "label": ad_models.ALGORITHMS[candidate.algorithm].label,
                                "family": ad_models.ALGORITHMS[candidate.algorithm].family,
                                "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "trials": candidate.trials,
                                "fit_seconds": candidate.fit_seconds,
                                "holdout": {k: v for k, v in report.items() if isinstance(v, (int, float))},
                                "fit": {k: fits[candidate.algorithm].get(k) for k in ("verdict", "severity")}})
        _track(state, data, metric, tracked)

        best = trained[0].algorithm if trained else None
        anomaly, artifacts = None, {}
        if best:
            raw = all_raw[best]
            _, threshold = reports[best]
            anomaly, artifacts = _scored_version(state, frame, data, raw, threshold, share, best)
        summary = {"metric": metric, "lower_is_better": False, "problem_type": "anomaly_detection",
                   "leaderboard": leaderboard, "best": best, "importance": [], "notes": data.notes,
                   "excluded_columns": {}, "new_features": [], "classes": None, "labelled": data.labelled,
                   "anomaly": anomaly}
        step.output = {k: v for k, v in summary.items() if k != "anomaly"}
    return {"evaluation": to_jsonable(summary), "artifacts": to_jsonable(artifacts)}


NO_LABEL_FIT = {"verdict": "not_measurable", "severity": None, "fix": None,
                "message": "Without a label column, over- or underfitting cannot be measured: the platform checks "
                           "how stable each detector is instead. Add a yes/no label column to check the fit."}


def _fit(tuned, data, metric: str, candidate, report: dict) -> dict:
    """Labelled data: the label score on the tuning rows (fitted there) vs cross-validation vs a random guess."""
    if metric not in scores.LABEL_METRICS:
        return NO_LABEL_FIT
    y_tune = data.y[data.tune_rows]
    seen = scores.label_metrics(y_tune, ad_train.score_rows(tuned, data, data.tune_rows)).get(metric)
    share = float(np.mean(y_tune)) if len(y_tune) else None
    guess = 0.5 if metric == "roc_auc" else share  # a random ranking: AUC 0.5, PR-AUC / precision = the share
    return fit_check.diagnose(metric, seen, candidate.cv_mean, guess, candidate.cv_std, test=report.get(metric))


def _scored_version(state, frame, data, raw, threshold, share, best):
    """The new dataset version: every original column + anomaly_score (0-1) + is_anomaly."""
    fit_raw = raw[data.fit_rows]
    level = scores.percentile(raw, scores.quantiles(fit_raw))
    flagged = raw >= threshold
    out = frame.copy()
    out["anomaly_score"] = np.round(level, 4)
    out["is_anomaly"] = flagged
    path = write_table(out, Path(state.output_dir), context.SCORED_STAGE)
    base = explain.baseline(data.X.iloc[data.fit_rows], data.numeric, data.categorical)
    order = np.argsort(-raw, kind="stable")[:TOP_ROWS]
    shown = [*data.numeric, *data.categorical]
    review = context.choice(state)
    top = []
    for i in order:
        row = {"row": int(i) + 1, "anomaly_score": round(float(level[i]), 4), "is_anomaly": bool(flagged[i]),
               "reasons": [r["text"] for r in explain.reasons(data.X.iloc[i], base)],
               "values": {c: _plain(frame[c].iloc[i]) for c in shown}}
        if data.y is not None:
            row["label"] = _plain(frame[review["label_column"]].iloc[i])
        top.append(row)
    label_summary = scores.at_threshold(data.y, raw, threshold) if data.y is not None else None
    report = {"rows": len(out), "flagged": int(flagged.sum()), "share": share, "algorithm": best,
              "columns_added": ["anomaly_score", "is_anomaly"]}
    anomaly = {"algorithm": best, "rows": len(out), "flagged": int(flagged.sum()), "share": share,
               "threshold": round(float(threshold), 6), "histogram": scores.histogram(raw), "top_rows": top,
               "columns": shown, "label_column": review.get("label_column") if data.y is not None else None,
               "label_summary": label_summary}
    return anomaly, {context.SCORED_STAGE: {"path": str(path), "report": report}}


def _plain(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (int, float, str, bool)) else str(value)


def _track(state, data, metric: str, models: list[dict]) -> None:
    """MLflow is best effort, exactly like tabular training."""
    if not models:
        return
    shape = SimpleNamespace(problem_type="anomaly_detection", target=None,
                            X_train=data.X.iloc[data.fit_rows],
                            X_test=data.X.iloc[data.holdout_rows] if data.holdout_rows is not None else data.X.iloc[:0])
    shared._track(state, shape, metric, models)
