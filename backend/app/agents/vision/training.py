"""
Vision training, evaluation and explore nodes (deterministic; run in the worker).

Classification:
    vision_training    the shared Trainer (CV by duplicate group + Optuna) on cached features
    vision_evaluation  final fit per model, hidden-test metrics, confusion matrix, the images a
                       model got wrong, per-class recall, saved bundles; majority-class baseline
Explore (no labels):
    vision_explore         k = 2..12 groups (cosine silhouette), odd images, examples per group
    vision_explore_output  the approved k and outlier share: new version "images_clusters"
"""

import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents import remote_plan
from app.agents.base import step_run
from app.agents.tabular import training as shared
from app.agents.tabular.context import output
from app.agents.vision import context
from app.core.config import get_settings
from app.core.json_utils import to_jsonable
from app.jobs import events, signals
from app.jobs.signals import JobStopped
from app.ml import evaluate as ml_eval, fit_check, metrics as M
from app.ml.data import seed_for
from app.ml.train import Result, TrainingPlan
from app.ml.vision import bundle as vision_bundle, explore as X, features as F, models as vision_models
from app.ml.graph.remote import RemoteContext
from app.ml.vision import remote as VR, train as VT
from app.services.remote_gpu import access as remote_access
from app.services.remote_gpu.provider import get_provider
from app.services.storage import get_storage
from app.services.tabular_io import write_table


FOLDS = 3
MISTAKES = 12


def _events(state, step: str):
    return lambda message, level="info", data=None: events.emit_for(state, message, step=step, level=level,
                                                                     data=data)


def _data(state) -> VT.VisionTrainingData:
    frame = context.load_prepared(state)
    mask = None
    if context.prepare_plan(state)["test_split"] == "dataset" and "split" in frame.columns:
        mask = (frame["split"].astype("string") == "test").fillna(False).to_numpy()
    return VT.make_data(frame, target="label", groups=context.load_groups(state), root=context.storage_root(),
                        seed=seed_for(state.workflow_id), test_mask=mask)


def _trainer(state, data, plan: TrainingPlan, on_result=lambda r: None, step: str = "vision_training"):
    caches = {b: context.cache_file(state, b) for b in context.choice(state)["backbones"]}
    return VT.VisionTrainer(data, plan, context.n_jobs(), on_event=_events(state, step), on_result=on_result,
                            should_stop=lambda: signals.stop_reason(state.workflow_id), cache_files=caches)


def _remote_root(state) -> Path:
    return remote_plan.remote_root(state.output_dir)


class _RemoteFinetune:
    """Fine-tuning on the approver's Kaggle GPU (Phase 7e2), in a thread while the frozen models train
    here. Several fine-tuned models run one after another (a free account has few GPU sessions)."""

    def __init__(self, state, data, splits, models: list[str], hyper: dict, seconds: float):
        self.state, self.data, self.splits, self.models, self.hyper = state, data, splits, models, hyper
        self.seconds = seconds
        self.results: dict[str, tuple] = {}         # algorithm -> ("ok", info, seconds) | ("error", exc, seconds)
        self.stopped: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="remote-vision", daemon=True)

    def _run(self) -> None:
        from app.ml import hyperparams as HP

        try:
            if not remote_access.workspace_allows(self.state):
                raise RuntimeError(remote_access.REMOTE_OFF + " Retry after it is on, or start a new run on CPU.")
            creds = remote_access.approver_credentials(self.state, "vision_training_plan")
            details = remote_plan.Details(self.state)
            ctx = RemoteContext(provider=get_provider(), creds=creds, root=_remote_root(self.state),
                                run_id=self.state.workflow_id.replace("-", "")[:8], load_state=details.remote,
                                save_state=details.save_remote, on_event=_events(self.state, "vision_training"),
                                should_stop=lambda: signals.stop_reason(self.state.workflow_id))
        except BaseException as exc:  # noqa: BLE001 - every model reports it
            self.results = {m: ("error", exc, 0.0) for m in self.models}
            return
        d = self.data
        for algorithm in self.models:
            started = time.perf_counter()
            try:
                info = VR.train(ctx, algorithm, d.X_train[vision_models.IMAGE_COLUMN].tolist(), d.y_train.to_numpy(),
                                self.splits, len(d.classes), d.seed, HP.fixed_values(self.hyper.get(algorithm)),
                                self.seconds)
                self.results[algorithm] = ("ok", info, time.perf_counter() - started)
            except JobStopped as exc:
                self.stopped = exc
                return
            except BaseException as exc:  # noqa: BLE001 - only this model fails
                self.results[algorithm] = ("error", exc, time.perf_counter() - started)

    def start(self) -> "_RemoteFinetune":
        self.thread.start()
        return self

    def wait(self) -> None:
        while self.thread.is_alive():          # a Stop reaches the runner through should_stop
            self.thread.join(2)


def _finish_remote(state, data, job: _RemoteFinetune, metric: str) -> None:
    if job.stopped is not None:
        raise job.stopped
    for algorithm in job.models:
        label = vision_models.ALGORITHMS[algorithm].label
        kind, value, seconds = job.results.get(algorithm, ("error", RuntimeError("the remote run did not start"), 0))
        try:
            if kind == "error":
                raise value
            info = value
            output = VR.resolve(_remote_root(state), info["output"])
            dim = vision_models.pretrained.dim_of(vision_models.ALGORITHMS[algorithm].backbone)
            embeddings = VR.fold_embeddings(output, len(job.splits), len(data.X_train), dim)
            mean, std = VR.cv_score(algorithm, info["settings"] | VR.classifier_params(
                _fixed(job.hyper, algorithm)), data.y_train.to_numpy(), embeddings, job.splits, metric,
                len(data.classes), data.seed)
        except JobStopped:
            raise
        except Exception as exc:  # noqa: BLE001 - only this model fails
            reason = f"{type(exc).__name__}: {str(exc)[:300]}"
            shared._upsert(state, algorithm, status="failed", reason=reason, metric=metric,
                           fit_seconds=round(seconds, 2))
            events.emit_for(state, f"{label} (Kaggle GPU) failed: {reason}", step="vision_training", level="warning")
            continue
        params = {**info["settings"], **VR.classifier_params(_fixed(job.hyper, algorithm)), "where": "kaggle",
                  "device": info["device"]}
        shared._upsert(state, algorithm, status="trained", reason=None, metric=metric,
                       cv_mean=M.to_display(metric, mean), cv_std=std, baseline_score=M.to_display(metric, mean),
                       params=params, trials=1, fit_seconds=round(seconds, 2))
        events.emit_for(state, f"{label} (Kaggle GPU, {info['device']}): {metric} {M.to_display(metric, mean):.4f} "
                               f"(±{std:.4f}), scored here on the same folds", step="vision_training",
                        level="progress", data={"algorithm": algorithm, "score": M.to_display(metric, mean)})


def _fixed(hyper: dict, algorithm: str) -> dict:
    from app.ml import hyperparams as HP
    return HP.fixed_values((hyper or {}).get(algorithm))


def vision_training(state) -> dict:
    plan = context.training_plan(state)
    metric = plan["metric"]
    with step_run("vision_training", state) as step:
        data = _data(state)
        for note in data.notes:
            events.emit_for(state, note, step="vision_training")
        earlier = {c.algorithm: c for c in shared.candidates(state) if c.status in shared.FINISHED}
        spent = sum(c.fit_seconds or 0 for c in earlier.values())
        todo = [m for m in plan["models"] if m not in earlier]
        for algorithm in todo:
            shared._upsert(state, algorithm, status="pending", metric=metric, reason=None)
        budget = max(plan["budget_minutes"] * 60 - spent, 5)
        cap = get_settings().training_budget_cap_seconds
        if cap:
            budget = min(budget, cap)

        def on_result(result: Result) -> None:
            shared._upsert(state, result.algorithm, status="training" if result.status == "pending" else result.status,
                           reason=result.reason, metric=metric, cv_mean=M.to_display(metric, result.best),
                           cv_std=result.best_std, baseline_score=M.to_display(metric, result.baseline),
                           params=result.params, trials=result.trials, fit_seconds=round(result.seconds, 2))

        where = plan.get("where") or {}
        remote = [m for m in todo if vision_models.is_finetuned(m) and where.get(m) == "kaggle"]
        cpu = [m for m in todo if not vision_models.is_finetuned(m)]
        for algorithm in todo:
            if vision_models.is_finetuned(algorithm) and algorithm not in remote:   # the gate never lets this through
                shared._upsert(state, algorithm, status="failed", metric=metric,
                               reason="a fine-tuned model needs a GPU: choose Kaggle GPU for it")
        hyper = plan.get("hyperparams") or {}
        trainer = _trainer(state, data, TrainingPlan(cpu, metric, FOLDS, budget, hyper), on_result)
        job = None
        if remote:
            for algorithm in remote:
                shared._upsert(state, algorithm, status="training", metric=metric, reason=None)
            events.emit_for(state, f"{len(remote)} fine-tuned model(s): training on your Kaggle GPU while the "
                                   "other models train here", step="vision_training")
            job = _RemoteFinetune(state, data, trainer._splits(), remote, hyper, plan["budget_minutes"] * 60).start()
        results = trainer.run() if cpu else {}
        if job is not None:
            if job.thread.is_alive():
                events.emit_for(state, "Waiting for the remote GPU run to finish", step="vision_training")
            job.wait()
            _finish_remote(state, data, job, metric)
            results.update({m: None for m in remote})
        rows = shared.candidates(state)
        summary = {"metric": metric, "problem_type": "classification", "budget_minutes": plan["budget_minutes"],
                   "trained": sorted(c.algorithm for c in rows if c.status == "trained"),
                   "failed": sorted(c.algorithm for c in rows if c.status == "failed"),
                   "stopped": sorted(c.algorithm for c in rows if c.status == "stopped"),
                   "trials": sum(c.trials or 0 for c in rows), "rows_train": len(data.X_train),
                   "rows_test": len(data.X_test), "kept_from_earlier_attempt": sorted(earlier),
                   "ran_now": sorted(results), "notes": data.notes, "modality": "image",
                   "groups_train": int(len(set(data.groups_train.tolist())))}
        if not summary["trained"]:
            raise RuntimeError("No image model could be trained: " + "; ".join(
                f"{c.algorithm}: {c.reason}" for c in rows if c.reason))
        step.output = summary
    return {"training": to_jsonable(summary)}


def _majority(data) -> dict:
    """The score of always guessing the biggest training class: every model must beat it."""
    top = int(np.bincount(data.y_train.to_numpy()).argmax())
    y = data.y_test.to_numpy()
    return {"class": str(data.classes[top]), "accuracy": round(float((y == top).mean()), 4)}


def _mistakes(pipe, data, source_rows: list[int]) -> list[dict]:
    """The hidden-test images the model got wrong, most confident first (shown as thumbnails)."""
    proba = pipe.predict_proba(data.X_test)
    pred = proba.argmax(axis=1)
    y = data.y_test.to_numpy()
    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.argsort(-proba[wrong, pred[wrong]])][:MISTAKES]
    return [{"row": int(source_rows[i]), "actual": str(data.classes[y[i]]), "predicted": str(data.classes[pred[i]]),
             "confidence": round(float(proba[i, pred[i]]), 4)} for i in wrong]


def _per_class(report: dict) -> list[dict]:
    matrix = np.asarray(report["confusion_matrix"]["matrix"])
    labels = report["confusion_matrix"]["labels"]
    out = []
    for i, label in enumerate(labels):
        total, predicted = matrix[i].sum(), matrix[:, i].sum()
        out.append({"class": label, "images": int(total),
                    "recall": round(float(matrix[i, i] / total), 4) if total else None,
                    "precision": round(float(matrix[i, i] / predicted), 4) if predicted else None})
    return out


def vision_evaluation(state) -> dict:
    plan = context.training_plan(state)
    metric = plan["metric"]
    with step_run("vision_evaluation", state) as step:
        data = _data(state)
        prepared = context.load_prepared(state)
        source = prepared[context.SOURCE_ROW].to_numpy()
        test_rows = [int(source[r]) for r in data.rows_test]
        trainer = _trainer(state, data, TrainingPlan([], metric, FOLDS, 0), step="vision_evaluation")
        trained = sorted((c for c in shared.candidates(state) if c.status == "trained" and c.cv_mean is not None),
                         key=shared._sort_key(metric))
        for candidate in trained:      # Phase 7e2: a backbone fine-tuned on a remote GPU is never trained again
            result = ((candidate.details or {}).get("remote") or {}).get("result")
            if result and vision_models.is_finetuned(candidate.algorithm):
                key = vision_models.ALGORITHMS[candidate.algorithm].backbone
                blob, digest = VR.read_weights(key, VR.resolve(_remote_root(state), result["weights"]))
                if digest != result["sha256"]:
                    raise VR.WeightsRejected("the fine-tuned weights changed since training")
                trainer.remote[candidate.algorithm] = (blob, digest)
                images_all = [*data.X_train[vision_models.IMAGE_COLUMN], *data.X_test[vision_models.IMAGE_COLUMN]]
                F.precompute(images_all, key, Path(trainer.cache_for(candidate.algorithm)), Path(data.root),
                             _events(state, "vision_evaluation"), lambda: signals.stop_reason(state.workflow_id),
                             (blob, digest))
        model_dir = Path(state.output_dir) / "models"
        root = Path(get_storage().path("")).resolve()
        leaderboard, tracked, best = [], [], None
        guess = fit_check.dummy_score(trainer)
        for rank, candidate in enumerate(trained, start=1):
            signals.check(state.workflow_id)
            algo = vision_models.ALGORITHMS[candidate.algorithm]
            pipe, report = ml_eval.final_fit(trainer, candidate.algorithm, candidate.params or {})
            mistakes = _mistakes(pipe, data, test_rows)
            per_class = _per_class(report)
            fit = fit_check.check(trainer, pipe, candidate, guess, report,
                                  curve=rank == 1 and algo.representation != "finetuned")
            path = vision_bundle.save(pipe, algorithm=candidate.algorithm, label=algo.label, classes=data.classes,
                                      metric=metric, directory=model_dir)
            if rank == 1:
                best = {"algorithm": candidate.algorithm, "label": algo.label, "mistakes": mistakes,
                        "per_class": per_class}
            tracked.append({"algorithm": candidate.algorithm, "label": algo.label, "params": candidate.params,
                            "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "test_metrics": report,
                            "path": path})
            shared._upsert(state, candidate.algorithm, rank=rank, test_metrics=report,
                           details=to_jsonable({"mistakes": mistakes, "per_class": per_class, "fit": fit,
                                                "backbone": algo.backbone,
                                                **({"remote": candidate.details["remote"]}
                                                   if (candidate.details or {}).get("remote") else {})}),
                           artifact_key=Path(path).resolve().relative_to(root).as_posix(),
                           finished_at=datetime.now(timezone.utc))
            events.emit_for(state, f"{algo.label}: hidden test {metric} {report.get(metric)}", step="vision_evaluation")
            leaderboard.append({"rank": rank, "algorithm": candidate.algorithm, "label": algo.label,
                                "family": algo.family,
                                "representation": f"{algo.backbone} (fine-tuned)" if algo.representation == "finetuned"
                                else algo.backbone,
                                "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "trials": candidate.trials,
                                "fit_seconds": candidate.fit_seconds,
                                "holdout": {k: v for k, v in report.items() if not isinstance(v, (dict, list))},
                                "fit": {k: fit.get(k) for k in ("verdict", "severity")}})
        shared._track(state, data, metric, tracked)
        majority = _majority(data)
        vision = {"task": "classification", "classes": [str(c) for c in data.classes],
                  "images_train": len(data.X_train), "images_test": len(data.X_test),
                  "source": context.image_source(state), "majority_baseline": majority,
                  "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report"),
                  "features": context.features_report(state),
                  "class_balance": {str(c): int(n) for c, n in
                                    zip(data.classes, np.bincount(data.y_train.to_numpy(), minlength=len(data.classes)))}}
        if best:
            vision.update(best_model=best["label"], mistakes=best["mistakes"], per_class=best["per_class"])
            accuracy = (leaderboard[0]["holdout"] or {}).get("accuracy")
            vision["beats_baseline"] = accuracy is not None and accuracy > majority["accuracy"]
        summary = {"metric": metric, "lower_is_better": metric in M.LOWER_IS_BETTER,
                   "problem_type": "classification", "leaderboard": leaderboard,
                   "best": leaderboard[0]["algorithm"] if leaderboard else None, "importance": [],
                   "notes": data.notes, "excluded_columns": {}, "new_features": [],
                   "classes": [str(c) for c in data.classes], "vision": vision}
        step.output = {k: v for k, v in summary.items() if k != "vision"}
    return {"evaluation": to_jsonable(summary)}


# --- explore ------------------------------------------------------------------------------

def _explore_inputs(state):
    frame = context.load_prepared(state)
    root = context.storage_root()
    main = context.main_backbone(state)
    vectors = F.embed([str(root / k) for k in frame["image"]], main, Path(context.cache_file(state, main)), root)
    return frame, vectors


def vision_explore(state) -> dict:
    with step_run("vision_explore", state) as step:
        frame, vectors = _explore_inputs(state)
        seed = seed_for(state.workflow_id)
        signals.check(state.workflow_id)
        rows = X.scan(vectors, seed)
        if not rows:
            raise ValueError("Too few images to find groups (at least 4 are needed)")
        k = X.suggested_k(rows)
        scores = X.outlier_scores(vectors)
        source = frame[context.SOURCE_ROW].to_numpy()
        odd = np.argsort(-scores)[:12]
        out = {"scan": rows, "suggested_k": k, "images": len(frame), "outlier_share": X.DEFAULT_OUTLIER_SHARE,
               "odd_images": [{"row": int(source[i]), "score": round(float(scores[i]), 4)} for i in odd],
               "by_k": {}, "source": context.image_source(state)}
        for row in rows:
            labels, model = X.clusters(vectors, row["k"], seed)
            reps = X.representatives(vectors, labels, model)
            out["by_k"][str(row["k"])] = [{"group": int(g), "size": int((labels == g).sum()),
                                           "examples": [int(source[i]) for i in idx]} for g, idx in reps.items()]
        events.emit_for(state, f"Image groups: {k} look clearest (silhouette "
                               f"{next(r['silhouette'] for r in rows if r['k'] == k):.3f})", step="vision_explore")
        step.output = {k_: v for k_, v in out.items() if k_ != "by_k"}
    return {"agents": {"vision_explore": {"output": to_jsonable(out), "source": "rules"}}}


def vision_explore_output(state) -> dict:
    plan = context._approved(state, "vision_clusters")
    with step_run("vision_explore_output", state) as step:
        frame, vectors = _explore_inputs(state)
        seed = seed_for(state.workflow_id)
        labels, model = X.clusters(vectors, plan["k"], seed)
        scores = X.outlier_scores(vectors)
        flags = X.outlier_flags(scores, plan["outlier_share"])
        names = plan.get("names") or {}
        out = frame.copy()
        out["group"] = labels
        out["group_name"] = [names.get(str(g)) or f"Group {g + 1}" for g in labels]
        out["oddness"] = np.round(scores, 4)
        out["is_odd"] = flags
        path = write_table(out, Path(state.output_dir), context.CLUSTERS_STAGE)
        source = frame[context.SOURCE_ROW].to_numpy()
        reps = X.representatives(vectors, labels, model)
        groups = [{"group": int(g), "name": names.get(str(g)) or f"Group {g + 1}", "size": int((labels == g).sum()),
                   "examples": [int(source[i]) for i in reps.get(g, [])]} for g in range(plan["k"])]
        explore = output(state, "vision_explore")
        silhouette = next((r["silhouette"] for r in explore.get("scan", []) if r["k"] == plan["k"]), None)
        vision = {"task": "explore", "k": plan["k"], "silhouette": silhouette, "groups": groups,
                  "odd_images": [{"row": int(source[i]), "score": round(float(scores[i]), 4)}
                                 for i in np.argsort(-scores)[:int(flags.sum()) or 6]],
                  "odd_count": int(flags.sum()), "images": len(frame), "source": context.image_source(state),
                  "features": context.features_report(state),
                  "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report")}
        summary = {"metric": "silhouette", "lower_is_better": False, "problem_type": "clustering",
                   "leaderboard": [], "best": None, "importance": [], "notes": [], "vision": vision}
        report = {"images": len(frame), "k": plan["k"], "odd": int(flags.sum()),
                  "columns_added": ["group", "group_name", "oddness", "is_odd"]}
        step.output = report
    return {"evaluation": to_jsonable(summary),
            "artifacts": {context.CLUSTERS_STAGE: {"path": str(path), "report": to_jsonable(report)}}}
