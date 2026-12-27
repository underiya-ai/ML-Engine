"""
NLP training, evaluation and topic nodes (deterministic; run in the worker).

Supervised (classification / regression / llm_labeling):
    nlp_training    embed once (cached), then the shared Trainer (CV + Optuna) on the train split
    nlp_evaluation  final fit per model, holdout metrics, saved bundles, top words, mistakes,
                    typical texts per class; llm_labeling also labels every row ("text_labeled")
Topics:
    nlp_topics      k = 3..15 on text vectors, cosine silhouette per k, topic cards (rules)
    nlp_topic_output  the approved k and names: new version "text_topics" and a topic model
"""

import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents import remote_plan
from app.agents.base import step_run
from app.agents.nlp import context
from app.agents.tabular import training as shared
from app.core.config import get_settings
from app.core.json_utils import to_jsonable
from app.jobs import events, signals
from app.ml import evaluate as ml_eval, fit_check, metrics as M
from app.ml.catalog import TOPICS_KEY
from app.ml.data import seed_for
from app.ml.nlp import bundle as text_bundle, explain, featurize, models as text_models, topics as T
from app.ml.nlp import train as text_train
from app.ml.nlp.text import join_columns
from app.ml.graph.remote import RemoteContext
from app.ml.nlp import remote as NR
from app.ml.train import Result, TrainingPlan
from app.jobs.signals import JobStopped
from app.services.remote_gpu import access as remote_access
from app.services.remote_gpu.provider import get_provider
from app.services.storage import get_storage
from app.services.tabular_io import write_table


FOLDS = 3
TYPICAL_PER_CLASS = 3


def _events(state, step: str):
    return lambda message, level="info", data=None: events.emit_for(state, message, step=step, level=level,
                                                                     data=data)


def _trainer(state, data, plan: TrainingPlan, on_result=lambda r: None, step: str = "nlp_training"):
    return text_train.TextTrainer(data, plan, context.n_jobs(), on_event=_events(state, step), on_result=on_result,
                                  should_stop=lambda: signals.stop_reason(state.workflow_id),
                                  cache_file=context.cache_file(state))


def _remote_root(state) -> Path:
    return remote_plan.remote_root(state.output_dir)


class _RemoteSetFit:
    """The fine-tuning on the approver's Kaggle GPU, in a thread while the CPU models train (Phase 7R2)."""

    def __init__(self, state, data, splits, params: dict, seconds: float):
        self.state, self.data, self.splits, self.params, self.seconds = state, data, splits, params, seconds
        self.info, self.error, self.started = None, None, time.perf_counter()
        self.thread = threading.Thread(target=self._run, name="remote-setfit", daemon=True)

    def _run(self) -> None:
        try:
            if not remote_access.workspace_allows(self.state):
                raise RuntimeError(remote_access.REMOTE_OFF + " Retry after it is on, or start a new run on CPU.")
            creds = remote_access.approver_credentials(self.state, "nlp_training_plan")
            details = remote_plan.Details(self.state)
            ctx = RemoteContext(provider=get_provider(), creds=creds, root=_remote_root(self.state),
                                run_id=self.state.workflow_id.replace("-", "")[:8], load_state=details.remote,
                                save_state=details.save_remote, on_event=_events(self.state, "nlp_training"),
                                should_stop=lambda: signals.stop_reason(self.state.workflow_id))
            d = self.data
            self.info = NR.train(ctx, d.texts_train.tolist(), d.y_train.to_numpy(), self.splits, d.embed_key, d.seed,
                                 self.params, self.seconds)
        except BaseException as exc:  # noqa: BLE001 - reported on the model's row, never lost
            self.error = exc

    def start(self) -> "_RemoteSetFit":
        self.thread.start()
        return self

    def wait(self) -> None:
        while self.thread.is_alive():          # a Stop reaches the runner through should_stop
            self.thread.join(2)


def _finish_remote(state, trainer, job: _RemoteSetFit, metric: str) -> None:
    key = NR.KEY
    seconds = round(time.perf_counter() - job.started, 2)
    if isinstance(job.error, JobStopped):
        raise job.error
    try:
        if job.error is not None:
            raise job.error
        info = job.info
        d = trainer.data
        texts = d.texts_train.tolist()
        output = NR.resolve(_remote_root(state), info["output"])
        embeddings = NR.fold_embeddings(output, len(job.splits), len(texts), featurize_dim(d.embed_key))
        mean, std = NR.cv_score(trainer, key, info["settings"], texts, embeddings, job.splits)
    except JobStopped:
        raise
    except Exception as exc:  # noqa: BLE001 - only this model fails
        reason = f"{type(exc).__name__}: {str(exc)[:300]}"
        shared._upsert(state, key, status="failed", reason=reason, metric=metric, fit_seconds=seconds)
        events.emit_for(state, f"Fine-tuned MiniLM (Kaggle GPU) failed: {reason}", step="nlp_training", level="warning")
        return
    params = {**info["settings"], "where": "kaggle", "device": info["device"]}
    shared._upsert(state, key, status="trained", reason=None, metric=metric, cv_mean=M.to_display(metric, mean),
                   cv_std=std, baseline_score=M.to_display(metric, mean), params=params, trials=1, fit_seconds=seconds)
    events.emit_for(state, f"Fine-tuned MiniLM (Kaggle GPU, {info['device']}): {metric} "
                           f"{M.to_display(metric, mean):.4f} (±{std:.4f}), scored here on the same folds",
                    step="nlp_training", level="progress", data={"algorithm": key, "score": M.to_display(metric, mean)})


def featurize_dim(embed_key: str) -> int:
    from app.ml.nlp import pretrained
    return pretrained.EMBEDDERS[embed_key].dim


def _needs_embeddings(models: list[str]) -> bool:
    return any(text_models.ALGORITHMS[m].representation == "embedding" for m in models)


def nlp_training(state) -> dict:
    plan = context.training_plan(state)
    metric = plan["metric"]
    with step_run("nlp_training", state) as step:
        data = context.data(state)
        for note in data.notes:
            events.emit_for(state, note, step="nlp_training")
        earlier = {c.algorithm: c for c in shared.candidates(state) if c.status in shared.FINISHED}
        spent = sum(c.fit_seconds or 0 for c in earlier.values())
        todo = [m for m in plan["models"] if m not in earlier]
        for algorithm in todo:
            shared._upsert(state, algorithm, status="pending", metric=metric, reason=None)
        budget = max(plan["budget_minutes"] * 60 - spent, 5)
        cap = get_settings().training_budget_cap_seconds
        if cap:
            budget = min(budget, cap)
        embed_seconds = 0.0
        if todo and _needs_embeddings(todo) and context.embed_key(state):
            embed_seconds = text_train.precompute(
                [*data.texts_train, *data.texts_test], data.embed_key, Path(context.cache_file(state)),
                _events(state, "nlp_training"), lambda: signals.stop_reason(state.workflow_id))
            budget = max(budget - embed_seconds, 5)

        def on_result(result: Result) -> None:
            shared._upsert(state, result.algorithm, status="training" if result.status == "pending" else result.status,
                           reason=result.reason, metric=metric, cv_mean=M.to_display(metric, result.best),
                           cv_std=result.best_std, baseline_score=M.to_display(metric, result.baseline),
                           params=result.params, trials=result.trials, fit_seconds=round(result.seconds, 2))

        remote = NR.KEY in todo and (plan.get("where") or {}).get(NR.KEY) == "kaggle"
        cpu = [m for m in todo if not (remote and m == NR.KEY)]
        hyper = plan.get("hyperparams") or {}
        trainer = _trainer(state, data, TrainingPlan(cpu, metric, FOLDS, budget, hyper), on_result)
        job = None
        if remote:
            from app.ml import hyperparams as HP
            shared._upsert(state, NR.KEY, status="training", metric=metric, reason=None)
            events.emit_for(state, "Fine-tuned MiniLM: training on a remote GPU while the other models train here",
                            step="nlp_training")
            job = _RemoteSetFit(state, data, trainer._splits(), HP.fixed_values(hyper.get(NR.KEY)),
                                plan["budget_minutes"] * 60).start()
        results = trainer.run() if cpu else {}
        if job is not None:
            if job.thread.is_alive():
                events.emit_for(state, "Waiting for the remote GPU run to finish", step="nlp_training")
            job.wait()
            _finish_remote(state, trainer, job, metric)
            results[NR.KEY] = None
        rows = shared.candidates(state)
        summary = {"metric": metric, "problem_type": data.problem_type, "budget_minutes": plan["budget_minutes"],
                   "trained": sorted(c.algorithm for c in rows if c.status == "trained"),
                   "failed": sorted(c.algorithm for c in rows if c.status == "failed"),
                   "stopped": sorted(c.algorithm for c in rows if c.status == "stopped"),
                   "trials": sum(c.trials or 0 for c in rows), "rows_train": len(data.X_train),
                   "rows_test": len(data.X_test), "embedding_seconds": round(embed_seconds, 1),
                   "kept_from_earlier_attempt": sorted(earlier), "ran_now": sorted(results), "notes": data.notes,
                   "modality": "text"}
        if not summary["trained"]:
            raise RuntimeError("No text model could be trained: " + "; ".join(
                f"{c.algorithm}: {c.reason}" for c in rows if c.reason))
        step.output = summary
    return {"training": to_jsonable(summary)}


def _examples(X: pd.DataFrame) -> dict:
    out = {}
    for column in X.columns:
        values = X[column].dropna()
        value = values.iloc[0] if len(values) else None
        out[column] = value.item() if isinstance(value, np.generic) else value
    return out


def _vectors_for(state, texts: pd.Series) -> np.ndarray | None:
    key = context.embed_key(state)
    if not key:
        return None
    return featurize.embed(texts.tolist(), key, Path(context.cache_file(state)))


def nlp_evaluation(state) -> dict:
    plan = context.training_plan(state)
    metric = plan["metric"]
    review = context.choice(state)
    with step_run("nlp_evaluation", state) as step:
        data = context.data(state)
        trainer = _trainer(state, data, TrainingPlan([], metric, FOLDS, 0), step="nlp_evaluation")
        trained = sorted((c for c in shared.candidates(state) if c.status == "trained" and c.cv_mean is not None),
                         key=shared._sort_key(metric))
        for candidate in trained:      # Phase 7R2: a model fine-tuned on a remote GPU is never fine-tuned again
            result = ((candidate.details or {}).get("remote") or {}).get("result")
            if result:
                trainer.remote[candidate.algorithm] = {
                    "path": str(NR.resolve(_remote_root(state), result["weights"])), "sha256": result["sha256"],
                    "steps": result.get("steps"), "pairs": result.get("pairs"), "epochs": result.get("epochs")}
        model_dir = Path(state.output_dir) / "models"
        root = Path(get_storage().path("")).resolve()
        leaderboard, tracked, best, explained = [], [], None, None
        guess = fit_check.dummy_score(trainer)
        for rank, candidate in enumerate(trained, start=1):
            signals.check(state.workflow_id)
            algo = text_models.ALGORITHMS[candidate.algorithm]
            pipe, report = ml_eval.final_fit(trainer, candidate.algorithm, candidate.params or {})
            terms = explain.top_terms(pipe, data.classes)
            mistakes = explain.mistakes(pipe, data.X_test, data.y_test, data.texts_test, data.classes)
            path = text_bundle.save(pipe, algorithm=candidate.algorithm, label=algo.label, problem=data.problem_type,
                                    target=data.target if review["task"] != "llm_labeling" else "label",
                                    classes=data.classes, text_columns=data.text_columns, numeric=data.numeric,
                                    categorical=list(data.categorical), prep=data.prep,
                                    embed_key=data.embed_key if algo.needs else None, metric=metric,
                                    examples=_examples(data.X_train), directory=model_dir, explain=terms)
            if rank == 1:
                best = {"algorithm": candidate.algorithm, "pipe": pipe, "terms": terms, "mistakes": mistakes}
            if terms and explained is None:  # the best model that can show its words (embeddings cannot)
                explained = {"algorithm": candidate.algorithm, "label": algo.label, "rank": rank, "terms": terms}
            # Fit check (a learning curve for the best model, unless it is fine-tuned: too slow to refit 15 times)
            fit = fit_check.check(trainer, pipe, candidate, guess, report,
                                  curve=rank == 1 and algo.representation != "setfit")
            details = {"top_terms": terms, "mistakes": mistakes, "fit": fit,
                       **({"remote": candidate.details["remote"]} if (candidate.details or {}).get("remote") else {})}
            if algo.representation == "setfit":
                tuned = pipe.named_steps["features"].named_transformers_["text"]
                details["fine_tuning"] = {"steps": tuned.steps_, "pairs": tuned.pairs_, "epochs": tuned.epochs_}
            tracked.append({"algorithm": candidate.algorithm, "label": algo.label, "params": candidate.params,
                            "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "test_metrics": report,
                            "path": path})
            shared._upsert(state, candidate.algorithm, rank=rank, test_metrics=report, details=to_jsonable(details),
                           artifact_key=Path(path).resolve().relative_to(root).as_posix(),
                           finished_at=datetime.now(timezone.utc))
            events.emit_for(state, f"{algo.label}: holdout {metric} {report.get(metric)}", step="nlp_evaluation")
            leaderboard.append({"rank": rank, "algorithm": candidate.algorithm, "label": algo.label,
                                "family": algo.family, "representation": algo.representation,
                                "cv_mean": candidate.cv_mean, "cv_std": candidate.cv_std, "trials": candidate.trials,
                                "fit_seconds": candidate.fit_seconds,
                                "holdout": {k: v for k, v in report.items() if not isinstance(v, (dict, list))},
                                "fit": {k: fit.get(k) for k in ("verdict", "severity")}})
        shared._track(state, data, metric, tracked)
        text = _text_findings(state, data, best, explained)
        artifacts = {}
        if best and review["task"] == "llm_labeling":
            text["labeled"], artifacts = _label_everything(state, data, best["pipe"])
        summary = {"metric": metric, "lower_is_better": metric in M.LOWER_IS_BETTER,
                   "problem_type": data.problem_type, "leaderboard": leaderboard,
                   "best": leaderboard[0]["algorithm"] if leaderboard else None, "importance": [],
                   "notes": data.notes, "excluded_columns": {}, "new_features": [],
                   "classes": [str(c) for c in data.classes] if data.classes else None, "text": text}
        step.output = {k: v for k, v in summary.items() if k != "text"}
    return {"evaluation": to_jsonable(summary), "artifacts": to_jsonable(artifacts)}


def _text_findings(state, data, best, explained) -> dict:
    """What the results page shows besides the leaderboard: words, mistakes, typical texts per class."""
    review = context.choice(state)
    out = {"task": review["task"], "text_columns": data.text_columns, "rows_train": len(data.X_train),
           "rows_test": len(data.X_test),
           "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report")}
    if data.classes:
        out["class_balance"] = text_train.class_balance(data.y_train, data.classes)
    if best:
        out["mistakes"] = best["mistakes"]
    if explained:
        out["top_terms"] = explained["terms"]
        out["top_terms_model"] = {k: explained[k] for k in ("algorithm", "label", "rank")}
    vectors = _vectors_for(state, data.texts_train)
    if vectors is not None and data.classes:
        out["typical_texts"] = T.representative_by_group(vectors, data.y_train.to_numpy(), data.texts_train,
                                                         data.classes, TYPICAL_PER_CLASS)
    if review["task"] == "llm_labeling":
        out["labeling"] = (state.approved.get("nlp_labeling") or {}).get("actions", {}).get("agreement")
    return out


def _label_everything(state, data, pipe):
    """Every prepared row gets a label: the human's where one exists, otherwise the model's."""
    frame = context.load_prepared(state)
    labels = {int(r): l for r, l in context._approved(state, "nlp_labeling")["labels"].items() if l}
    X = text_train.coerce(frame, data.text_columns, data.numeric, list(data.categorical))
    proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
    codes = pipe.predict(X)
    out = frame.copy()
    out["predicted_label"] = [data.classes[int(c)] for c in codes]
    out["confidence"] = np.round(proba.max(axis=1), 4) if proba is not None else None
    out["label_source"] = "model"
    for row, label in labels.items():
        if row < len(out):
            out.loc[row, ["predicted_label", "label_source"]] = [label, "human"]
            if proba is not None:
                out.loc[row, "confidence"] = 1.0
    path = write_table(out, Path(state.output_dir), context.LABELED_STAGE)
    counts = out["predicted_label"].value_counts().to_dict()
    report = {"rows": len(out), "human": int((out["label_source"] == "human").sum()),
              "model": int((out["label_source"] == "model").sum()), "counts": {str(k): int(v) for k, v in counts.items()},
              "columns_added": ["predicted_label", "confidence", "label_source"]}
    return report, {context.LABELED_STAGE: {"path": str(path), "report": report}}


# --- topics ------------------------------------------------------------------------------

def _topic_inputs(state):
    review = context.choice(state)
    frame = context.load_prepared(state)
    columns = review["text_columns"]
    texts = join_columns(frame, columns)
    key = context.embed_key(state)
    featurizer = T.featurizer(columns, key, context.cache_file(state))
    if key:
        text_train.precompute(texts.tolist(), key, Path(context.cache_file(state)), _events(state, "nlp_topics"),
                              lambda: signals.stop_reason(state.workflow_id))
    vectors = np.asarray(featurizer.fit_transform(frame[columns]), dtype=np.float32)
    return frame, texts, featurizer, vectors, key


def nlp_topics(state) -> dict:
    """Rules: try k = 3..15, measure each, and describe every k so the human can compare."""
    with step_run("nlp_topics", state) as step:
        frame, texts, _, vectors, key = _topic_inputs(state)
        if len(T.k_range(len(texts))) == 0:
            raise ValueError(f"At least {T.K_MIN * T.MIN_PER_TOPIC} texts are needed to find topics")
        seed = seed_for(state.workflow_id)
        scan = T.scan(vectors, seed, lambda: signals.stop_reason(state.workflow_id))
        suggested = T.suggest_k(scan)
        by_k = {}
        for row in scan:
            found = T.describe(vectors, texts, row["k"], seed)
            cards = found["cards"]
            if row["k"] != suggested:  # keep the state small: examples only for the suggested k
                cards = [{**c, "examples": c["examples"][:1]} for c in cards]
            by_k[str(row["k"])] = cards
        out = {"scan": scan, "suggested_k": suggested, "by_k": by_k, "rows": len(texts),
               "representation": "embeddings" if key else "tfidf_svd"}
        events.emit_for(state, f"Topics: tried k = {scan[0]['k']}..{scan[-1]['k']}, clearest at k = {suggested} "
                               f"(silhouette {next(r['silhouette'] for r in scan if r['k'] == suggested)})",
                        step="nlp_topics")
        step.output = {"scan": scan, "suggested_k": suggested}
    return {"agents": {"nlp_topics": {"source": "rules", "output": to_jsonable(out)}}}


def nlp_topic_output(state) -> dict:
    approved = context._approved(state, "nlp_topics")
    k, names = int(approved["k"]), {int(t): n for t, n in approved["names"].items()}
    with step_run("nlp_topic_output", state) as step:
        frame, texts, featurizer, vectors, key = _topic_inputs(state)
        seed = seed_for(state.workflow_id)
        found = T.describe(vectors, texts, k, seed)
        labels, model = found["labels"], found["model"]
        cards = [{**c, "name": names.get(c["topic"], c["default_name"])} for c in found["cards"]]
        silhouette = next((r["silhouette"] for r in context.output_topics(state)["scan"] if r["k"] == k), None)
        out = frame.copy()
        out["topic"] = labels
        out["topic_name"] = [names.get(int(t), f"Topic {int(t) + 1}") for t in labels]
        path = write_table(out, Path(state.output_dir), context.TOPICS_STAGE)
        from sklearn.pipeline import Pipeline

        review = context.choice(state)
        pipe = Pipeline([("clean", "passthrough"), ("features", featurizer), ("model", model)])
        topic_list = [{"topic": c["topic"], "name": c["name"], "top_words": c["top_words"]} for c in cards]
        model_path = text_bundle.save(pipe, algorithm=TOPICS_KEY, label=f"Topics (K-Means, k={k})",
                                      problem="clustering", target=None, classes=None,
                                      text_columns=review["text_columns"], numeric=[], categorical=[],
                                      prep=context.prep(state).as_dict(), embed_key=key, metric="silhouette",
                                      examples=_examples(frame[review["text_columns"]]),
                                      directory=Path(state.output_dir) / "models", topics=topic_list)
        root = Path(get_storage().path("")).resolve()
        report = {"silhouette": silhouette, "clusters": k,
                  "cluster_sizes": {str(c["topic"]): c["size"] for c in cards}}
        shared._upsert(state, TOPICS_KEY, status="trained", metric="silhouette", cv_mean=silhouette, rank=1,
                       test_metrics=report, details=to_jsonable({"topics": cards}), params={"k": k},
                       artifact_key=Path(model_path).resolve().relative_to(root).as_posix(),
                       finished_at=datetime.now(timezone.utc))
        leaderboard = [{"rank": 1, "algorithm": TOPICS_KEY, "label": f"Topics (K-Means, k={k})",
                        "family": "clustering", "cv_mean": silhouette, "cv_std": None, "trials": len(
                            context.output_topics(state)["scan"]), "fit_seconds": None, "holdout": report}]
        summary = {"metric": "silhouette", "lower_is_better": False, "problem_type": "clustering",
                   "leaderboard": leaderboard, "best": TOPICS_KEY, "importance": [], "notes": [],
                   "excluded_columns": {}, "new_features": [], "classes": None,
                   "text": {"task": "topics", "topics": cards, "k": k, "silhouette": silhouette,
                            "summaries": approved.get("summaries") or {},
                            "prepared": (state.artifacts.get(context.PREPARED_STAGE) or {}).get("report")}}
        artifact = {"path": str(path), "report": {"rows": len(out), "topics": k,
                                                   "columns_added": ["topic", "topic_name"]}}
        step.output = {"k": k, "silhouette": silhouette, "rows": len(out)}
    return {"evaluation": to_jsonable(summary), "artifacts": to_jsonable({context.TOPICS_STAGE: artifact})}
