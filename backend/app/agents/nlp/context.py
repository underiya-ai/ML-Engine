"""Shared helpers of the NLP agents: approved choices, the prepared text and the training data."""

import os
from pathlib import Path

import pandas as pd

from app.agents.tabular.context import output
from app.ml.data import seed_for
from app.ml.nlp import pretrained, train as text_train
from app.ml.nlp.text import TextPrep
from app.services.tabular_io import read_table


PREPARED_STAGE = "text_prepared"
LABELED_STAGE = "text_labeled"
TOPICS_STAGE = "text_topics"
SUPERVISED = ("classification", "regression", "llm_labeling")
HUMAN_LABEL = "label"          # column with the human-approved labels in the labelled sample


def _approved(state, kind: str) -> dict:
    approved = state.approved.get(kind)
    if approved is None:
        raise RuntimeError(f"No approved {kind}: this step cannot run")
    return approved["actions"]


def choice(state) -> dict:
    """The review: task, text columns, target / class names, extra columns, embedding model."""
    return _approved(state, "nlp_review")


def prep(state) -> TextPrep:
    a = _approved(state, "nlp_prep_plan")
    keys = ("strip_html", "mask_urls", "mask_emails", "mask_phones", "mask_names", "drop_duplicates", "min_chars")
    ner = ner_model(choice(state)) if a.get("mask_names") else None
    return TextPrep(**{k: a[k] for k in keys}, ner_model=ner)


def training_plan(state) -> dict:
    return _approved(state, "nlp_training_plan")


def problem_type(state) -> str:
    """What the models solve: llm_labeling trains a classifier on the approved labels."""
    task = choice(state)["task"]
    return "classification" if task == "llm_labeling" else task


def embed_key(state) -> str | None:
    """The approved embedding model, if it is installed (None: TF-IDF only)."""
    key = choice(state).get("embed_model") or "minilm_en"
    return key if pretrained.available(key) else None


def ner_model(review: dict) -> str | None:
    key = "spacy_multi" if review.get("embed_model") == "minilm_multi" else "spacy_en"
    if pretrained.available(key):
        return key
    return "spacy_en" if pretrained.available("spacy_en") else None


def n_jobs() -> int:
    return int(os.environ.get("AML_WORKER_CPUS") or max(1, (os.cpu_count() or 2) - 1))


def load_original(state) -> pd.DataFrame:
    return read_table(state.file_path, encoding=state.file_encoding)


def load_prepared(state) -> pd.DataFrame:
    artifact = state.artifacts.get(PREPARED_STAGE)
    if artifact is None:
        raise RuntimeError("The prepared text version is missing: run the preparation first")
    return read_table(artifact["path"])


def cache_file(state) -> str:
    return str(Path(state.output_dir) / "embeddings.npz")


def extras(state) -> tuple[list[str], list[str]]:
    """Approved extra columns split into numeric / categorical (kinds from the profiler)."""
    kinds = ((state.agents.get("nlp_profiler") or {}).get("evidence") or {}).get("kinds") or {}
    chosen = choice(state).get("extra_features") or []
    return [c for c in chosen if kinds.get(c) == "numeric"], [c for c in chosen if kinds.get(c) == "categorical"]


def labelled_frame(state) -> tuple[pd.DataFrame, str]:
    """The frame models learn from, and its target column."""
    review = choice(state)
    frame = load_prepared(state)
    if review["task"] != "llm_labeling":
        return frame, review["target_column"]
    labels = _approved(state, "nlp_labeling")["labels"]
    rows = {int(r): l for r, l in labels.items() if l}
    sample = frame.iloc[sorted(rows)].copy()
    sample[HUMAN_LABEL] = [rows[i] for i in sorted(rows)]
    return sample, HUMAN_LABEL


def data(state) -> text_train.TextTrainingData:
    frame, target = labelled_frame(state)
    numeric, categorical = extras(state)
    return text_train.make_data(frame, problem=problem_type(state), target=target,
                                text_columns=choice(state)["text_columns"], numeric=numeric,
                                categorical=categorical, embed_key=embed_key(state) or "minilm_en",
                                prep=prep(state).as_dict(), seed=seed_for(state.workflow_id))


def review_output(state) -> dict:
    return output(state, "nlp_problem")


def output_topics(state) -> dict:
    return output(state, "nlp_topics")
