"""
Why a text model decides what it decides, from the model itself (never from an LLM).

- top_terms(): for TF-IDF linear models / Naive Bayes, the words that push towards each class
  (or raise / lower a predicted number).
- contributions(): for one prediction, the words of THAT text that pushed it to its class.
- mistakes(): holdout texts the model got wrong, with its confidence.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.ml.nlp.featurize import TfidfText


TOP_TERMS = 12
TOP_WORDS_PER_ROW = 5
MAX_MISTAKES = 12
SNIPPET = 300


def _parts(pipe):
    features = pipe.named_steps["features"]
    tfidf = features.named_transformers_.get("text")
    return features, tfidf, pipe.named_steps["model"]


def explainable(pipe) -> bool:
    _, tfidf, model = _parts(pipe)
    return isinstance(tfidf, TfidfText) and (hasattr(model, "coef_") or hasattr(model, "feature_log_prob_"))


def _weights(pipe, n_text: int) -> np.ndarray:
    """(n_outputs, n_text_features): larger = pushes towards that output."""
    _, _, model = _parts(pipe)
    if hasattr(model, "coef_"):
        coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))
    else:  # ComplementNB: feature_log_prob_ is already 'higher = this class'; centre it per word
        coef = np.asarray(model.feature_log_prob_, dtype=float)
        coef = coef - coef.mean(axis=0, keepdims=True)
    return coef[:, :n_text]


def _names(tfidf: TfidfText) -> np.ndarray:
    return np.asarray([n.split(":", 1)[1] for n in tfidf.get_feature_names_out()], dtype=object)


def _shown(tfidf: TfidfText) -> np.ndarray:
    """Which features a person sees in an explanation: whole words only, never character fragments
    ('tra') and never pure filler words ('the', 'of in'). The model still uses every feature."""
    out = []
    for full in tfidf.get_feature_names_out():
        kind, term = full.split(":", 1)
        out.append(kind == "word" and not all(t in ENGLISH_STOP_WORDS for t in term.split()))
    return np.asarray(out, dtype=bool)


def top_terms(pipe, classes: list | None) -> dict | None:
    if not explainable(pipe):
        return None
    _, tfidf, _ = _parts(pipe)
    names = _names(tfidf)
    weights = np.where(_shown(tfidf), _weights(pipe, len(names)), 0.0)
    if classes is None:  # regression: one row of weights
        order = np.argsort(weights[0])
        return {"raises": [{"term": names[i], "weight": round(float(weights[0][i]), 4)}
                           for i in order[::-1][:TOP_TERMS] if weights[0][i] > 0],
                "lowers": [{"term": names[i], "weight": round(float(weights[0][i]), 4)}
                           for i in order[:TOP_TERMS] if weights[0][i] < 0]}
    if weights.shape[0] == 1 and len(classes) == 2:  # binary: + -> classes[1], - -> classes[0]
        weights = np.vstack([-weights[0], weights[0]])
    out = {}
    for c, row in zip(classes, weights):
        order = np.argsort(row)[::-1][:TOP_TERMS]
        out[str(c)] = [{"term": names[i], "weight": round(float(row[i]), 4)} for i in order if row[i] > 0]
    return {"by_class": out}


def contributions(pipe, X: pd.DataFrame, codes: np.ndarray, classes: list | None) -> list[list[str]] | None:
    """Per row: the words of that text with the biggest push towards the predicted output."""
    if not explainable(pipe):
        return None
    _, tfidf, _ = _parts(pipe)
    names = _names(tfidf)
    weights = np.where(_shown(tfidf), _weights(pipe, len(names)), 0.0)
    cleaned = pipe.named_steps["clean"].transform(X) if pipe.named_steps["clean"] != "passthrough" else X
    matrix = tfidf.transform(cleaned).tocsr()
    binary = classes is not None and weights.shape[0] == 1
    out = []
    for i in range(matrix.shape[0]):
        row = matrix.getrow(i)
        if classes is None:
            w = weights[0]
        elif binary:
            w = weights[0] if int(codes[i]) == 1 else -weights[0]
        else:
            w = weights[int(codes[i])]
        push = row.data * w[row.indices]
        order = np.argsort(push)[::-1]
        out.append([str(names[row.indices[j]]) for j in order[:TOP_WORDS_PER_ROW] if push[j] > 0])
    return out


def mistakes(pipe, X: pd.DataFrame, y: pd.Series, texts: pd.Series, classes: list | None) -> list[dict]:
    if classes is None:  # regression: the biggest misses
        pred = np.asarray(pipe.predict(X), dtype=float)
        err = np.abs(np.asarray(y, dtype=float) - pred)
        order = np.argsort(err)[::-1][:MAX_MISTAKES]
        return [{"text": str(texts.iloc[i])[:SNIPPET], "actual": round(float(y.iloc[i]), 4),
                 "predicted": round(float(pred[i]), 4)} for i in order]
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
    wrong = np.flatnonzero(pred != y.to_numpy())
    if proba is not None:  # most confident mistakes first: the most useful to look at
        wrong = wrong[np.argsort(-proba[wrong, pred[wrong]])]
    out = []
    for i in wrong[:MAX_MISTAKES]:
        item = {"text": str(texts.iloc[i])[:SNIPPET], "actual": str(classes[int(y.iloc[i])]),
                "predicted": str(classes[int(pred[i])])}
        if proba is not None:
            item["confidence"] = round(float(proba[i, pred[i]]), 4)
        out.append(item)
    return out
