"""
Text model registry: each candidate = text representation + model. Search spaces are fixed
here; an LLM never writes hyperparameters.

The pipeline for one candidate:
    TextCleaner (same cleaning as the prepared version)
    -> ColumnTransformer: text columns -> TF-IDF / embeddings / fine-tuned embeddings
                          numeric extras -> median + scale, categorical extras -> one-hot
    -> model
"""

from dataclasses import dataclass, field
from typing import Callable

import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from app.ml.nlp.featurize import EmbeddingText, SetFitText, TfidfText
from app.ml.nlp.text import TextCleaner


EXTRA_MAX_CATEGORIES = 30


@dataclass(frozen=True)
class TextAlgorithm:
    key: str
    label: str
    problems: tuple[str, ...]
    representation: str          # tfidf | embedding | setfit
    family: str                  # linear | bayes | boosting
    make: Callable[[str, dict, int, int, int], object]   # (problem, params, seed, n_jobs, n_classes) -> model
    space: Callable[[object, str], dict]                  # (optuna trial, problem) -> params
    tunable: bool = True
    note: str = ""
    needs: tuple[str, ...] = field(default_factory=tuple)  # pretrained model keys it needs at runtime


def _tfidf_space(trial) -> dict:
    return {"ngram_max": trial.suggest_int("ngram_max", 1, 2), "min_df": trial.suggest_int("min_df", 1, 5),
            "max_features": trial.suggest_categorical("max_features", [20_000, 50_000, 100_000]),
            "char_ngrams": trial.suggest_categorical("char_ngrams", [False, True])}


def _model_params(params: dict) -> dict:
    return {k[2:]: v for k, v in params.items() if k.startswith("m_")}


def _logreg(problem, p, seed, n_jobs, n_classes):
    # sklearn 1.10: alpha (= 1 / C) replaces C; the search space still explores C (same as tabular)
    return LogisticRegression(alpha=1.0 / p.get("C", 4.0), max_iter=2000, class_weight=p.get("class_weight"),
                              random_state=seed)


def _linear_svm(problem, p, seed, n_jobs, n_classes):
    return LinearSVC(C=p.get("C", 0.5), class_weight=p.get("class_weight"), random_state=seed)


def _nb(problem, p, seed, n_jobs, n_classes):
    return ComplementNB(alpha=p.get("alpha", 0.5))


def _ridge(problem, p, seed, n_jobs, n_classes):
    return Ridge(alpha=p.get("alpha", 1.0), random_state=seed)


def _lgbm(problem, p, seed, n_jobs, n_classes):
    common = dict(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                  num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 20),
                  colsample_bytree=p.get("colsample_bytree", 0.8), random_state=seed, n_jobs=n_jobs, verbose=-1)
    if problem == "classification":
        return lgb.LGBMClassifier(class_weight=p.get("class_weight"), **common)
    return lgb.LGBMRegressor(**common)


def _balance(trial, problem) -> dict:
    return {"m_class_weight": trial.suggest_categorical("m_class_weight", [None, "balanced"])} \
        if problem == "classification" else {}


def _space_tfidf_logreg(trial, problem):
    return {**_tfidf_space(trial), "m_C": trial.suggest_float("m_C", 0.1, 30, log=True), **_balance(trial, problem)}


def _space_tfidf_svm(trial, problem):
    return {**_tfidf_space(trial), "m_C": trial.suggest_float("m_C", 0.02, 5, log=True), **_balance(trial, problem)}


def _space_tfidf_nb(trial, problem):
    return {**_tfidf_space(trial), "m_alpha": trial.suggest_float("m_alpha", 0.01, 2, log=True)}


def _space_tfidf_ridge(trial, problem):
    return {**_tfidf_space(trial), "m_alpha": trial.suggest_float("m_alpha", 0.05, 30, log=True)}


def _space_embed_logreg(trial, problem):
    return {"m_C": trial.suggest_float("m_C", 0.05, 30, log=True), **_balance(trial, problem)}


def _space_embed_ridge(trial, problem):
    return {"m_alpha": trial.suggest_float("m_alpha", 0.05, 50, log=True)}


def _space_embed_lgbm(trial, problem):
    return {"m_n_estimators": trial.suggest_int("m_n_estimators", 100, 800, log=True),
            "m_learning_rate": trial.suggest_float("m_learning_rate", 0.01, 0.2, log=True),
            "m_num_leaves": trial.suggest_int("m_num_leaves", 8, 64, log=True),
            "m_min_child_samples": trial.suggest_int("m_min_child_samples", 5, 60),
            "m_colsample_bytree": trial.suggest_float("m_colsample_bytree", 0.4, 1.0), **_balance(trial, problem)}


def _space_setfit(trial, problem):
    return {}


EMBED = ("embedder",)  # resolved to the approved embedding model at build time
_T = TextAlgorithm
ALGORITHMS: dict[str, TextAlgorithm] = {a.key: a for a in [
    _T("nlp_tfidf_logreg", "TF-IDF + Logistic Regression", ("classification",), "tfidf", "linear", _logreg,
       _space_tfidf_logreg, note="strong, fast baseline; explains itself with top words"),
    _T("nlp_tfidf_svm", "TF-IDF + Linear SVM", ("classification",), "tfidf", "linear", _linear_svm,
       _space_tfidf_svm, note="often the most accurate classic text classifier"),
    _T("nlp_tfidf_nb", "TF-IDF + Naive Bayes", ("classification",), "tfidf", "bayes", _nb, _space_tfidf_nb,
       note="very fast, good with little data"),
    _T("nlp_tfidf_ridge", "TF-IDF + Ridge", ("regression",), "tfidf", "linear", _ridge, _space_tfidf_ridge,
       note="linear model on word weights"),
    _T("nlp_embed_logreg", "Embeddings + Logistic Regression", ("classification",), "embedding", "linear", _logreg,
       _space_embed_logreg, needs=EMBED, note="understands meaning and synonyms"),
    _T("nlp_embed_ridge", "Embeddings + Ridge", ("regression",), "embedding", "linear", _ridge, _space_embed_ridge,
       needs=EMBED, note="meaning-aware linear model"),
    _T("nlp_embed_lightgbm", "Embeddings + LightGBM", ("classification", "regression"), "embedding", "boosting",
       _lgbm, _space_embed_lgbm, needs=EMBED, note="non-linear model on meaning vectors"),
    _T("nlp_setfit", "Fine-tuned MiniLM (SetFit)", ("classification",), "setfit", "linear", _logreg, _space_setfit,
       tunable=False, needs=EMBED, note="fine-tunes the language model on your labels; best with few labels"),
]}


def for_problem(problem: str) -> list[TextAlgorithm]:
    return [a for a in ALGORITHMS.values() if problem in a.problems]


def _featurizer(algo: TextAlgorithm, params: dict, text_columns: list[str], embed_key: str, seed: int,
                cache_file: str | None):
    if algo.representation == "tfidf":
        keys = ("ngram_max", "min_df", "max_features", "char_ngrams")
        return TfidfText(text_columns, **{k: params[k] for k in keys if k in params})
    if algo.representation == "embedding":
        return EmbeddingText(text_columns, model_key=embed_key, cache_file=cache_file)
    keys = ("lr", "pairs_per_text", "max_pairs", "batch")        # the user's fixed values (Phase 7H)
    return SetFitText(text_columns, model_key=embed_key, seed=seed, **{k: params[k] for k in keys if k in params})


def build(algorithm: str, params: dict, *, problem: str, text_columns: list[str], numeric: list[str],
          categorical: list[str], prep: dict, embed_key: str, seed: int, n_jobs: int, n_classes: int,
          cache_file: str | None = None, with_cleaner: bool = True) -> Pipeline:
    """with_cleaner=False during training: the prepared version is already clean (NER is slow)."""
    algo = ALGORITHMS[algorithm]
    sparse_text = algo.representation == "tfidf"
    transformers = [("text", _featurizer(algo, params, text_columns, embed_key, seed, cache_file), text_columns)]
    if numeric:
        # Naive Bayes needs non-negative inputs; sparse TF-IDF must not be centred
        scaler = MinMaxScaler() if algo.family == "bayes" else (MaxAbsScaler() if sparse_text else StandardScaler())
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scaler)]),
                             numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=EXTRA_MAX_CATEGORIES,
                                     sparse_output=sparse_text))]), categorical))
    features = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0 if sparse_text else 0.0)
    model = algo.make(problem, _model_params(params), seed, n_jobs, n_classes)
    cleaner = TextCleaner(text_columns, prep) if with_cleaner else "passthrough"
    return Pipeline([("clean", cleaner), ("features", features), ("model", model)])
