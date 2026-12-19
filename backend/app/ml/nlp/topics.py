"""
Topic discovery without labels, and extractive summaries.

vectors -> KMeans for k = 3..15 -> cosine silhouette per k (measured) -> for every k: sizes,
top words (class-based TF-IDF) and the most typical texts (closest to the topic centre).
Nothing here is generated: the words and sentences are the user's own text.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from app.ml.nlp.featurize import EmbeddingText, TfidfText


K_MIN, K_MAX = 3, 15
MIN_PER_TOPIC = 10
SCAN_SAMPLE = 20_000
SILHOUETTE_SAMPLE = 5_000
TOP_WORDS = 10
EXAMPLES = 5
SNIPPET = 300
SVD_COMPONENTS = 100


def featurizer(text_columns: list[str], embed_key: str | None, cache_file: str | None = None) -> Pipeline:
    """Embeddings when the model is installed; otherwise TF-IDF reduced to dense meaning-ish axes."""
    if embed_key:
        return Pipeline([("embed", EmbeddingText(text_columns, model_key=embed_key, cache_file=cache_file))])
    return Pipeline([("tfidf", TfidfText(text_columns, ngram_max=2, min_df=2)),
                     ("svd", TruncatedSVD(n_components=SVD_COMPONENTS, random_state=0)),
                     ("norm", Normalizer())])


def k_range(rows: int) -> list[int]:
    top = min(K_MAX, rows // MIN_PER_TOPIC)
    return list(range(K_MIN, top + 1))


def scan(vectors: np.ndarray, seed: int, should_stop=lambda: None) -> list[dict]:
    """Silhouette (cosine) for every k, on a sample; real numbers, higher = clearer topics."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vectors), size=min(SCAN_SAMPLE, len(vectors)), replace=False)
    sample = vectors[idx]
    out = []
    for k in k_range(len(vectors)):
        if should_stop():
            break
        labels = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(sample)
        size = min(SILHOUETTE_SAMPLE, len(sample))
        score = silhouette_score(sample, labels, metric="cosine", sample_size=size, random_state=seed)
        out.append({"k": k, "silhouette": round(float(score), 4),
                    "smallest_share": round(float(np.bincount(labels).min() / len(labels)), 4)})
    return out


def suggest_k(results: list[dict]) -> int:
    """Best silhouette; among near-ties (within 0.01) the smaller k is easier to read."""
    best = max(r["silhouette"] for r in results)
    return min(r["k"] for r in results if r["silhouette"] >= best - 0.01)


def top_words(texts: pd.Series, labels: np.ndarray, k: int) -> dict[int, list[str]]:
    """Class-based TF-IDF: words frequent in one topic and rare in the others."""
    joined = [" ".join(texts[labels == t].astype(str).tolist()) for t in range(k)]
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, max_features=50_000,
                          token_pattern=r"(?u)\b[^\W\d_][^\W\d_]+\b")
    try:
        counts = vec.fit_transform(joined).toarray().astype(float)
    except ValueError:  # only stopwords
        return {t: [] for t in range(k)}
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    avg = counts.sum() / k
    idf = np.log(1 + avg / np.maximum(counts.sum(axis=0), 1))
    score = tf * idf
    names = vec.get_feature_names_out()
    return {t: [str(names[i]) for i in np.argsort(score[t])[::-1][:TOP_WORDS] if score[t][i] > 0] for t in range(k)}


def typical(vectors: np.ndarray, labels: np.ndarray, centers: np.ndarray, texts: pd.Series,
            n: int = EXAMPLES) -> dict[int, list[str]]:
    """The texts closest to each topic's centre: an extractive summary in the user's own words."""
    out = {}
    for t in range(len(centers)):
        members = np.flatnonzero(labels == t)
        if not len(members):
            out[t] = []
            continue
        dist = np.linalg.norm(vectors[members] - centers[t], axis=1)
        out[t] = [str(texts.iloc[i])[:SNIPPET] for i in members[np.argsort(dist)[:n]]]
    return out


def describe(vectors: np.ndarray, texts: pd.Series, k: int, seed: int) -> dict:
    """The full topic set for one k: model, labels per row and one card per topic."""
    model = KMeans(n_clusters=k, n_init=8, random_state=seed).fit(vectors)
    labels = model.labels_
    words = top_words(texts, labels, k)
    examples = typical(vectors, labels, model.cluster_centers_, texts)
    sizes = np.bincount(labels, minlength=k)
    cards = [{"topic": t, "size": int(sizes[t]), "share": round(float(sizes[t] / len(labels)), 4),
              "top_words": words[t], "examples": examples[t],
              "default_name": ", ".join(words[t][:3]) or f"Topic {t + 1}"} for t in range(k)]
    cards.sort(key=lambda c: -c["size"])
    return {"model": model, "labels": labels, "cards": cards}


def representative_by_group(vectors: np.ndarray, groups: np.ndarray, texts: pd.Series, names: list,
                            n: int = 3) -> dict[str, list[str]]:
    """Extractive summary per class: the texts closest to the class centre."""
    out = {}
    for code, name in enumerate(names):
        members = np.flatnonzero(groups == code)
        if not len(members):
            continue
        center = vectors[members].mean(axis=0)
        dist = np.linalg.norm(vectors[members] - center, axis=1)
        out[str(name)] = [str(texts.iloc[i])[:SNIPPET] for i in members[np.argsort(dist)[:n]]]
    return out
