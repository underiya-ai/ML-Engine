"""
Images without labels: groups of similar images (K-Means on the backbone features, k chosen
by cosine silhouette), the most unusual images (far from their nearest neighbours), and the
images closest to each group's centre (what the group looks like).
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


K_RANGE = (2, 12)
SILHOUETTE_SAMPLE = 5_000
OUTLIER_NEIGHBOURS = 5
DEFAULT_OUTLIER_SHARE = 0.02
EXAMPLES = 6


def scan(vectors: np.ndarray, seed: int) -> list[dict]:
    """Silhouette (cosine) for every k that fits the data; higher = clearer groups."""
    n = len(vectors)
    rows = []
    for k in range(K_RANGE[0], min(K_RANGE[1], n - 1) + 1):
        labels = KMeans(k, n_init=4, random_state=seed).fit_predict(vectors)
        if len(set(labels)) < 2:
            continue
        size = min(n, SILHOUETTE_SAMPLE)
        score = silhouette_score(vectors, labels, metric="cosine", sample_size=size, random_state=seed)
        rows.append({"k": k, "silhouette": round(float(score), 4), "sizes": np.bincount(labels).tolist()})
    return rows


def suggested_k(rows: list[dict]) -> int | None:
    return max(rows, key=lambda r: (r["silhouette"], -r["k"]))["k"] if rows else None


def clusters(vectors: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, KMeans]:
    model = KMeans(k, n_init=8, random_state=seed).fit(vectors)
    return model.labels_, model


def representatives(vectors: np.ndarray, labels: np.ndarray, model: KMeans, per_group: int = EXAMPLES) -> dict:
    """group -> row positions closest to its centre (typical images first)."""
    out = {}
    for group in range(model.n_clusters):
        idx = np.flatnonzero(labels == group)
        if not len(idx):
            continue
        distance = np.linalg.norm(vectors[idx] - model.cluster_centers_[group], axis=1)
        out[group] = [int(i) for i in idx[np.argsort(distance)[:per_group]]]
    return out


def outlier_scores(vectors: np.ndarray, neighbours: int = OUTLIER_NEIGHBOURS) -> np.ndarray:
    """Mean cosine distance to the nearest neighbours (higher = more unusual), chunked for memory."""
    n = len(vectors)
    k = min(neighbours, n - 1)
    if k < 1:
        return np.zeros(n)
    scores = np.empty(n)
    for start in range(0, n, 1_024):
        sims = vectors[start:start + 1_024] @ vectors.T
        for r in range(len(sims)):
            sims[r, start + r] = -np.inf                 # not its own neighbour
        top = np.partition(sims, -k, axis=1)[:, -k:]
        scores[start:start + 1_024] = 1 - top.mean(axis=1)
    return scores


def outlier_flags(scores: np.ndarray, share: float) -> np.ndarray:
    count = int(round(len(scores) * share))
    flags = np.zeros(len(scores), dtype=bool)
    if count:
        flags[np.argsort(-scores)[:count]] = True
    return flags
