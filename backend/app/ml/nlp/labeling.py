"""
LLM-assisted labelling helpers (deterministic parts).

- pick_sample(): a diverse sample to label: KMeans on the text vectors, then rows spread over
  every cluster, so rare kinds of text are in the sample too.
- agreement(): after the human review, how many LLM suggestions the human kept (measured).
The LLM only suggests; a label reaches training only after the human approved it.
"""

import numpy as np
from sklearn.cluster import KMeans


SAMPLE_SIZE = 200
MIN_LABELLED = 30
MAX_CLASSES = 20
MIN_CLASSES = 2
UNSURE = "unsure"
MAX_CHARS = 300   # characters of one text sent to the LLM
CLUSTERS = 20


def pick_sample(vectors: np.ndarray, size: int, seed: int) -> list[int]:
    n = len(vectors)
    if n <= size:
        return list(range(n))
    k = min(CLUSTERS, size)
    labels = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(vectors)
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(np.flatnonzero(labels == c))) for c in range(k)]
    picked: list[int] = []
    while len(picked) < size:  # round robin over clusters
        progressed = False
        for pool in pools:
            if pool and len(picked) < size:
                picked.append(int(pool.pop()))
                progressed = True
        if not progressed:
            break
    return sorted(picked)


def agreement(suggested: dict[str, str], final: dict[str, str]) -> dict:
    """Share of rows where the human kept the LLM's label (rows the LLM marked unsure don't count)."""
    judged = [r for r, s in suggested.items() if s and s != UNSURE and r in final]
    kept = sum(1 for r in judged if final[r] == suggested[r])
    return {"compared": len(judged), "kept": kept,
            "agreement": round(kept / len(judged), 4) if judged else None,
            "unsure": sum(1 for s in suggested.values() if s == UNSURE)}
