"""
Numbers about anomaly scores, all measured, none invented:

- percentile(): raw score -> share of the fitted rows that are less unusual (0-1)
- label metrics (only when the user has a label): PR-AUC, ROC-AUC, precision@k
- stability / consensus (no label): do the scores agree with themselves and with other models?
- threshold suggestions from the real score distribution
- histogram for the threshold slider
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn import metrics as skm


QUANTILES = 1001
MAD_K = 3.5
MIN_SHARE, MAX_SHARE = 0.001, 0.2
HISTOGRAM_BINS = 40
LABEL_METRICS = ("pr_auc", "roc_auc", "precision_at_k")
NO_LABEL_METRICS = ("stability",)


# --- normalising ---------------------------------------------------------------------

def quantiles(fit_scores: np.ndarray) -> list[float]:
    """1001 quantiles of the fitted rows' raw scores: enough to rank new rows, small to save."""
    return np.quantile(np.asarray(fit_scores, dtype=float), np.linspace(0, 1, QUANTILES)).tolist()


def percentile(raw: np.ndarray, qs: list[float]) -> np.ndarray:
    grid = np.asarray(qs, dtype=float)
    position = np.searchsorted(grid, np.asarray(raw, dtype=float), side="right") - 1  # ties -> highest level
    return np.clip(position, 0, len(grid) - 1) / (len(grid) - 1)


# --- metrics with a label -----------------------------------------------------------

def label_metrics(y: np.ndarray, raw: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return {m: None for m in LABEL_METRICS} | {"positives": positives}
    k = positives
    top = np.argsort(-raw, kind="stable")[:k]
    return {"pr_auc": round(float(skm.average_precision_score(y, raw)), 6),
            "roc_auc": round(float(skm.roc_auc_score(y, raw)), 6),
            "precision_at_k": round(float(y[top].mean()), 6), "positives": positives}


def metric_value(metric: str, y: np.ndarray, raw: np.ndarray) -> float | None:
    return label_metrics(y, raw).get(metric)


def at_threshold(y: np.ndarray, raw: np.ndarray, threshold: float) -> dict:
    flagged = raw >= threshold
    y = np.asarray(y, dtype=int)
    tp = int((flagged & (y == 1)).sum())
    return {"flagged": int(flagged.sum()), "caught": tp, "positives": int(y.sum()),
            "precision": round(tp / flagged.sum(), 6) if flagged.any() else None,
            "recall": round(tp / y.sum(), 6) if y.any() else None}


# --- without a label ----------------------------------------------------------------

def rank_agreement(a: np.ndarray, b: np.ndarray) -> float:
    value = spearmanr(a, b).statistic
    return 0.0 if value is None or not np.isfinite(value) else float(value)


def stability(score_sets: list[np.ndarray]) -> tuple[float, float]:
    """Mean and std of the pairwise rank agreement of scores from models fit on different subsamples."""
    pairs = [rank_agreement(score_sets[i], score_sets[j])
             for i in range(len(score_sets)) for j in range(i + 1, len(score_sets))]
    return float(np.mean(pairs)), float(np.std(pairs))


def consensus(scores: dict[str, np.ndarray]) -> dict[str, float]:
    """Each model's rank agreement with the average rank of the OTHER models (needs 2+ models)."""
    if len(scores) < 2:
        return {}
    ranks = {k: np.argsort(np.argsort(v)) / max(len(v) - 1, 1) for k, v in scores.items()}
    out = {}
    for key in scores:
        others = np.mean([r for k, r in ranks.items() if k != key], axis=0)
        out[key] = round(rank_agreement(ranks[key], others), 6)
    return out


# --- thresholds ----------------------------------------------------------------------

def threshold_for_share(raw: np.ndarray, share: float) -> float:
    return float(np.quantile(raw, 1 - share))


def share_for_threshold(raw: np.ndarray, threshold: float) -> float:
    return float((raw >= threshold).mean())


def _clip_share(share: float) -> float:
    return float(min(max(share, MIN_SHARE), MAX_SHARE))


def suggest(raw: np.ndarray, expected_share: float) -> dict:
    """
    Three readings of the same distribution; the suggestion is the biggest natural gap near the
    expected share (unusual rows often stand apart), else the expected share itself.
    """
    raw = np.asarray(raw, dtype=float)
    n = len(raw)
    expected = _clip_share(expected_share)
    median = float(np.median(raw))
    mad = float(np.median(np.abs(raw - median)) * 1.4826)
    options = [{"rule": "expected", "share": round(expected, 6), "threshold": threshold_for_share(raw, expected),
                "reason": f"the expected share of unusual rows ({expected:.1%})"}]
    if mad > 0:
        cut = median + MAD_K * mad
        share = share_for_threshold(raw, cut)
        if MIN_SHARE <= share <= MAX_SHARE:
            options.append({"rule": "robust", "share": round(share, 6), "threshold": cut,
                            "reason": f"scores more than {MAD_K} robust deviations above the median"})
    ordered = np.sort(raw)[::-1]
    low, high = max(int(n * expected / 2), 1), min(int(n * expected * 2), n - 1)
    gap = None
    if high > low and mad > 0:
        diffs = ordered[low - 1:high] - ordered[low:high + 1]
        i = int(np.argmax(diffs))
        if diffs[i] > mad:  # a real jump, not noise
            count = low + i
            gap = {"rule": "gap", "share": round(count / n, 6),
                   "threshold": float((ordered[count - 1] + ordered[count]) / 2),
                   "reason": f"the biggest jump in scores near the expected share ({count:,} rows stand apart)"}
            options.append(gap)
    chosen = gap or options[0]
    return {"suggested": chosen, "options": options, "median": median, "mad": mad}


def histogram(raw: np.ndarray, bins: int = HISTOGRAM_BINS) -> dict:
    counts, edges = np.histogram(np.asarray(raw, dtype=float), bins=bins)
    return {"counts": counts.astype(int).tolist(), "edges": [round(float(e), 6) for e in edges]}


def share_table(raw: np.ndarray) -> list[dict]:
    """Threshold for each share the slider offers, so the UI can show counts without a round trip."""
    shares = [0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2]
    return [{"share": s, "threshold": round(threshold_for_share(raw, s), 6),
             "rows": int((raw >= threshold_for_share(raw, s)).sum())} for s in shares]
