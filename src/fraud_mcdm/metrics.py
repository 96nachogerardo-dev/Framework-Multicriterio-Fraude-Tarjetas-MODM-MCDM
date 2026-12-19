"""Capacity-aware metrics, latency and explanation stability."""
from __future__ import annotations

import time
from itertools import combinations
from typing import Callable, Iterable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score


def _top_k_mask(scores: np.ndarray, k: float) -> np.ndarray:
    """Boolean mask of the ceil(k * n) highest-scored transactions (ties broken by order)."""
    scores = np.asarray(scores, dtype=float)
    n_review = int(np.ceil(k * len(scores)))
    mask = np.zeros(len(scores), dtype=bool)
    if n_review > 0:
        idx = np.argsort(-scores, kind="mergesort")[:n_review]
        mask[idx] = True
    return mask


def recall_at_k(y_true: Sequence[int], scores: Sequence[float], k: float = 0.01) -> float:
    """Share of all frauds that fall within the k % of transactions with the highest score."""
    y = np.asarray(y_true).astype(bool)
    if y.sum() == 0:
        return float("nan")
    mask = _top_k_mask(scores, k)
    return float((y & mask).sum() / y.sum())


def precision_at_k(y_true: Sequence[int], scores: Sequence[float], k: float = 0.01) -> float:
    """Share of frauds among the reviewed transactions (top k %)."""
    y = np.asarray(y_true).astype(bool)
    mask = _top_k_mask(scores, k)
    return float((y & mask).sum() / max(mask.sum(), 1))


def max_recall_at_k(y_true: Sequence[int], k: float = 0.01) -> float:
    """Ceiling of recall@k: min(1, ceil(k * n) / number of frauds)."""
    y = np.asarray(y_true).astype(bool)
    return float(min(1.0, np.ceil(k * len(y)) / max(y.sum(), 1)))


def fpr_at_recall(y_true: Sequence[int], scores: Sequence[float], target_recall: float = 0.5) -> float:
    """False positive rate at the lowest threshold that detects ``target_recall`` of fraud (FPR@R50)."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    needed = int(np.ceil(target_recall * y.sum()))
    if needed == 0:
        return 0.0
    cut = int(np.argmax(tp >= needed))           # first position reaching the target recall
    thr = s[order][cut]
    flagged = s >= thr                            # include ties at the threshold
    fp = (flagged & ~y).sum()
    tn = (~flagged & ~y).sum()
    return float(fp / max(fp + tn, 1))


def auc_pr(y_true: Sequence[int], scores: Sequence[float]) -> float:
    return float(average_precision_score(y_true, scores))


def evaluate_scores(y_true, scores, k: float = 0.01, target_recall: float = 0.5) -> dict:
    """All detection metrics used by the framework for one set of scores."""
    return {
        "recall_at_k": recall_at_k(y_true, scores, k),
        "precision_at_k": precision_at_k(y_true, scores, k),
        "max_recall_at_k": max_recall_at_k(y_true, k),
        "fpr_at_r50": fpr_at_recall(y_true, scores, target_recall),
        "auc_pr": auc_pr(y_true, scores),
    }


def latency_p95_ms(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray,
                   n: int = 1000, warmup: int = 100, seed: int = 0) -> float:
    """p95 inference latency (ms) scoring ONE transaction at a time, after a warm-up."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    idx = rng.integers(0, len(X), size=n + warmup)
    times = []
    for j, i in enumerate(idx):
        row = X[i:i + 1]
        t0 = time.perf_counter()
        predict(row)
        dt = (time.perf_counter() - t0) * 1000
        if j >= warmup:
            times.append(dt)
    return float(np.percentile(times, 95))


def top_features(shap_values: np.ndarray, feature_names: Sequence[str], top: int = 10) -> set:
    """Names of the ``top`` features with the largest mean |SHAP|."""
    imp = np.abs(np.asarray(shap_values)).mean(axis=0)
    order = np.argsort(-imp, kind="mergesort")[:top]
    return {feature_names[i] for i in order}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def shap_stability(top_sets: Iterable[set]) -> float:
    """Mean Jaccard index between the top-feature sets of every pair of seeds (U10 >= 0.60)."""
    sets = list(top_sets)
    pairs = list(combinations(sets, 2))
    if not pairs:
        return float("nan")
    return float(np.mean([jaccard(a, b) for a, b in pairs]))
