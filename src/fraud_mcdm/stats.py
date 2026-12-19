"""Statistical comparison on temporal blocks (Demšar, 2006) and block bootstrap intervals."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats

from .metrics import recall_at_k


def temporal_windows(n: int, n_windows: int = 10) -> list[np.ndarray]:
    """Indices of ``n_windows`` consecutive, (almost) equal-size windows of a time-ordered test set."""
    return [np.asarray(w) for w in np.array_split(np.arange(n), n_windows)]


def per_window(y_true, scores, windows, metric: Callable = recall_at_k, **kw) -> np.ndarray:
    """Metric computed inside each window (as if the team reviewed k % of that period)."""
    y, s = np.asarray(y_true), np.asarray(scores)
    return np.array([metric(y[w], s[w], **kw) for w in windows])


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(x: Sequence[float], y: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation (effect size for Wilcoxon)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def wilcoxon_vs(baseline: Sequence[float], others: dict[str, Sequence[float]]) -> list[dict]:
    """Paired two-sided Wilcoxon of each model against the baseline, with Holm correction."""
    rows = []
    for name, x in others.items():
        res = stats.wilcoxon(x, baseline, alternative="two-sided", method="exact", zero_method="wilcox")
        rows.append({"model": name, "statistic": float(res.statistic), "p": float(res.pvalue),
                     "mean_diff": float(np.mean(np.asarray(x) - np.asarray(baseline))),
                     "rank_biserial": rank_biserial(x, baseline)})
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = float(a)
    return rows


def friedman(blocks_by_model: dict[str, Sequence[float]]) -> dict:
    """Friedman test across models (columns) over blocks (rows) and Kendall's W."""
    names = list(blocks_by_model)
    data = np.column_stack([blocks_by_model[n] for n in names])
    res = stats.friedmanchisquare(*data.T)
    n, k = data.shape
    w = float(res.statistic / (n * (k - 1)))
    ranks = np.apply_along_axis(stats.rankdata, 1, -data).mean(axis=0)
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "kendall_w": w,
            "mean_rank": dict(zip(names, map(float, ranks)))}


def block_bootstrap_diff(y_true, scores_a, scores_b, block_ids, metric: Callable = recall_at_k,
                         n_boot: int = 2000, seed: int = 42, alpha: float = 0.05, **kw) -> dict:
    """Paired bootstrap CI of metric(a) - metric(b), resampling whole periods (days or hours)."""
    rng = np.random.default_rng(seed)
    y, a, b, g = map(np.asarray, (y_true, scores_a, scores_b, block_ids))
    groups = [np.flatnonzero(g == u) for u in np.unique(g)]
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        diffs.append(metric(y[idx], a[idx], **kw) - metric(y[idx], b[idx], **kw))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(metric(y, a, **kw) - metric(y, b, **kw)), "ci_low": float(lo), "ci_high": float(hi)}
