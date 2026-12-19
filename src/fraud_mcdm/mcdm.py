"""Multi-criteria stage (MCDM): AHP weights, TOPSIS ranking and weight sensitivity."""
from __future__ import annotations

from typing import Sequence

import numpy as np

# Saaty's random consistency index (n = 1..10)
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def matrix_from_upper(upper: Sequence[float], n: int) -> np.ndarray:
    """Reciprocal pairwise matrix from its upper triangle, row by row (a_12, a_13, ..., a_(n-1)n)."""
    a = np.ones((n, n))
    it = iter(upper)
    for i in range(n):
        for j in range(i + 1, n):
            a[i, j] = float(next(it))
            a[j, i] = 1.0 / a[i, j]
    return a


def load_judgments(path, n: int = 4) -> tuple[np.ndarray, str]:
    """Aggregated pairwise matrix from ``configs/ahp_judgments.yaml`` and its declared source."""
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mats = [matrix_from_upper(list(e["upper"].values()), n) for e in cfg["experts"]]
    return aggregate_judgments(mats), cfg.get("source", "unknown")


def aggregate_judgments(matrices: Sequence[np.ndarray]) -> np.ndarray:
    """Element-wise geometric mean of several experts' pairwise matrices."""
    stack = np.stack([np.asarray(m, dtype=float) for m in matrices])
    return np.exp(np.log(stack).mean(axis=0))


def ahp_weights(pairwise: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Principal-eigenvector weights, consistency index CI and consistency ratio CR.

    The judgments are acceptable if CR < 0.10 (Saaty, 2008).
    """
    a = np.asarray(pairwise, dtype=float)
    n = a.shape[0]
    if a.shape != (n, n) or not np.allclose(a * a.T, 1.0, atol=1e-6):
        raise ValueError("pairwise matrix must be square and reciprocal (a_ij * a_ji = 1)")
    vals, vecs = np.linalg.eig(a)
    i = int(np.argmax(vals.real))
    w = np.abs(vecs[:, i].real)
    w = w / w.sum()
    lam = float(vals[i].real)
    ci = (lam - n) / (n - 1) if n > 2 else 0.0
    ri = RANDOM_INDEX.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return w, float(ci), float(cr)


def topsis(matrix: np.ndarray, weights: Sequence[float], benefit: Sequence[bool]) -> np.ndarray:
    """TOPSIS closeness coefficient (higher = better) with vector normalization."""
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    norm = np.sqrt((x ** 2).sum(axis=0))
    norm[norm == 0] = 1.0
    v = x / norm * w
    b = np.asarray(benefit, dtype=bool)
    ideal = np.where(b, v.max(axis=0), v.min(axis=0))
    worst = np.where(b, v.min(axis=0), v.max(axis=0))
    d_pos = np.sqrt(((v - ideal) ** 2).sum(axis=1))
    d_neg = np.sqrt(((v - worst) ** 2).sum(axis=1))
    denom = d_pos + d_neg
    denom[denom == 0] = 1.0
    return d_neg / denom


def rank_from_scores(scores: np.ndarray) -> np.ndarray:
    """1 = best (ties share the best rank)."""
    s = np.asarray(scores, dtype=float)
    return np.array([1 + int(np.sum(s > si + 1e-12)) for si in s])


def perturbed_weights(base: Sequence[float], n: int = 2000, delta: float = 0.20, seed: int = 42) -> np.ndarray:
    """``n`` weight vectors: each weight multiplied by U(1 - delta, 1 + delta), then renormalized."""
    rng = np.random.default_rng(seed)
    base = np.asarray(base, dtype=float)
    factors = rng.uniform(1 - delta, 1 + delta, size=(n, len(base)))
    w = base * factors
    return w / w.sum(axis=1, keepdims=True)


def sensitivity(matrix: np.ndarray, base_weights: Sequence[float], benefit: Sequence[bool],
                n: int = 2000, delta: float = 0.20, seed: int = 42) -> dict:
    """Share of weight scenarios in which each alternative ranks first, plus extra checks.

    Returns a dict with:
      first_share       : array, share of the ``n`` scenarios where each alternative is first
      robust_index      : alternative with the largest share (robust configuration)
      optimal_index     : first alternative under the base weights (optimal configuration)
      equal_weights_top : first alternative with equal weights
      leave_one_out_reversals : number of removals that change the order of the remaining alternatives
    """
    x = np.asarray(matrix, dtype=float)
    base = np.asarray(base_weights, dtype=float)
    firsts = np.zeros(len(x))
    for w in perturbed_weights(base, n, delta, seed):
        firsts[int(np.argmax(topsis(x, w, benefit)))] += 1
    share = firsts / n
    base_scores = topsis(x, base, benefit)
    eq_scores = topsis(x, np.ones_like(base), benefit)
    reversals = 0
    base_order = list(np.argsort(-base_scores, kind="mergesort"))
    if len(x) > 2:
        for j in range(len(x)):
            keep = [i for i in range(len(x)) if i != j]
            s = topsis(x[keep], base, benefit)
            new_order = [keep[i] for i in np.argsort(-s, kind="mergesort")]
            if new_order != [i for i in base_order if i != j]:
                reversals += 1
    return {
        "first_share": share,
        "robust_index": int(np.argmax(share)),
        "optimal_index": int(np.argmax(base_scores)),
        "equal_weights_top": int(np.argmax(eq_scores)),
        "leave_one_out_reversals": reversals,
    }
