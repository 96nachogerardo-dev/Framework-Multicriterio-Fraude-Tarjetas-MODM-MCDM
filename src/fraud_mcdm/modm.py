"""Multi-objective stage (MODM): latency filter and Pareto front over a discrete set."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def pareto_mask(values: np.ndarray, benefit: Sequence[bool]) -> np.ndarray:
    """True for non-dominated rows.

    values  : (n_alternatives, n_criteria)
    benefit : True if larger is better for that criterion, False if smaller is better.
    A row is dominated if another row is at least as good in every criterion and
    strictly better in at least one.
    """
    v = np.asarray(values, dtype=float).copy()
    sign = np.where(np.asarray(benefit), 1.0, -1.0)
    v = v * sign                                   # now larger is better everywhere
    n = len(v)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        ge = np.all(v >= v[i], axis=1)
        gt = np.any(v > v[i], axis=1)
        if np.any(ge & gt):
            keep[i] = False
    return keep


def filter_and_front(df: pd.DataFrame, criteria: Sequence[dict], latency_col: str = "latency_p95_ms",
                     latency_max: float = 100.0) -> pd.DataFrame:
    """Discard configurations above the latency limit (U9) and keep the Pareto front.

    ``criteria`` is a list of {"name": column, "type": "benefit" | "cost"}.
    Returns the front with a column ``on_front`` = True.
    """
    ok = df[df[latency_col] <= latency_max].copy()
    if ok.empty:
        return ok.assign(on_front=pd.Series(dtype=bool))
    cols = [c["name"] for c in criteria]
    benefit = [c["type"] == "benefit" for c in criteria]
    mask = pareto_mask(ok[cols].to_numpy(), benefit)
    ok["on_front"] = mask
    return ok[ok["on_front"]].copy()
