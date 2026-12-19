"""Generation of the configuration space (7 algorithms x 2 imbalance treatments x 12 settings)."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import yaml


def load_space(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _sample_param(rng: np.random.Generator, spec: dict):
    low, high = spec["low"], spec["high"]
    if spec.get("type") == "int":
        step = spec.get("step", 1)
        values = np.arange(low, high + 1, step)
        return int(rng.choice(values))
    if spec.get("log"):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return float(rng.uniform(low, high))


def settings_for(name: str, spec: dict, n: int, rng: np.random.Generator) -> list[dict]:
    """``n`` hyperparameter settings for one algorithm (full grid if it has exactly n points)."""
    if "grid" in spec:
        keys = list(spec["grid"])
        combos = [dict(zip(keys, v)) for v in itertools.product(*(spec["grid"][k] for k in keys))]
        if len(combos) == n:
            return combos
        if len(combos) < n:
            raise ValueError(f"{name}: grid has {len(combos)} points, fewer than {n}")
        idx = rng.choice(len(combos), size=n, replace=False)
        return [combos[i] for i in sorted(idx)]
    out = []
    for _ in range(n):
        out.append({k: _sample_param(rng, s) for k, s in spec["space"].items()})
    return out


def generate_configurations(space: dict) -> list[dict]:
    """Full list of configurations with a stable ``config_id``.

    The same hyperparameter settings are used with both imbalance treatments, so the
    treatment effect is paired within each algorithm.
    """
    rng = np.random.default_rng(space["seed"])
    n = space["n_settings"]
    configs = []
    for algo, spec in space["algorithms"].items():
        for s_idx, params in enumerate(settings_for(algo, spec, n, rng)):
            for imb in space["imbalance"]:
                configs.append({
                    "config_id": f"{algo}__{imb}__{s_idx:02d}",
                    "algorithm": algo,
                    "family": spec["family"],
                    "imbalance": imb,
                    "setting": s_idx,
                    "params": params,
                })
    return configs
