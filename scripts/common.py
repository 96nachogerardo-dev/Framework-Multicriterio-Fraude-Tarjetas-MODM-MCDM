"""Helpers shared by the numbered scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud_mcdm.pipeline import Arrays  # noqa: E402


def processed_path(dataset: str) -> Path:
    return ROOT / "data" / "processed" / f"{dataset}.npz"


def load_arrays(dataset: str, with_test: bool = False) -> Arrays:
    z = np.load(processed_path(dataset), allow_pickle=True)
    A = Arrays(z["X_train"], z["X_val"], z["y_train"], z["y_val"], z["X_train_s"], z["X_val_s"],
               list(z["feature_names"]))
    if with_test:
        A.X_test, A.X_test_s, A.y_test = z["X_test"], z["X_test_s"], z["y_test"]
        A.t_test = z["t_test"]
    return A


def results_dir(dataset: str) -> Path:
    d = ROOT / "results" / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def dump(obj, path: Path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv), encoding="utf-8")
