"""Loading, chronological split and leakage-safe preprocessing."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = {
    # name: (label column, time column, identifier columns to drop)
    "ieee_cis": ("isFraud", "TransactionDT", ["TransactionID"]),
    "ulb": ("Class", "Time", []),
}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(name: str, raw_dir: str | Path) -> pd.DataFrame:
    """Read the original Kaggle files (not redistributed in this repository)."""
    raw_dir = Path(raw_dir)
    if name == "ieee_cis":
        tr = pd.read_csv(raw_dir / "ieee-fraud-detection" / "train_transaction.csv")
        idf = pd.read_csv(raw_dir / "ieee-fraud-detection" / "train_identity.csv")
        return tr.merge(idf, on="TransactionID", how="left")
    if name == "ulb":
        return pd.read_csv(raw_dir / "creditcard.csv")
    raise ValueError(name)


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    report: dict = field(default_factory=dict)


def chronological_split(df: pd.DataFrame, name: str, fractions=(0.6, 0.2, 0.2)) -> Split:
    """Remove exact duplicates, sort by time and cut 60/20/20 (oldest -> newest)."""
    label, tcol, ids = DATASETS[name]
    n0 = len(df)
    feature_cols = [c for c in df.columns if c not in ids]
    dup = df.duplicated(subset=feature_cols, keep="first")
    df = df.loc[~dup].sort_values(tcol, kind="mergesort").reset_index(drop=True)
    n = len(df)
    a = int(round(fractions[0] * n))
    b = int(round((fractions[0] + fractions[1]) * n))
    parts = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    report = {
        "rows_raw": n0,
        "exact_duplicates_removed": int(dup.sum()),
        "rows": n,
        **{f"{p}_rows": len(x) for p, x in zip(("train", "val", "test"), parts)},
        **{f"{p}_frauds": int(x[label].sum()) for p, x in zip(("train", "val", "test"), parts)},
    }
    return Split(*[x.reset_index(drop=True) for x in parts], report=report)


class Preprocessor:
    """Fitted on TRAINING data only, then applied to validation and test (leakage control L1).

    - drops identifiers, the label and (by default) the raw time column
    - categorical columns: ordinal codes learned on training; unseen -> -1
    - numeric columns: median imputation; optional standardization (for linear and neural models)
    """

    def __init__(self, name: str, scale: bool = False, keep_time: bool = False):
        self.name, self.scale, self.keep_time = name, scale, keep_time

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        label, tcol, ids = DATASETS[self.name]
        drop = set(ids) | {label} | (set() if self.keep_time else {tcol})
        cols = [c for c in df.columns if c not in drop]
        self.cat_cols = [c for c in cols if df[c].dtype == object]
        self.num_cols = [c for c in cols if c not in self.cat_cols]
        self.categories = {c: {v: i for i, v in enumerate(pd.unique(df[c].dropna()))} for c in self.cat_cols}
        self.medians = df[self.num_cols].median()
        x = df[self.num_cols].fillna(self.medians)
        self.mean = x.mean()
        self.std = x.std().replace(0, 1.0)
        self.feature_names = self.num_cols + self.cat_cols
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.num_cols].fillna(self.medians)
        if self.scale:
            x = (x - self.mean) / self.std
        cats = pd.DataFrame({c: df[c].map(self.categories[c]).fillna(-1) for c in self.cat_cols},
                            index=df.index)
        return np.hstack([x.to_numpy(dtype=np.float32), cats.to_numpy(dtype=np.float32)])

    def labels(self, df: pd.DataFrame) -> np.ndarray:
        return df[DATASETS[self.name][0]].to_numpy(dtype=np.int8)
