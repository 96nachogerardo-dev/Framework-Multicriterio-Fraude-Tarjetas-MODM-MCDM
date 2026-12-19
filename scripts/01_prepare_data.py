"""Step 1 - verify files, remove exact duplicates, chronological 60/20/20 split, leakage-safe preprocessing.

Usage:  python scripts/01_prepare_data.py --dataset ieee_cis   (or ulb)
Output: data/processed/<dataset>.npz and results/<dataset>/split_report.json
"""
import argparse

import numpy as np

from common import ROOT, dump, processed_path, results_dir
from fraud_mcdm.data import DATASETS, Preprocessor, chronological_split, file_sha256, load_raw

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["ieee_cis", "ulb"])
ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
args = ap.parse_args()

raw = load_raw(args.dataset, args.raw_dir)
split = chronological_split(raw, args.dataset)

pre = Preprocessor(args.dataset, scale=False).fit(split.train)
pre_s = Preprocessor(args.dataset, scale=True).fit(split.train)
out = {
    "X_train": pre.transform(split.train), "X_val": pre.transform(split.val), "X_test": pre.transform(split.test),
    "X_train_s": pre_s.transform(split.train), "X_val_s": pre_s.transform(split.val),
    "X_test_s": pre_s.transform(split.test),
    "y_train": pre.labels(split.train), "y_val": pre.labels(split.val), "y_test": pre.labels(split.test),
    "feature_names": np.array(pre.feature_names, dtype=object),
    "t_test": split.test[DATASETS[args.dataset][1]].to_numpy(),   # seconds; used for bootstrap blocks
}
processed_path(args.dataset).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(processed_path(args.dataset), **out)

checksums = {p.name: file_sha256(p) for p in sorted((ROOT / "data" / "raw").rglob("*.csv"))}
dump({**split.report, "n_features": len(pre.feature_names), "sha256": checksums},
     results_dir(args.dataset) / "split_report.json")
print(split.report)
