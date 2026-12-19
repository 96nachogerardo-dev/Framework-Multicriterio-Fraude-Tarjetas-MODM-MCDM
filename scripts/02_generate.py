"""Step 2 - train the 168 configurations once (seed 11) and measure them on validation.

Usage:  python scripts/02_generate.py --dataset ieee_cis [--algorithms logreg xgboost ...] [--pilot 0.1]
Output: results/<dataset>/generation.csv  (168 rows, no missing values expected)
"""
import argparse

import numpy as np

from common import ROOT, load_arrays, results_dir
from fraud_mcdm.config_space import generate_configurations, load_space
from fraud_mcdm.pipeline import generate

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["ieee_cis", "ulb"])
ap.add_argument("--algorithms", nargs="*", help="subset of algorithms (default: all seven)")
ap.add_argument("--pilot", type=float, default=None,
                help="fraction of the TRAINING data for a pilot run (step 3 of the protocol)")
ap.add_argument("--latency-n", type=int, default=None, help="override evaluation.latency_n (quick tests)")
args = ap.parse_args()

space = load_space(ROOT / "configs" / "search_space.yaml")
ev = space["evaluation"]
configs = generate_configurations(space)
if args.algorithms:
    configs = [c for c in configs if c["algorithm"] in args.algorithms]

A = load_arrays(args.dataset)
if args.pilot:
    n = int(len(A.y_train) * args.pilot)
    A.X_train, A.X_train_s, A.y_train = A.X_train[-n:], A.X_train_s[-n:], A.y_train[-n:]

df = generate(configs, A, seed=ev["seeds"][0], k=ev["k"], target_recall=ev["recall_for_fpr"],
              latency_n=args.latency_n or ev["latency_n"])
name = "generation_pilot.csv" if args.pilot else "generation.csv"
df.to_csv(results_dir(args.dataset) / name, index=False)
print(f"{len(df)} configurations -> results/{args.dataset}/{name}")
