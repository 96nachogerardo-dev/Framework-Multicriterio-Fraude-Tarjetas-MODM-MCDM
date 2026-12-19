"""Step 8 - single evaluation of the frozen configurations on the TEST partition (5 seeds, averaged).

IEEE-CIS: recall@1 % in 10 consecutive temporal windows, paired Wilcoxon + Holm (HG, HE1, HE2-A),
          Friedman across families (HE3).
ULB:      paired block-bootstrap intervals (resampling hours) instead of the tests.

Usage:  python scripts/04_test.py --dataset ieee_cis
Output: results/<dataset>/test_report.json
Run it ONCE, after selection.json has been committed (the test set must be used only once).
"""
import argparse
import json

import numpy as np

from common import ROOT, dump, load_arrays, results_dir
from fraud_mcdm.config_space import generate_configurations, load_space
from fraud_mcdm.metrics import evaluate_scores
from fraud_mcdm.pipeline import _xy, fit_one
from fraud_mcdm.stats import block_bootstrap_diff, friedman, per_window, temporal_windows, wilcoxon_vs

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["ieee_cis", "ulb"])
args = ap.parse_args()

space = load_space(ROOT / "configs" / "search_space.yaml")
ev = space["evaluation"]
out = results_dir(args.dataset)
sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
frozen = sel["frozen"]
configs = {c["config_id"]: c for c in generate_configurations(space)}
A = load_arrays(args.dataset, with_test=True)

targets = dict(frozen["best_per_algorithm"])
for role in ("optimal", "robust", "max_auc_pr"):
    if frozen.get(role):
        targets[role] = frozen[role]

scores = {}
for name, cid in targets.items():
    runs = []
    for sd in ev["seeds"]:
        model, _ = fit_one(configs[cid], A, sd)
        runs.append(model.score(_xy(model, A, "test")))
    scores[name] = np.mean(runs, axis=0)

k = ev["k"]
report = {"targets": targets,
          "overall": {n: evaluate_scores(A.y_test, s, k, ev["recall_for_fpr"]) for n, s in scores.items()}}
for kk in ev["k_sensitivity"]:
    report[f"sensitivity_k_{kk}"] = {n: evaluate_scores(A.y_test, s, kk)["recall_at_k"] for n, s in scores.items()}

if args.dataset == "ieee_cis":
    W = temporal_windows(len(A.y_test), ev["n_windows"])
    win = {n: per_window(A.y_test, s, W, k=k) for n, s in scores.items()}
    base = win["logreg"]
    report["windows_recall_at_k"] = {n: v.tolist() for n, v in win.items()}
    if "optimal" in win:
        report["HG"] = wilcoxon_vs(base, {"optimal": win["optimal"]})
    report["HE1"] = wilcoxon_vs(base, {a: win[a] for a in ("xgboost", "lightgbm") if a in win})
    report["HE2_A"] = wilcoxon_vs(base, {a: win[a] for a in ("mlp", "tabnet", "ft_transformer") if a in win})
    # each family is represented by its best algorithm IN VALIDATION (never chosen on test)
    import pandas as pd
    gen = pd.read_csv(out / "generation.csv").set_index("config_id")
    val_recall = {a: gen.loc[cid, "recall_at_k"] for a, cid in frozen["best_per_algorithm"].items()}
    fam_best = {"linear": "logreg",
                "trees": max(("random_forest", "xgboost", "lightgbm"), key=val_recall.get),
                "deep_learning": max(("mlp", "tabnet", "ft_transformer"), key=val_recall.get)}
    report["HE3"] = {"family_representatives": fam_best,
                     **friedman({f: win[a] for f, a in fam_best.items()})}

# bootstrap blocks = whole periods: days in IEEE-CIS (TransactionDT, seconds), hours in ULB (Time, seconds)
period = 86400 if args.dataset == "ieee_cis" else 3600
blocks = (np.asarray(A.t_test) // period).astype(int)

report["HE2_B"] = {f"{d}_vs_{t}": block_bootstrap_diff(A.y_test, scores[d], scores[t], blocks, k=k)
                   for d in ("mlp", "tabnet", "ft_transformer") for t in ("xgboost", "lightgbm")
                   if d in scores and t in scores}
dump(report, out / "test_report.json")
print(f"test report -> results/{args.dataset}/test_report.json")
