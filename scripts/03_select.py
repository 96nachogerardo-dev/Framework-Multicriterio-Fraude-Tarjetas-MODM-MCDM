"""Steps 5-7 - latency filter + Pareto front (MODM), 5-seed retraining with SHAP stability,
AHP weights, TOPSIS ranking and weight sensitivity (MCDM). Freezes the selected configurations.

Usage:  python scripts/03_select.py --dataset ieee_cis
Output: results/<dataset>/front.csv, front_repeated.csv, selection.json
"""
import argparse

import pandas as pd

from common import ROOT, dump, load_arrays, results_dir
from fraud_mcdm.config_space import generate_configurations, load_space
from fraud_mcdm.mcdm import load_judgments
from fraud_mcdm.modm import filter_and_front
from fraud_mcdm.pipeline import repeat_front, select

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["ieee_cis", "ulb"])
args = ap.parse_args()

space = load_space(ROOT / "configs" / "search_space.yaml")
ev, sel = space["evaluation"], space["selection"]
out = results_dir(args.dataset)
gen = pd.read_csv(out / "generation.csv")

# MODM: the front uses the three criteria measurable with one training run
modm_criteria = [c for c in sel["criteria"] if c["name"] != "shap_stability"]
front = filter_and_front(gen, modm_criteria, latency_max=ev["latency_max_ms"])
front.to_csv(out / "front.csv", index=False)
print(f"{len(gen)} configurations -> {len(front)} on the Pareto front")

configs = {c["config_id"]: c for c in generate_configurations(space)}
A = load_arrays(args.dataset)
rep = repeat_front(front, configs, A, ev["seeds"], k=ev["k"], target_recall=ev["recall_for_fpr"],
                   shap_top_n=ev["shap_top"], shap_sample=ev["shap_sample"])
rep.to_csv(out / "front_repeated.csv", index=False)

pairwise, source = load_judgments(ROOT / "configs" / "ahp_judgments.yaml", n=len(sel["criteria"]))
result = select(rep, sel["criteria"], pairwise, n_draws=sel["sensitivity_draws"],
                delta=sel["sensitivity_delta"], robust_share_min=sel["robust_share_min"])
result["weights_source"] = source

# configurations frozen for the single test evaluation (step 7)
best_per_algo = gen.sort_values("recall_at_k", ascending=False).groupby("algorithm").head(1)
result["frozen"] = {
    "best_per_algorithm": dict(zip(best_per_algo["algorithm"], best_per_algo["config_id"])),
    "max_auc_pr": gen.loc[gen["auc_pr"].idxmax(), "config_id"],
    "optimal": result.get("optimal"),
    "robust": result.get("robust"),
}
result["HE4_differs_from_max_auc_pr"] = (result.get("optimal") is not None
                                         and result["optimal"] != result["frozen"]["max_auc_pr"])
dump(result, out / "selection.json")
print({k: result.get(k) for k in ("optimal", "robust", "robust_share", "ahp_cr", "HE4_differs_from_max_auc_pr")})
