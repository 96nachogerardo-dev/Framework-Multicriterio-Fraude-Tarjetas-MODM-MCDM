"""End-to-end smoke test of the framework on SYNTHETIC data.

It runs the four stages (generate -> Pareto -> AHP-TOPSIS -> sensitivity) with a reduced
configuration space (LR, Random Forest, XGBoost, LightGBM; 3 settings each; 2 imbalance treatments
= 24 configurations) on a simulated, time-ordered, imbalanced dataset (1 % fraud).

THESE NUMBERS ARE NOT THESIS RESULTS. They only show that the code runs from end to end.

Usage:  python examples/demo_synthetic.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud_mcdm.config_space import generate_configurations, load_space  # noqa: E402
from fraud_mcdm.mcdm import load_judgments  # noqa: E402
from fraud_mcdm.modm import filter_and_front  # noqa: E402
from fraud_mcdm.pipeline import Arrays, generate, repeat_front, select  # noqa: E402

X, y = make_classification(n_samples=30_000, n_features=20, n_informative=8, weights=[0.99],
                           flip_y=0.002, class_sep=1.2, random_state=7)
X = X.astype(np.float32)
n = len(y); a, b = int(0.6 * n), int(0.8 * n)           # rows are treated as already time-ordered
mu, sd = X[:a].mean(0), X[:a].std(0)                     # scaling fitted on training only
A = Arrays(X[:a], X[a:b], y[:a], y[a:b], (X[:a] - mu) / sd, (X[a:b] - mu) / sd,
           [f"x{i}" for i in range(X.shape[1])])

space = load_space(ROOT / "configs" / "search_space.yaml")
space["n_settings"] = 3
space["algorithms"] = {k: v for k, v in space["algorithms"].items()
                       if k in ("logreg", "random_forest", "xgboost", "lightgbm")}
space["algorithms"]["logreg"] = {"family": "linear", "grid": {"penalty": ["l2"], "C": [0.01, 0.1, 1]}}
space["algorithms"]["random_forest"]["grid"]["max_depth"] = [5, 10, None]
configs = generate_configurations(space)
ev, sel = space["evaluation"], space["selection"]

gen = generate(configs, A, k=ev["k"], latency_n=200, log=lambda *_: None)
modm_crit = [c for c in sel["criteria"] if c["name"] != "shap_stability"]
front = filter_and_front(gen, modm_crit, latency_max=ev["latency_max_ms"])
rep = repeat_front(front, {c["config_id"]: c for c in configs}, A, seeds=ev["seeds"][:3], k=ev["k"],
                   shap_sample=500, log=lambda *_: None)
pairwise, source = load_judgments(ROOT / "configs" / "ahp_judgments.yaml")
res = select(rep, sel["criteria"], pairwise, n_draws=500)

print("SYNTHETIC DEMO - not thesis results")
print(f"configurations generated : {len(gen)}")
print(f"on the Pareto front      : {len(front)}")
print(f"AHP weights ({source})   : " + ", ".join(f"{k}={v:.3f}" for k, v in res['weights'].items()))
print(f"AHP consistency ratio    : {res['ahp_cr']:.3f}")
if "optimal" in res:
    print(f"optimal configuration    : {res['optimal']}")
    print(f"robust configuration     : {res['robust']} (first in {res['robust_share']:.0%} of scenarios)")
else:
    print(res.get("note"))
