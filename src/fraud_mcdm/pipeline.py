"""The four stages of the framework: generate -> filter (MODM) -> rank (MCDM) -> check."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import mcdm, modm
from .metrics import evaluate_scores, latency_p95_ms, shap_stability, top_features
from .models import build_model


@dataclass
class Arrays:
    """Train/validation (and optionally test) matrices, raw and standardized."""
    X_train: np.ndarray
    X_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    X_train_s: np.ndarray
    X_val_s: np.ndarray
    feature_names: list
    X_test: np.ndarray | None = None
    X_test_s: np.ndarray | None = None
    y_test: np.ndarray | None = None


def _xy(model, A: Arrays, part: str):
    scaled = getattr(model, "needs_scaling", False)
    X = {"train": A.X_train_s if scaled else A.X_train,
         "val": A.X_val_s if scaled else A.X_val,
         "test": A.X_test_s if scaled else A.X_test}[part]
    return X


def fit_one(config: dict, A: Arrays, seed: int):
    model = build_model(config, seed)
    t0 = time.perf_counter()
    model.fit(_xy(model, A, "train"), A.y_train, _xy(model, A, "val"), A.y_val)
    return model, time.perf_counter() - t0


def generate(configs: list[dict], A: Arrays, seed: int = 11, k: float = 0.01, target_recall: float = 0.5,
             latency_n: int = 1000, log=print) -> pd.DataFrame:
    """Stage 1: train every configuration once and measure it on validation."""
    rows = []
    for i, cfg in enumerate(configs, 1):
        model, fit_s = fit_one(cfg, A, seed)
        Xv = _xy(model, A, "val")
        s = model.score(Xv)
        row = {"config_id": cfg["config_id"], "algorithm": cfg["algorithm"], "family": cfg["family"],
               "imbalance": cfg["imbalance"], "setting": cfg["setting"], "fit_seconds": fit_s,
               **evaluate_scores(A.y_val, s, k, target_recall),
               "latency_p95_ms": latency_p95_ms(model.score, Xv, n=latency_n)}
        rows.append(row)
        log(f"[{i}/{len(configs)}] {cfg['config_id']}: recall@k={row['recall_at_k']:.4f} "
            f"fpr@r50={row['fpr_at_r50']:.4f} lat={row['latency_p95_ms']:.2f} ms")
    return pd.DataFrame(rows)


def shap_top(model, X: np.ndarray, feature_names, top: int = 10, n_background: int = 100, seed: int = 0) -> set:
    """Top-``top`` features by mean |SHAP| on the sample ``X`` (tree, linear or model-agnostic explainer)."""
    import shap
    est = getattr(model, "est", None)
    name = type(est).__name__ if est is not None else ""
    if name in ("XGBClassifier", "LGBMClassifier", "RandomForestClassifier"):
        sv = shap.TreeExplainer(est).shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
    elif name == "LogisticRegression":
        sv = shap.LinearExplainer(est, shap.maskers.Independent(X, max_samples=len(X))).shap_values(X)
    else:
        rng = np.random.default_rng(seed)
        bg = X[rng.choice(len(X), size=min(n_background, len(X)), replace=False)]
        sv = shap.Explainer(model.score, bg)(X, silent=True).values
    return top_features(sv, feature_names, top)


def repeat_front(front: pd.DataFrame, configs_by_id: dict, A: Arrays, seeds, k=0.01, target_recall=0.5,
                 shap_top_n=10, shap_sample=2000, log=print) -> pd.DataFrame:
    """Retrain each front configuration with several seeds; average metrics and add SHAP stability."""
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(A.y_val), size=min(shap_sample, len(A.y_val)), replace=False)
    out = []
    for cid in front["config_id"]:
        cfg = configs_by_id[cid]
        mets, tops = [], []
        for sd in seeds:
            model, _ = fit_one(cfg, A, sd)
            Xv = _xy(model, A, "val")
            mets.append(evaluate_scores(A.y_val, model.score(Xv), k, target_recall))
            tops.append(shap_top(model, Xv[sample_idx], A.feature_names, shap_top_n))
        m = pd.DataFrame(mets).mean().to_dict()
        lat = float(front.loc[front["config_id"] == cid, "latency_p95_ms"].iloc[0])
        out.append({"config_id": cid, **m, "latency_p95_ms": lat, "shap_stability": shap_stability(tops)})
        log(f"front {cid}: shap_stability={out[-1]['shap_stability']:.3f}")
    return pd.DataFrame(out)


def select(front_rep: pd.DataFrame, criteria: list[dict], pairwise: np.ndarray, n_draws=2000, delta=0.20,
           robust_share_min=0.80, seed=42) -> dict:
    """Stages 3-4: AHP weights, TOPSIS ranking, sensitivity -> optimal and robust configurations."""
    w, ci, cr = mcdm.ahp_weights(pairwise)
    cols = [c["name"] for c in criteria]
    benefit = [c["type"] == "benefit" for c in criteria]
    result = {"weights": dict(zip(cols, map(float, w))), "ahp_ci": ci, "ahp_cr": cr,
              "ahp_consistent": cr < 0.10, "front_size": int(len(front_rep))}
    if len(front_rep) < 3:
        result["note"] = "Front with fewer than three configurations: reported without ranking."
        result["front"] = front_rep.to_dict(orient="records")
        return result
    X = front_rep[cols].to_numpy(dtype=float)
    scores = mcdm.topsis(X, w, benefit)
    sens = mcdm.sensitivity(X, w, benefit, n=n_draws, delta=delta, seed=seed)
    ranked = front_rep.assign(topsis=scores, rank=mcdm.rank_from_scores(scores),
                              first_share=sens["first_share"]).sort_values("rank")
    ids = front_rep["config_id"].tolist()
    result.update({
        "optimal": ids[sens["optimal_index"]],
        "robust": ids[sens["robust_index"]],
        "robust_share": float(sens["first_share"][sens["robust_index"]]),
        "selection_stable": bool(sens["first_share"][sens["robust_index"]] >= robust_share_min),
        "equal_weights_top": ids[sens["equal_weights_top"]],
        "leave_one_out_reversals": sens["leave_one_out_reversals"],
        "ranking": ranked.to_dict(orient="records"),
    })
    return result
