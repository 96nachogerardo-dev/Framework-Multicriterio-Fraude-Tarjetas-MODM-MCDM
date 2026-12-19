import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud_mcdm import mcdm, modm  # noqa: E402
from fraud_mcdm.config_space import generate_configurations, load_space  # noqa: E402
from fraud_mcdm.data import chronological_split  # noqa: E402
from fraud_mcdm.metrics import (fpr_at_recall, max_recall_at_k, precision_at_k, recall_at_k,  # noqa: E402
                                shap_stability)
from fraud_mcdm.stats import holm, rank_biserial, temporal_windows  # noqa: E402


# ---------- metrics ----------
def test_recall_precision_at_k():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .2])
    # top 20 % = 2 transactions (0.9 -> fraud, 0.8 -> legit)
    assert recall_at_k(y, s, 0.2) == pytest.approx(1 / 3)
    assert precision_at_k(y, s, 0.2) == pytest.approx(0.5)


def test_max_recall_ceiling():
    # IEEE-CIS test partition: 4 064 frauds in 118 108 transactions -> 0.29 at k = 1 %
    y = np.zeros(118_108, dtype=int)
    y[:4064] = 1
    assert max_recall_at_k(y, 0.01) == pytest.approx(0.29, abs=0.005)


def test_fpr_at_r50():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 0])
    s = np.array([.9, .8, .75, .7, .6, .5, .4, .3, .2, .1])
    # 50 % of 4 frauds = 2 -> threshold 0.8 -> no false positives
    assert fpr_at_recall(y, s, 0.5) == 0.0
    # 75 % -> need 3 frauds -> threshold 0.6 -> 2 FP among 6 legit
    assert fpr_at_recall(y, s, 0.75) == pytest.approx(2 / 6)


def test_shap_stability():
    a, b, c = set("abcdefghij"), set("abcdefghik"), set("abcdefghij")
    assert shap_stability([a, c]) == 1.0
    assert shap_stability([a, b]) == pytest.approx(9 / 11)


# ---------- configuration space ----------
def test_168_configurations():
    space = load_space(ROOT / "configs" / "search_space.yaml")
    cfgs = generate_configurations(space)
    assert len(cfgs) == 168
    assert len({c["config_id"] for c in cfgs}) == 168
    assert {c["algorithm"] for c in cfgs} == {"logreg", "random_forest", "xgboost", "lightgbm",
                                              "mlp", "tabnet", "ft_transformer"}
    # reproducible
    assert cfgs == generate_configurations(space)


# ---------- MODM ----------
def test_pareto_mask():
    # criteria: recall (benefit), fpr (cost)
    v = np.array([[0.5, 0.1], [0.4, 0.2], [0.6, 0.3], [0.5, 0.1]])
    m = modm.pareto_mask(v, [True, False])
    assert m.tolist() == [True, False, True, False] or m.tolist() == [True, False, True, True]
    assert not m[1]


def test_latency_filter():
    df = pd.DataFrame({"config_id": list("abc"), "recall_at_k": [.3, .2, .4],
                       "fpr_at_r50": [.01, .02, .01], "latency_p95_ms": [10, 5, 150]})
    crit = [{"name": "recall_at_k", "type": "benefit"}, {"name": "fpr_at_r50", "type": "cost"},
            {"name": "latency_p95_ms", "type": "cost"}]
    front = modm.filter_and_front(df, crit, latency_max=100)
    assert "c" not in set(front["config_id"])          # discarded by latency (U9)


# ---------- MCDM ----------
def test_ahp_consistent_author_matrix():
    a, source = mcdm.load_judgments(ROOT / "configs" / "ahp_judgments.yaml", n=4)
    w, ci, cr = mcdm.ahp_weights(a)
    assert source == "author_assumption"
    assert w.sum() == pytest.approx(1.0)
    assert cr < 0.10                                   # U7
    assert np.argmax(w) == 0                           # recall@k is the most important criterion


def test_ahp_perfectly_consistent():
    w_true = np.array([0.5, 0.3, 0.2])
    a = w_true[:, None] / w_true[None, :]
    w, ci, cr = mcdm.ahp_weights(a)
    assert np.allclose(w, w_true)
    assert cr == pytest.approx(0.0, abs=1e-9)


def test_topsis_dominant_alternative_wins():
    x = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.9]])
    s = mcdm.topsis(x, [0.5, 0.5], [True, False])
    assert np.argmax(s) == 0 and np.argmin(s) == 2


def test_sensitivity_shares_sum_to_one():
    x = np.array([[0.30, 0.010, 20, 0.7], [0.28, 0.008, 5, 0.8], [0.25, 0.012, 2, 0.6]])
    r = mcdm.sensitivity(x, [0.5, 0.25, 0.1, 0.15], [True, False, False, True], n=500, seed=1)
    assert r["first_share"].sum() == pytest.approx(1.0)
    assert 0 <= r["robust_index"] < 3


# ---------- stats and split ----------
def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_rank_biserial_sign():
    assert rank_biserial([2, 3, 4], [1, 1, 1]) == 1.0
    assert rank_biserial([1, 1, 1], [2, 3, 4]) == -1.0


def test_temporal_windows():
    w = temporal_windows(118_108, 10)
    assert len(w) == 10 and sum(len(x) for x in w) == 118_108
    assert all(w[i][-1] + 1 == w[i + 1][0] for i in range(9))   # consecutive, no overlap


def test_chronological_split_no_overlap():
    df = pd.DataFrame({"Time": np.arange(100)[::-1], "Class": [0] * 95 + [1] * 5, "V1": np.arange(100)})
    sp = chronological_split(df, "ulb")
    assert sp.train["Time"].max() < sp.val["Time"].min() <= sp.val["Time"].max() < sp.test["Time"].min()
    assert (len(sp.train), len(sp.val), len(sp.test)) == (60, 20, 20)
