"""Model factory: one wrapper per algorithm with a common interface.

Every wrapper exposes ``fit(X, y, X_val, y_val)``, ``score(X)`` (fraud score in [0, 1])
and ``needs_scaling``. Deep learning libraries are imported lazily, so the tree models and the
selection stage run without PyTorch installed.
"""
from __future__ import annotations

import numpy as np


def _pos_weight(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


class _Sklearn:
    needs_scaling = False

    def __init__(self, est):
        self.est = est

    def fit(self, X, y, X_val=None, y_val=None):
        self.est.fit(X, y)
        return self

    def score(self, X):
        return self.est.predict_proba(X)[:, 1]


def make_logreg(params, imbalance, seed):
    import inspect
    from sklearn.linear_model import LogisticRegression
    kw = dict(C=params["C"], solver="saga", max_iter=2000, random_state=seed,
              class_weight="balanced" if imbalance == "class_weight" else None)
    if "penalty" in inspect.signature(LogisticRegression).parameters:   # scikit-learn < 1.10
        kw["penalty"] = params["penalty"]
    else:                                                               # newer API: l1_ratio 1 = L1, 0 = L2
        kw["l1_ratio"] = 1.0 if params["penalty"] == "l1" else 0.0
    m = _Sklearn(LogisticRegression(**kw))
    m.needs_scaling = True
    return m


def make_random_forest(params, imbalance, seed):
    from sklearn.ensemble import RandomForestClassifier
    return _Sklearn(RandomForestClassifier(n_estimators=300, max_depth=params["max_depth"],
                                           min_samples_leaf=params["min_samples_leaf"],
                                           max_features=params["max_features"],
                                           class_weight="balanced" if imbalance == "class_weight" else None,
                                           n_jobs=-1, random_state=seed))


class _XGB:
    needs_scaling = False

    def __init__(self, params, imbalance, seed):
        self.params, self.imbalance, self.seed = params, imbalance, seed

    def fit(self, X, y, X_val, y_val):
        from xgboost import XGBClassifier
        spw = _pos_weight(y) if self.imbalance == "class_weight" else 1.0
        self.est = XGBClassifier(n_estimators=2000, early_stopping_rounds=100, eval_metric="aucpr",
                                 tree_method="hist", scale_pos_weight=spw, random_state=self.seed,
                                 n_jobs=-1, **self.params)
        self.est.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return self

    def score(self, X):
        return self.est.predict_proba(X)[:, 1]


class _LGBM:
    needs_scaling = False

    def __init__(self, params, imbalance, seed):
        self.params, self.imbalance, self.seed = params, imbalance, seed

    def fit(self, X, y, X_val, y_val):
        import lightgbm as lgb
        spw = _pos_weight(y) if self.imbalance == "class_weight" else 1.0
        self.est = lgb.LGBMClassifier(n_estimators=2000, scale_pos_weight=spw, random_state=self.seed,
                                      n_jobs=-1, verbose=-1, **self.params)
        import inspect
        ev = ({"eval_X": (X_val,), "eval_y": (y_val,)}                       # lightgbm >= 4.7
              if "eval_X" in inspect.signature(self.est.fit).parameters else {"eval_set": [(X_val, y_val)]})
        self.est.fit(X, y, eval_metric="average_precision",
                     callbacks=[lgb.early_stopping(100, verbose=False)], **ev)
        return self

    def score(self, X):
        return self.est.predict_proba(X)[:, 1]


class _Torch:
    """Shared training loop for the MLP and FT-Transformer (weighted BCE, early stopping on val AUC-PR)."""
    needs_scaling = True

    def __init__(self, params, imbalance, seed, kind, max_epochs=100, patience=10, batch=1024):
        self.params, self.imbalance, self.seed, self.kind = params, imbalance, seed, kind
        self.max_epochs, self.patience, self.batch = max_epochs, patience, batch

    def _build(self, n_features):
        import torch.nn as nn
        p = self.params
        if self.kind == "mlp":
            layers, d = [], n_features
            for _ in range(p["n_layers"]):
                layers += [nn.Linear(d, p["units"]), nn.ReLU(), nn.Dropout(p["dropout"])]
                d = p["units"]
            layers.append(nn.Linear(d, 1))
            return nn.Sequential(*layers)
        from rtdl_revisiting_models import FTTransformer
        return FTTransformer(n_cont_features=n_features, cat_cardinalities=[], d_out=1,
                             n_blocks=p["n_blocks"], d_block=p["d_block"], attention_n_heads=8,
                             attention_dropout=p["dropout"], ffn_d_hidden=None, ffn_d_hidden_multiplier=4 / 3,
                             ffn_dropout=p["dropout"], residual_dropout=0.0)

    def _forward(self, xb):
        return self.net(xb).squeeze(-1) if self.kind == "mlp" else self.net(xb, None).squeeze(-1)

    def fit(self, X, y, X_val, y_val):
        import torch
        from sklearn.metrics import average_precision_score
        torch.manual_seed(self.seed)
        self.net = self._build(X.shape[1])
        pw = _pos_weight(y) if self.imbalance == "class_weight" else 1.0
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.params["lr"])
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = -1.0, None, 0
        for _ in range(self.max_epochs):
            self.net.train()
            for idx in torch.randperm(len(Xt), generator=g).split(self.batch):
                opt.zero_grad()
                loss_fn(self._forward(Xt[idx]), yt[idx]).backward()
                opt.step()
            ap = average_precision_score(y_val, self.score(X_val))
            if ap > best:
                best, bad = ap, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def score(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 8192):
                out.append(torch.sigmoid(self._forward(torch.tensor(X[i:i + 8192], dtype=torch.float32))))
            return torch.cat(out).numpy()


class _TabNet:
    needs_scaling = False

    def __init__(self, params, imbalance, seed):
        self.params, self.imbalance, self.seed = params, imbalance, seed

    def fit(self, X, y, X_val, y_val):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier
        p = self.params
        self.est = TabNetClassifier(n_d=p["n_d"], n_a=p["n_d"], n_steps=p["n_steps"], gamma=p["gamma"],
                                    optimizer_params={"lr": p["lr"]}, seed=self.seed, verbose=0,
                                    optimizer_fn=torch.optim.Adam)
        bs = int(min(4096, max(256, len(X) // 8)))
        self.est.fit(X, y, eval_set=[(X_val, y_val)], eval_metric=["auc"], max_epochs=100, patience=15,
                     batch_size=bs, virtual_batch_size=min(512, bs),
                     weights=1 if self.imbalance == "class_weight" else 0)
        return self

    def score(self, X):
        return self.est.predict_proba(X)[:, 1]


def build_model(config: dict, seed: int):
    algo, params, imb = config["algorithm"], dict(config["params"]), config["imbalance"]
    if algo == "logreg":
        return make_logreg(params, imb, seed)
    if algo == "random_forest":
        return make_random_forest(params, imb, seed)
    if algo == "xgboost":
        return _XGB(params, imb, seed)
    if algo == "lightgbm":
        return _LGBM(params, imb, seed)
    if algo == "mlp":
        return _Torch(params, imb, seed, "mlp")
    if algo == "ft_transformer":
        return _Torch(params, imb, seed, "ft")
    if algo == "tabnet":
        return _TabNet(params, imb, seed)
    raise ValueError(algo)
