"""
Persistent-homology features for the BTC signal model (Gidea & Katz 2018 style).

Daily, strictly causal: for each day t, build point clouds from a trailing
window ending at t, compute Vietoris-Rips persistence, summarize H1 by
persistence-landscape norms. Rising norms = more complex loop structure in
the state space = instability (empirically precedes crashes).

Clouds per day (window w=60):
  1. "ret":  Takens delay embedding of log returns, dim=3, tau=1
             -> w-2 points in R^3
  2. "feat": last w days of the 7 oriented z-scored on-chain features
             -> w points in R^7 (column-standardized within window)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ripser import ripser
from persim.landscapes import PersLandscapeApprox

W = 60      # trailing window (days)
TAU = 1     # delay
EMB_DIM = 3

def _h1_landscape_norms(cloud: np.ndarray) -> tuple[float, float, float]:
    """Return (L1 norm, L2 norm, max persistence) of the H1 landscape."""
    dgms = ripser(cloud, maxdim=1)["dgms"]
    h1 = dgms[1]
    h1 = h1[np.isfinite(h1[:, 1])] if len(h1) else h1
    if len(h1) == 0:
        return 0.0, 0.0, 0.0
    pl = PersLandscapeApprox(dgms=dgms, hom_deg=1)
    return float(pl.p_norm(1)), float(pl.p_norm(2)), float((h1[:, 1] - h1[:, 0]).max())

def takens(x: np.ndarray, dim: int = EMB_DIM, tau: int = TAU) -> np.ndarray:
    n = len(x) - (dim - 1) * tau
    return np.column_stack([x[i * tau:i * tau + n] for i in range(dim)])

def compute_tda_features(price: pd.Series, features: pd.DataFrame,
                         w: int = W) -> pd.DataFrame:
    """Daily TDA feature series; row t uses only data up to and including t."""
    logret = np.log(price).diff()
    idx = price.index
    rows = {}
    for i in range(w, len(idx)):
        t = idx[i]
        r = logret.iloc[i - w + 1: i + 1].dropna().values
        out = {}
        if len(r) >= w - 5:
            cloud = takens((r - r.mean()) / (r.std() + 1e-12))
            out["tda_ret_l1"], out["tda_ret_l2"], out["tda_ret_maxpers"] = \
                _h1_landscape_norms(cloud)
        f = features.iloc[i - w + 1: i + 1].dropna()
        if len(f) >= w - 10:
            z = (f - f.mean()) / (f.std() + 1e-12)
            out["tda_feat_l1"], out["tda_feat_l2"], _ = \
                _h1_landscape_norms(z.values)
        if out:
            rows[t] = out
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()

if __name__ == "__main__":
    from signal_model import load_panel, build_features
    panel = load_panel()
    feats = build_features(panel)
    tda = compute_tda_features(panel["price"], feats)
    tda.to_csv("data/tda_features.csv")
    print(tda.describe().round(3).to_string())
    print(f"\nsaved {len(tda)} rows -> data/tda_features.csv")
