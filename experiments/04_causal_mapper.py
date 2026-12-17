"""
Experiment: causal (walk-forward) Mapper regime signal.

Pre-committed design, fixed before evaluation:
  - Mapper hyperparameters copied unchanged from the exploratory version:
    lens = PCA(2), cover = 10 cubes / 40% overlap, DBSCAN(eps=1.5, min_samples=5).
  - Expanding training window, refit every 63 trading days, min 500 days.
  - Node statistic: mean forward 5-day log return of member days, computed on
    training data only; the final 5 training days are EXCLUDED from node stats
    (their forward returns are unknown at refit time).
  - Live assignment: nearest node centroid (Euclidean, in the 7-feature space).
  - Position: long if assigned node's training stat > 0, flat otherwise.
    signal at close t earns t -> t+1, 10 bps/side. Nodes with < 5 members get stat = NaN;
    days assigned to a NaN node inherit the previous position (no signal).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

import json
import numpy as np
import pandas as pd
import kmapper as km
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from signal_model import load_panel, build_features, FEE_BPS_PER_SIDE, ANN

REFIT_EVERY = 63
MIN_TRAIN = 500
HORIZON = 5
MIN_NODE = 5


def fit_mapper_nodes(X_train: np.ndarray, fwd_train: np.ndarray):
    """Fit Mapper on training data; return (centroids, node_stats)."""
    mapper = km.KeplerMapper(verbose=0)
    lens = mapper.fit_transform(X_train, projection=PCA(n_components=2), scaler=None)
    graph = mapper.map(lens, X_train,
                       cover=km.Cover(n_cubes=10, perc_overlap=0.4),
                       clusterer=DBSCAN(eps=1.5, min_samples=MIN_NODE))
    cents, stats = [], []
    for members in graph["nodes"].values():
        members = np.asarray(members)
        cents.append(X_train[members].mean(axis=0))
        f = fwd_train[members]
        f = f[~np.isnan(f)]
        stats.append(f.mean() if len(f) >= MIN_NODE else np.nan)
    return np.asarray(cents), np.asarray(stats)


def causal_mapper_signal(features: pd.DataFrame, price: pd.Series) -> pd.Series:
    """Walk-forward node signal in {-1 (bearish node), +1 (bullish node), NaN}."""
    feats = features.dropna()
    logp = np.log(price)
    fwd = (logp.shift(-HORIZON) - logp).reindex(feats.index).values
    X = feats.values
    sig = pd.Series(np.nan, index=feats.index)
    refits = 0
    for start in range(MIN_TRAIN, len(feats), REFIT_EVERY):
        # training stats may only use forward returns fully known at refit:
        fwd_train = fwd[:start].copy()
        fwd_train[start - HORIZON:] = np.nan
        cents, stats = fit_mapper_nodes(X[:start], fwd_train)
        refits += 1
        end = min(start + REFIT_EVERY, len(feats))
        for i in range(start, end):
            d2 = ((cents - X[i]) ** 2).sum(axis=1)
            s = stats[np.argmin(d2)]
            if not np.isnan(s):
                sig.iloc[i] = 1.0 if s > 0 else -1.0
    print(f"refits: {refits} | signal coverage: {sig.notna().mean():.1%} "
          f"| share bullish: {(sig == 1).mean():.1%}")
    return sig


def backtest(signal: pd.Series, price: pd.Series, fee_bps=FEE_BPS_PER_SIDE):
    target = signal.replace(-1.0, 0.0).ffill()   # NaN -> keep previous position
    target[signal.isna() & target.isna()] = np.nan
    ret = np.log(price).diff().reindex(target.index)
    position = target.shift(1)
    turnover = position.diff().abs().fillna(0.0)
    strat = (position * ret - turnover * fee_bps / 1e4).dropna()
    strat = strat[position.reindex(strat.index).notna()]
    def _stats(r):
        eq = r.cumsum().apply(np.exp)
        return {"cagr": round(float(np.exp(r.mean()*ANN)-1), 4),
                "sharpe": round(float(r.mean()/r.std()*np.sqrt(ANN)), 4),
                "max_drawdown": round(float((eq/eq.cummax()-1).min()), 4)}
    return strat, position, _stats(strat) | {
        "time_in_market": round(float(position.reindex(strat.index).mean()), 4),
        "avg_daily_turnover": round(float(turnover.reindex(strat.index).mean()), 4),
        "n_days": int(len(strat))}


def main():
    panel = load_panel()
    feats = build_features(panel)
    price = panel["price"]
    sig = causal_mapper_signal(feats, price)

    strat, pos, stats = backtest(sig, price)

    # baseline + buy&hold on the identical window
    from signal_model import build_signal
    score = build_signal(feats)
    base_t = (score > 0).astype(float)
    base_sig = base_t.replace(0.0, -1.0); base_sig[score.isna()] = np.nan
    bstrat, bpos, bstats = backtest(base_sig.reindex(sig.index).where(sig.notna()), price)
    common = strat.index.intersection(bstrat.index)
    bh = np.log(price).diff().reindex(common)
    eq = lambda r: r.cumsum().apply(np.exp)
    bh_stats = {"cagr": round(float(np.exp(bh.mean()*ANN)-1),4),
                "sharpe": round(float(bh.mean()/bh.std()*np.sqrt(ANN)),4),
                "max_drawdown": round(float((eq(bh)/eq(bh).cummax()-1).min()),4)}

    # IC of the node signal
    logp = np.log(price)
    ics = {f"ic_{h}d": round(float(sig.corr((logp.shift(-h)-logp).reindex(sig.index),
                                            method="spearman")), 4)
           for h in [1, 5, 21]}

    out = {"common_window": f"{common[0].date()} -> {common[-1].date()} ({len(common)}d)",
           "causal_mapper": stats, "baseline_same_window": bstats,
           "buy_and_hold": bh_stats, "node_signal_ics": ics}
    print(json.dumps(out, indent=2))
    json.dump(out, open(RESULTS / "causal_mapper_results.json", "w"), indent=2)
    return sig, strat, bstrat, bh

if __name__ == "__main__":
    main()
