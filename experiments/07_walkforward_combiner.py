"""
Experiment: walk-forward fitted combiner vs the fit-free composite.

Question: with ~1,300 daily observations, does FITTING the feature weights
beat equal weights + economic prior signs?

Pre-committed design (fixed before evaluation):
  - Model: sklearn LogisticRegression, defaults (L2, C=1.0, lbfgs).
  - Inputs: the same 9 oriented z-features as the fit-free combined composite
    (7 on-chain + 2 TDA landscape L2 norms). No extra scaling (already z's).
  - Target: 1 if next-day log return > 0 else 0.
  - Walk-forward: expanding window, min 500 training days, refit every 63 days.
    Training excludes the final day (its forward return is unknown at refit).
  - Position: long if predicted P(up) > 0.5, flat otherwise. signal at close t earns t -> t+1,
    10 bps/side. Benchmark: fit-free combined composite, identical dates.
  - Also reported: coefficient evolution across refits. Positive coefficient
    = the fit agrees with the economic prior (features are pre-oriented).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from signal_model import (load_panel, build_features, build_signal,
                          backtest_positions)
from tda_features import load_tda, build_tda_features

MIN_TRAIN = 500
REFIT_EVERY = 63

def main():
    panel = load_panel(); price = panel["price"]
    feats = pd.concat([build_features(panel),
                       build_tda_features(load_tda().reindex(panel.index))], axis=1)
    y_next = (np.log(price).diff().shift(-1) > 0).astype(float)

    X = feats.dropna()
    y = y_next.reindex(X.index)
    prob = pd.Series(np.nan, index=X.index)
    coefs = {}
    for start in range(MIN_TRAIN, len(X), REFIT_EVERY):
        Xtr, ytr = X.iloc[:start - 1], y.iloc[:start - 1]   # drop last day (unknown fwd)
        ok = ytr.notna()
        model = LogisticRegression(max_iter=1000).fit(Xtr[ok], ytr[ok])
        end = min(start + REFIT_EVERY, len(X))
        prob.iloc[start:end] = model.predict_proba(X.iloc[start:end])[:, 1]
        coefs[X.index[start].date().isoformat()] = dict(
            zip(feats.columns, np.round(model.coef_[0], 4)))

    fit_t = (prob > 0.5).astype(float); fit_t[prob.isna()] = np.nan
    score_ff = build_signal(feats, min_features=5).reindex(X.index)
    ff_t = (score_ff > 0).astype(float); ff_t[score_ff.isna()] = np.nan

    fit = backtest_positions(fit_t, price)
    ff = backtest_positions(ff_t.where(fit_t.notna()), price)
    common = fit["returns"].index
    from signal_model import ANN
    bh = np.log(price).diff().reindex(common)
    eq = lambda r: r.cumsum().apply(np.exp)
    s4 = lambda d: {k: round(v, 4) for k, v in d.items()}
    coef_df = pd.DataFrame(coefs).T
    agree = (coef_df > 0).mean().round(3)   # share of refits agreeing with prior

    out = {"common_window": f"{common[0].date()} -> {common[-1].date()} ({len(common)}d)",
           "walkforward_logit": s4(fit["stats"]),
           "fitfree_composite_same_window": s4(ff["stats"]),
           "buy_and_hold": {"cagr": round(float(np.exp(bh.mean()*ANN)-1), 4),
                            "sharpe": round(float(bh.mean()/bh.std()*np.sqrt(ANN)), 4),
                            "max_drawdown": round(float((eq(bh)/eq(bh).cummax()-1).min()), 4)},
           "share_refits_coef_agrees_with_prior": agree.to_dict(),
           "n_refits": len(coefs)}
    print(json.dumps(out, indent=2))
    json.dump(out, open(RESULTS / "walkforward_combiner_results.json", "w"), indent=2)
    coef_df.to_csv(RESULTS / "walkforward_combiner_coefs.csv")
    return out, coef_df, fit, ff, bh

if __name__ == "__main__":
    main()
