"""
Experiment: TDA norm SLOPE instead of level.

Motivation: Gidea & Katz's finding is that landscape L^p norms GROW rapidly
ahead of crashes - the derivative, not the level, is the published early-warning
statistic. Pre-committed design (no tuning):
  - Feature: 15-day OLS slope of each landscape L2 norm (return-embedding and
    feature-cloud), computed on trailing data only.
  - Prior sign -1 (norm rising = instability building = bearish).
  - Same rolling 90d z-score as all other features.
  - Evaluations fixed in advance:
      (1) horizon IC profile (1/5/10/21d), slope vs level;
      (2) combined composite: 7 on-chain + 2 slope features (replacing levels);
      (3) sizing overlay with slope-based instability, same 1/0.5/0 thresholds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

import json
import numpy as np
import pandas as pd
from signal_model import (load_panel, build_features, build_signal,
                          backtest_long_flat, rolling_zscore, ANN)
from tda_features import load_tda, multiplier
from signal_model import backtest_positions

SLOPE_W = 15
NORMS = ["tda_ret_l2", "tda_feat_l2"]


def rolling_slope(s: pd.Series, w: int = SLOPE_W) -> pd.Series:
    t = np.arange(w, dtype=float)
    t -= t.mean()
    denom = (t ** 2).sum()
    return s.rolling(w).apply(lambda v: float((t * (v - v.mean())).sum() / denom),
                              raw=True)


def main():
    panel = load_panel()
    price = panel["price"]
    logp = np.log(price)
    feats7 = build_features(panel)
    tda = load_tda().reindex(panel.index)

    slope_z = pd.DataFrame({f"{c}_slope": -1 * rolling_zscore(rolling_slope(tda[c]))
                            for c in NORMS})
    level_z = pd.DataFrame({c: -1 * rolling_zscore(tda[c]) for c in NORMS})

    # (1) horizon IC profile
    ic = {}
    for h in [1, 5, 10, 21]:
        fwd = logp.shift(-h) - logp
        row = {}
        for c in NORMS:
            row[f"{c}_level"] = round(float(level_z[c].corr(fwd, method="spearman")), 4)
            row[f"{c}_slope"] = round(float(slope_z[f"{c}_slope"].corr(fwd, method="spearman")), 4)
        ic[f"{h}d"] = row

    # elevated-before-selloffs check (slope, unoriented raw z)
    fwd21 = logp.shift(-21) - logp
    worst = fwd21.nsmallest(200).index
    slope_raw_z = rolling_zscore(rolling_slope(tda["tda_ret_l2"]))
    selloff_check = {"mean_slope_z_before_worst200_21d": round(float(slope_raw_z.reindex(worst).mean()), 3),
                     "unconditional_mean": round(float(slope_raw_z.mean()), 3)}

    # (2) combined composite: 7 + 2 slope
    score_slope = build_signal(pd.concat([feats7, slope_z], axis=1), min_features=5)
    score_level = build_signal(pd.concat([feats7, level_z], axis=1), min_features=5)
    res_slope = backtest_long_flat(score_slope, price)
    res_level = backtest_long_flat(score_level, price)

    # (3) sizing overlay with slope instability (same thresholds)
    score_base = build_signal(feats7)
    base_t = (score_base > 0).astype(float); base_t[score_base.isna()] = np.nan
    inst = pd.concat([rolling_zscore(rolling_slope(tda[c])) for c in NORMS], axis=1).mean(axis=1)
    m = multiplier(inst)
    over_t = base_t * m; over_t[base_t.isna() | m.isna()] = np.nan
    over = backtest_positions(over_t, price)
    base_cw = backtest_positions(base_t.where(over_t.notna()), price)

    def s4(d): return {k: round(v, 4) for k, v in d.items()}
    out = {
        "ic_horizon_profile_oriented": ic,
        "selloff_check_slope": selloff_check,
        "combined_composite": {
            "7feat_plus_2_slope": s4(res_slope.stats["strategy"]),
            "7feat_plus_2_level_reference": s4(res_level.stats["strategy"])},
        "sizing_overlay_slope_instability": {
            "overlay": s4(over["stats"]),
            "baseline_same_window": s4(base_cw["stats"]),
            "multiplier_shares": {"full": float((m == 1).mean()),
                                  "half": float((m == 0.5).mean()),
                                  "zero": float((m == 0).mean())}},
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open(RESULTS / "norm_slope_results.json", "w"), indent=2)

if __name__ == "__main__":
    main()
