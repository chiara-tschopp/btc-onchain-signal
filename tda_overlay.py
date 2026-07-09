"""
Experiment: TDA as a position-sizing overlay.

Pre-committed design (no tuning):
  - Entry signal: the baseline 7-feature composite (unchanged), long/flat.
  - Instability gauge: mean of the rolling z-scores (90d, past-only) of the two
    persistence-landscape L2 norms (return embedding + feature cloud).
  - Size multiplier: 1.0 if z < +1, 0.5 if +1 <= z < +2, 0.0 if z >= +2.
  - Position = baseline target x multiplier, executed with a 1-day lag,
    10 bps/side on turnover.

Diagnostic (reported, not traded): are the norms just realized volatility?
  - Spearman corr of each norm with trailing 20d realized vol.
  - 21d IC of the raw norm vs the vol-regression residual (full-sample OLS,
    labeled in-sample diagnostic).
"""
import json
import numpy as np
import pandas as pd
from signal_model import (load_panel, build_features, build_signal,
                          rolling_zscore, FEE_BPS_PER_SIDE, ANN)
from tda_backtest import load_tda

Z_FULL = 1.0   # below this: full size
Z_ZERO = 2.0   # at/above this: flat regardless of entry signal


def instability(tda: pd.DataFrame) -> pd.Series:
    z = pd.concat([rolling_zscore(tda["tda_ret_l2"]),
                   rolling_zscore(tda["tda_feat_l2"])], axis=1)
    return z.mean(axis=1).rename("instability_z")


def multiplier(z: pd.Series) -> pd.Series:
    m = pd.Series(np.select([z >= Z_ZERO, z >= Z_FULL], [0.0, 0.5], 1.0),
                  index=z.index)
    m[z.isna()] = np.nan
    return m


def backtest_positions(target: pd.Series, price: pd.Series,
                       fee_bps: float = FEE_BPS_PER_SIDE) -> dict:
    """Generic fractional-position backtest; target(t) earns return t->t+1."""
    ret = np.log(price).diff()
    position = target.shift(1)
    turnover = position.diff().abs().fillna(0.0)
    strat = (position * ret - turnover * fee_bps / 1e4).dropna()

    def _stats(r):
        eq = r.cumsum().apply(np.exp)
        return {"cagr": float(np.exp(r.mean() * ANN) - 1),
                "sharpe": float(r.mean() / r.std() * np.sqrt(ANN)),
                "max_drawdown": float((eq / eq.cummax() - 1).min())}

    return {"returns": strat, "position": position.reindex(strat.index),
            "stats": _stats(strat) | {
                "avg_exposure": float(position.reindex(strat.index).mean()),
                "avg_daily_turnover": float(turnover.reindex(strat.index).mean()),
                "n_days": int(len(strat))}}


def main():
    panel = load_panel()
    price = panel["price"]
    feats = build_features(panel)
    score = build_signal(feats)
    tda = load_tda().reindex(panel.index)

    base_target = (score > 0).astype(float)
    base_target[score.isna()] = np.nan

    z = instability(tda)
    m = multiplier(z)
    overlay_target = (base_target * m)
    overlay_target[base_target.isna() | m.isna()] = np.nan

    base = backtest_positions(base_target, price)
    over = backtest_positions(overlay_target, price)
    common = base["returns"].index.intersection(over["returns"].index)
    bh_ret = np.log(price).diff().reindex(common)
    eq = lambda r: r.cumsum().apply(np.exp)
    bh_stats = {"cagr": float(np.exp(bh_ret.mean()*ANN)-1),
                "sharpe": float(bh_ret.mean()/bh_ret.std()*np.sqrt(ANN)),
                "max_drawdown": float((eq(bh_ret)/eq(bh_ret).cummax()-1).min())}

    # ---- vol-residual diagnostic ----
    rv20 = np.log(price).diff().rolling(20).std() * np.sqrt(ANN)
    fwd21 = np.log(price).shift(-21) - np.log(price)
    diag = {}
    for col in ["tda_ret_l2", "tda_feat_l2"]:
        s = tda[col]
        df = pd.DataFrame({"norm": s, "rv": rv20, "fwd": fwd21}).dropna()
        corr_vol = df["norm"].corr(df["rv"], method="spearman")
        beta = np.polyfit(df["rv"], df["norm"], 1)
        resid = df["norm"] - (beta[0] * df["rv"] + beta[1])
        diag[col] = {
            "spearman_corr_with_realized_vol": round(float(corr_vol), 3),
            "ic21_raw_oriented": round(float((-df["norm"]).corr(df["fwd"], method="spearman")), 4),
            "ic21_vol_residual_oriented": round(float((-resid).corr(df["fwd"], method="spearman")), 4),
        }

    results = {"baseline_long_flat": {k: round(v, 4) for k, v in base["stats"].items()},
               "tda_sizing_overlay": {k: round(v, 4) for k, v in over["stats"].items()},
               "buy_and_hold_common_window": {k: round(v, 4) for k, v in bh_stats.items()},
               "overlay_rules": {"z_full_below": Z_FULL, "z_zero_at": Z_ZERO,
                                 "share_days_full": float((m == 1).mean()),
                                 "share_days_half": float((m == 0.5).mean()),
                                 "share_days_zero": float((m == 0).mean())},
               "vol_residual_diagnostic": diag}
    print(json.dumps(results, indent=2))
    json.dump(results, open("results/tda_overlay_results.json", "w"), indent=2)
    return panel, score, base, over, z

if __name__ == "__main__":
    main()
