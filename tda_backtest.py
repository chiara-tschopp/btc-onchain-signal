"""
Compare: baseline composite (7 on-chain) vs TDA-only vs combined (7 + 2 TDA).

TDA features are persistence-landscape norms (H1). Prior sign = -1:
high topological complexity of the trailing state space = instability
(Gidea & Katz 2018: landscape norms rise ahead of crashes).
"""
import json
import numpy as np
import pandas as pd
from signal_model import (load_panel, build_features, build_signal,
                          backtest_long_flat, information_coefficients,
                          rolling_zscore)

TDA_COLS = {"tda_ret_l2": -1, "tda_feat_l2": -1}   # prior signs

def load_tda(path="data/tda_features.csv"):
    return pd.read_csv(path, index_col=0, parse_dates=True)

def build_tda_features(tda: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col, sign in TDA_COLS.items():
        out[col] = sign * rolling_zscore(tda[col])
    return pd.DataFrame(out)

def main():
    panel = load_panel()
    feats7 = build_features(panel)
    tda_raw = load_tda().reindex(panel.index)
    tda_feats = build_tda_features(tda_raw)

    # ICs of every raw TDA column, oriented -1
    all_tda_z = pd.DataFrame({c: -1 * rolling_zscore(tda_raw[c]) for c in tda_raw})
    ics_tda = information_coefficients(all_tda_z, panel["price"])

    score_base = build_signal(feats7)
    score_tda = build_signal(tda_feats, min_features=2)
    combined = pd.concat([feats7, tda_feats], axis=1)
    score_comb = build_signal(combined, min_features=5)

    results = {}
    for name, score in [("baseline_7feat", score_base),
                        ("tda_only", score_tda),
                        ("combined_9feat", score_comb)]:
        res = backtest_long_flat(score, panel["price"])
        results[name] = res.stats["strategy"] | {
            "time_in_market": res.stats["time_in_market"],
            "avg_daily_turnover": res.stats["avg_daily_turnover"],
            "n_days": res.stats["n_days"]}
        # no-lookahead assertion for each score
        target = (score > 0).astype(float); target[score.isna()] = np.nan
        assert res.position.equals(target.shift(1).reindex(res.position.index))
    bh = backtest_long_flat(pd.Series(1.0, index=score_base.index), panel["price"])
    results["buy_and_hold"] = bh.stats["buy_and_hold"] | {"n_days": bh.stats["n_days"]}

    comp_ics = pd.concat([
        ics_tda,
        information_coefficients(score_tda.to_frame("tda_only_composite"), panel["price"]),
        information_coefficients(score_comb.to_frame("combined_composite"), panel["price"]),
        information_coefficients(score_base.to_frame("baseline_composite"), panel["price"]),
    ])
    print("=== Oriented 1-day Spearman ICs (TDA sign = -1) ===")
    print(comp_ics.round(4).to_string())
    print("\n=== Backtests (net of 10 bps/side) ===")
    print(json.dumps(results, indent=2))
    comp_ics.to_json("results/tda_ics.json", indent=2)
    json.dump(results, open("results/tda_backtest_comparison.json", "w"), indent=2)
    return panel, feats7, tda_feats, score_base, score_comb

if __name__ == "__main__":
    main()
