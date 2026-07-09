"""Baseline vs TDA-only vs combined (7 on-chain + 2 TDA landscape norms)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"
import json
import numpy as np
import pandas as pd
from signal_model import (load_panel, build_features, build_signal,
                          backtest_long_flat, information_coefficients,
                          rolling_zscore)
from tda_features import load_tda, build_tda_features

def main():
    panel = load_panel()
    feats7 = build_features(panel)
    tda_raw = load_tda().reindex(panel.index)
    tda_feats = build_tda_features(tda_raw)

    all_tda_z = pd.DataFrame({c: -1 * rolling_zscore(tda_raw[c]) for c in tda_raw})
    ics_tda = information_coefficients(all_tda_z, panel["price"])

    score_base = build_signal(feats7)
    score_tda = build_signal(tda_feats, min_features=2)
    score_comb = build_signal(pd.concat([feats7, tda_feats], axis=1), min_features=5)

    results = {}
    for name, score in [("baseline_7feat", score_base), ("tda_only", score_tda),
                        ("combined_9feat", score_comb)]:
        res = backtest_long_flat(score, panel["price"])
        results[name] = res.stats["strategy"] | {
            "time_in_market": res.stats["time_in_market"],
            "avg_daily_turnover": res.stats["avg_daily_turnover"],
            "n_days": res.stats["n_days"]}
        target = (score > 0).astype(float); target[score.isna()] = np.nan
        assert res.position.equals(target.shift(1).reindex(res.position.index))
    bh = backtest_long_flat(pd.Series(1.0, index=score_base.index), panel["price"])
    results["buy_and_hold"] = bh.stats["buy_and_hold"] | {"n_days": bh.stats["n_days"]}

    comp_ics = pd.concat([ics_tda,
        information_coefficients(score_tda.to_frame("tda_only_composite"), panel["price"]),
        information_coefficients(score_comb.to_frame("combined_composite"), panel["price"]),
        information_coefficients(score_base.to_frame("baseline_composite"), panel["price"])])
    print(comp_ics.round(4).to_string())
    print(json.dumps(results, indent=2))
    comp_ics.to_json(RESULTS / "tda_ics.json", indent=2)
    json.dump(results, open(RESULTS / "tda_backtest_comparison.json", "w"), indent=2)
    return results

if __name__ == "__main__":
    main()
