"""
Experiment: how much does the result depend on when the trade is filled?

Motivation: the backtest fills at close t, but the score at t needs data that
is only complete at close t. That fill is not achievable live. Here the same
signals are filled 1 or 2 full days later, with nothing else changed.

This is a robustness check added AFTER the other experiments had been seen; it
is not a pre-committed hypothesis. All delays tested are reported. A full day
is harsher than live trading (hours), so this brackets the effect rather than
estimating it; daily closes cannot resolve intraday delay.

Reported on one common window for all delays: Sharpe, CAGR and max drawdown net
of 10 bps/side, and a circular block bootstrap (same settings as experiment 08)
of the Sharpe difference between no delay and one day of delay.
"""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

import json
import numpy as np
import pandas as pd
from signal_model import (load_panel, build_features, build_signal,
                          backtest_positions, ANN)
from tda_features import load_tda, build_tda_features

DELAYS = [0, 1, 2]


def stats(r: pd.Series) -> dict:
    eq = r.cumsum().apply(np.exp)
    return {"sharpe": round(float(r.mean() / r.std() * np.sqrt(ANN)), 4),
            "cagr": round(float(np.exp(r.mean() * ANN) - 1), 4),
            "max_drawdown": round(float((eq / eq.cummax() - 1).min()), 4)}


def main():
    spec = spec_from_file_location(
        "significance", Path(__file__).parent / "08_significance.py")
    sig = module_from_spec(spec)
    spec.loader.exec_module(sig)

    panel = load_panel()
    price = panel["price"]
    feats = build_features(panel)
    tda = build_tda_features(load_tda().reindex(panel.index))
    scores = {"baseline": build_signal(feats),
              "combined": build_signal(pd.concat([feats, tda], axis=1),
                                       min_features=5)}

    runs = {}
    for name, score in scores.items():
        target = (score > 0).astype(float)
        target[score.isna()] = np.nan
        for d in DELAYS:
            runs[name, d] = backtest_positions(target, price, delay=d)["returns"]
    common = pd.concat(runs, axis=1).dropna().index

    out = {"n_days": len(common),
           "window": [str(common[0].date()), str(common[-1].date())],
           "buy_and_hold": stats(np.log(price).diff().reindex(common))}
    for name in scores:
        out[name] = {f"delay_{d}d": stats(runs[name, d].reindex(common))
                     for d in DELAYS}
        boot, _ = sig.circular_block_bootstrap_sharpe_diff(
            runs[name, 0].reindex(common), runs[name, 1].reindex(common))
        out[name]["bootstrap_delay0_minus_delay1"] = boot

    print(json.dumps(out, indent=2))
    with open(RESULTS / "execution_delay_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
