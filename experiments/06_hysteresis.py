"""
Experiment: hysteresis band on the composite score.

Motivation: the binary rule (long iff score > 0) flips whenever the score
crosses zero, producing ~0.26 position changes/day; near-zero scores carry
little information but full trading costs.

Pre-committed design (fixed before evaluation):
  - Rule: long when score > +b, flat when score < -b, otherwise KEEP the
    previous position. Start flat. Headline band b = 0.10 at 10 bps/side.
  - Sensitivity grid, declared in advance and reported in full (not selected
    from): b in {0.05, 0.10, 0.20} x fees in {10, 20} bps.
  - Score: the baseline 7-feature composite, unchanged.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

import json
import numpy as np
import pandas as pd
from signal_model import load_panel, build_features, build_signal, ANN
from signal_model import backtest_positions

BANDS = [0.05, 0.10, 0.20]
FEES = [10, 20]
HEADLINE = (0.10, 10)


def hysteresis_position(score: pd.Series, band: float) -> pd.Series:
    """1 above +band, 0 below -band, previous value in between; start flat."""
    raw = pd.Series(np.where(score > band, 1.0,
                    np.where(score < -band, 0.0, np.nan)), index=score.index)
    target = raw.ffill().fillna(0.0)
    target[score.isna()] = np.nan
    return target


def main():
    panel = load_panel()
    price = panel["price"]
    score = build_signal(build_features(panel))

    base_t = (score > 0).astype(float)
    base_t[score.isna()] = np.nan

    grid = {}
    for fee in FEES:
        base = backtest_positions(base_t, price, fee_bps=fee)
        row = {"baseline_band0": {k: round(v, 4) for k, v in base["stats"].items()}}
        for b in BANDS:
            h = backtest_positions(hysteresis_position(score, b), price, fee_bps=fee)
            row[f"band_{b}"] = {k: round(v, 4) for k, v in h["stats"].items()}
        grid[f"fee_{fee}bps"] = row

    out = {"headline": f"band={HEADLINE[0]}, fee={HEADLINE[1]}bps (pre-committed)",
           "grid": grid}
    print(json.dumps(out, indent=2))
    json.dump(out, open(RESULTS / "hysteresis_results.json", "w"), indent=2)

if __name__ == "__main__":
    main()
