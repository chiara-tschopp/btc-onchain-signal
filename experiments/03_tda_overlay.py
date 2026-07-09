"""TDA instability as a position-sizing overlay (pre-committed 1/0.5/0 at z<1/1-2/>=2)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"
import json
import numpy as np
import pandas as pd
from signal_model import load_panel, build_features, build_signal, backtest_positions
from tda_features import load_tda, instability, multiplier

def main():
    panel = load_panel(); price = panel["price"]
    score = build_signal(build_features(panel))
    tda = load_tda().reindex(panel.index)

    base_t = (score > 0).astype(float); base_t[score.isna()] = np.nan
    z = instability(tda); m = multiplier(z)
    over_t = base_t * m; over_t[base_t.isna() | m.isna()] = np.nan

    over = backtest_positions(over_t, price)
    base = backtest_positions(base_t.where(over_t.notna()), price)
    common = over["returns"].index
    bh = np.log(price).diff().reindex(common)
    from signal_model import ANN
    eq = lambda r: r.cumsum().apply(np.exp)
    s4 = lambda d: {k: round(v, 4) for k, v in d.items()}
    out = {"common_window": f"{common[0].date()} -> {common[-1].date()} ({len(common)}d)",
           "overlay": s4(over["stats"]), "baseline_same_window": s4(base["stats"]),
           "buy_and_hold": {"cagr": round(float(np.exp(bh.mean()*ANN)-1),4),
                            "sharpe": round(float(bh.mean()/bh.std()*np.sqrt(ANN)),4),
                            "max_drawdown": round(float((eq(bh)/eq(bh).cummax()-1).min()),4)},
           "multiplier_shares": {"full": float((m==1).mean()), "half": float((m==0.5).mean()),
                                 "zero": float((m==0).mean())}}
    print(json.dumps(out, indent=2))
    json.dump(out, open(RESULTS / "tda_overlay_fair_comparison.json", "w"), indent=2)
    return out

if __name__ == "__main__":
    main()
