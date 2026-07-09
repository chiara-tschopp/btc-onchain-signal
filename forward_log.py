"""
Daily forward log: the live, out-of-sample record of the signal.

Each run refreshes the input data, recomputes the signal exactly as the
backtests do, and appends ONE row per data date to live/forward_log.csv.
Rows are never modified after being written; the file is committed by a
scheduled GitHub Action, so commit timestamps prove the signal was recorded
before the returns it will later be scored against.

Columns:
  data_date        last date with complete on-chain data (UTC)
  computed_at_utc  wall-clock time of computation
  price_close      Coinbase BTC-USD close on data_date
  data_age_days    days between data_date and run date (staleness guard)
  score_base       7-feature composite
  score_combined   9-feature composite (with 2 TDA landscape norms)
  instability_z    TDA instability (mean z of the two L2 norms)
  target_base      baseline long/flat target in {0,1}
  target_combined  combined long/flat target in {0,1}
  target_overlay   baseline x TDA sizing multiplier in {0, 0.5, 1}

Usage:
  python forward_log.py               # refresh data, compute, append
  python forward_log.py --no-refresh  # use data already on disk (testing)
"""
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
LOG = ROOT / "live" / "forward_log.csv"


def refresh_data() -> None:
    for script in ["download_data.py", "fetch_prices.py"]:
        print(f"-- running {script}")
        subprocess.run([sys.executable, str(ROOT / script)], check=True)
    # recompute TDA features from scratch (deterministic, ~1 min)
    print("-- recomputing TDA features")
    subprocess.run([sys.executable, str(ROOT / "tda_features.py")], check=True)


def compute_row() -> dict:
    from signal_model import load_panel, build_features, build_signal, rolling_zscore
    from tda_backtest import load_tda, build_tda_features
    from tda_overlay import instability, multiplier

    panel = load_panel()
    feats7 = build_features(panel)
    tda = load_tda().reindex(panel.index)

    score_base = build_signal(feats7)
    score_comb = build_signal(
        pd.concat([feats7, build_tda_features(tda)], axis=1), min_features=5)
    inst = instability(tda)
    mult = multiplier(inst)

    # last date where the baseline score is computable
    t = score_base.dropna().index[-1]
    now = datetime.now(timezone.utc)
    tb = float(score_base.loc[t] > 0)
    return {
        "data_date": t.date().isoformat(),
        "computed_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "price_close": round(float(panel.loc[t, "price"]), 2),
        "data_age_days": (now.date() - t.date()).days,
        "score_base": round(float(score_base.loc[t]), 6),
        "score_combined": round(float(score_comb.loc[t]), 6) if pd.notna(score_comb.loc[t]) else "",
        "instability_z": round(float(inst.loc[t]), 4) if pd.notna(inst.loc[t]) else "",
        "target_base": tb,
        "target_combined": float(score_comb.loc[t] > 0) if pd.notna(score_comb.loc[t]) else "",
        "target_overlay": tb * float(mult.loc[t]) if pd.notna(mult.loc[t]) else "",
    }


def append_row(row: dict) -> bool:
    LOG.parent.mkdir(exist_ok=True)
    if LOG.exists():
        log = pd.read_csv(LOG, dtype={"data_date": str})
        if row["data_date"] in set(log["data_date"]):
            print(f"data_date {row['data_date']} already logged - nothing to do")
            return False
        log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    else:
        log = pd.DataFrame([row])
    log.to_csv(LOG, index=False)
    print(f"appended {row['data_date']}: score_base={row['score_base']}, "
          f"target_base={row['target_base']}, overlay={row['target_overlay']}")
    return True


if __name__ == "__main__":
    if "--no-refresh" not in sys.argv:
        refresh_data()
    row = compute_row()
    if row["data_age_days"] > 3:
        print(f"WARNING: on-chain data is {row['data_age_days']} days stale")
    append_row(row)
