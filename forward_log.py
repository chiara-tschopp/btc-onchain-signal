"""
Daily forward log: the live, out-of-sample record of the signal.

Run by .github/workflows/forward_log.yml at 06:30 UTC daily. Appends one row
per data date to live/forward_log.csv; rows are never modified. CI commit
timestamps prove each signal was recorded before the returns it is later
scored against. See README ("Live forward log").

Usage:
  python forward_log.py               # refresh data, compute, append
  python forward_log.py --no-refresh  # use data already on disk (testing)
"""
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

LOG = ROOT / "live" / "forward_log.csv"
MAX_AGE_DAYS = 3


def refresh_data() -> None:
    for script in [ROOT / "scripts" / "download_data.py",
                   ROOT / "scripts" / "fetch_prices.py",
                   ROOT / "src" / "tda_features.py"]:
        print(f"-- running {script.name}")
        subprocess.run([sys.executable, str(script)], check=True)


def compute_row() -> dict:
    from signal_model import load_panel, build_features, build_signal
    from tda_features import load_tda, build_tda_features, instability, multiplier

    panel = load_panel()
    feats7 = build_features(panel)
    tda = load_tda().reindex(panel.index)

    score_base = build_signal(feats7)
    score_comb = build_signal(
        pd.concat([feats7, build_tda_features(tda)], axis=1), min_features=5)
    inst = instability(tda)
    mult = multiplier(inst)

    now = datetime.now(timezone.utc)
    # Only finished UTC days: the source already publishes partial values for
    # today, and a logged row is never revised.
    done = score_base.dropna()
    done = done[done.index.date < now.date()]
    t = done.index[-1]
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
    if row["data_age_days"] > MAX_AGE_DAYS:
        # Fail loudly. A stale run used to end green with "already logged",
        # which hid a wrong download path from July to December 2026.
        sys.exit(f"ERROR: newest data is {row['data_age_days']} days old "
                 f"(limit {MAX_AGE_DAYS}) - refresh did not reach data/")
    append_row(row)
