"""Unit tests for the backtest engine and feature pipeline (pytest)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from signal_model import rolling_zscore, backtest_positions

IDX = pd.date_range("2024-01-01", periods=200, freq="D", tz="UTC")


def test_rolling_zscore_is_causal():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=200), index=IDX)
    z1 = rolling_zscore(s)
    s2 = s.copy(); s2.iloc[-1] += 100.0
    z2 = rolling_zscore(s2)
    assert np.allclose(z1.iloc[:-1].dropna(), z2.iloc[:-1].dropna())


def test_rolling_zscore_winsorized():
    s = pd.Series(np.r_[np.zeros(100), np.ones(1) * 1e6, np.zeros(99)], index=IDX)
    z = rolling_zscore(s)
    assert z.abs().max() <= 3.0 + 1e-12


def test_backtest_lag_and_fee_arithmetic():
    # price doubles on day 3 only; signal fires on day 2 -> position held day 3
    price = pd.Series([100.0, 100.0, 100.0, 200.0, 200.0], index=IDX[:5])
    target = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0], index=IDX[:5])
    r = backtest_positions(target, price, fee_bps=10)
    ret = r["returns"]
    # day 3 (index 2): position=1 (lagged from day 2), price flat, fee on entry
    assert abs(ret.iloc[1] - (0.0 - 10 / 1e4)) < 1e-12
    # day 4 (index 3): position=1, captures log(2); no trade that day
    assert abs(ret.iloc[2] - np.log(2.0)) < 1e-12
    # day 5: position=0 (exited), fee charged on exit
    assert abs(ret.iloc[3] - (0.0 - 10 / 1e4)) < 1e-12


def test_backtest_no_position_no_pnl():
    rng = np.random.default_rng(1)
    price = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))), index=IDX)
    r = backtest_positions(pd.Series(0.0, index=IDX), price, fee_bps=10)
    assert float(r["returns"].abs().sum()) == 0.0


def test_execution_delay_shifts_fill_by_full_days():
    # price doubles on day index 3 only; signal fires at close of index 2
    price = pd.Series([100.0, 100.0, 100.0, 200.0, 200.0, 200.0], index=IDX[:6])
    target = pd.Series([0.0, 0.0, 1.0, 1.0, 1.0, 1.0], index=IDX[:6])
    same_close = backtest_positions(target, price, fee_bps=0)["returns"]
    next_close = backtest_positions(target, price, fee_bps=0, delay=1)["returns"]
    assert abs(same_close.sum() - np.log(2.0)) < 1e-12   # caught the jump
    assert abs(next_close.sum()) < 1e-12                 # filled too late
