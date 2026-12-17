"""
BTC on-chain composite signal model — baseline (no fitted parameters).

Pipeline
--------
1. Load daily on-chain / derivatives metrics (JSON, CryptoQuant-style schema).
2. Load real BTC-USD daily closes (Coinbase; see load_price for fallback).
3. Transform features to stationary series, z-score on a rolling
   *past-only* window, orient by economic prior sign.
4. Composite signal = equal-weight mean of oriented z-scores.
5. Long/flat position: score at close t earns the t -> t+1 return, fees on
   turnover. The default assumes a fill AT close t, the same close that
   completes the data; `delay` adds full days before the fill (experiment 09).
6. Diagnostics: per-feature information coefficient (IC), backtest stats.

No parameter is fitted on returns: signs are economic priors, weights are
equal. This is deliberately the honest baseline before any ML.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

Z_WINDOW = 90          # rolling z-score lookback (days)
Z_CLIP = 3.0           # winsorize z-scores
FEE_BPS_PER_SIDE = 10  # taker-ish fee + slippage assumption
ANN = 365              # crypto trades every day

# feature -> (transform, prior sign, rationale)
FEATURES: dict[str, tuple[str, int, str]] = {
    "btc_exchange_netflow":        ("level", -1, "coins moving to exchanges = sell pressure"),
    "stablecoin_exchange_netflow": ("level", +1, "stables moving to exchanges = dry powder"),
    "btc_funding_rates":           ("level", -1, "high funding = crowded longs (contrarian)"),
    "btc_open_interest":           ("dlog",  -1, "fast leverage build-up precedes flushes"),
    "btc_taker_buy_sell_ratio":    ("level", +1, "aggressive buy flow imbalance"),
    "btc_coinbase_premium_index":  ("level", +1, "US institutional demand premium"),
    "btc_mvrv_ratio":              ("level", -1, "high MVRV = overvalued regime"),
}


def load_metric(name: str, data_dir: Path = DATA_DIR) -> pd.Series:
    """Load one metric JSON into a UTC daily Series."""
    with open(data_dir / f"{name}.json") as f:
        raw = json.load(f)
    df = pd.DataFrame(raw["data"])
    idx = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.normalize()
    s = pd.Series(df["value"].astype(float).values, index=idx, name=name)
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_price(data_dir: Path = DATA_DIR) -> pd.Series:
    """
    BTC-USD daily close, preferring real exchange data.

    Primary: Coinbase daily closes (data/btc_usd_coinbase_close.csv,
    produced by fetch_prices.py).

    Fallback: implied price = exchange_reserve_usd / exchange_reserve.
    WARNING - the fallback is only trustworthy through 2025. From
    2026-01-01 the source repo computes reserve_usd with a frozen price
    constant (88,847.1), so the implied price stops tracking the market
    (verified vs Coinbase: median deviation 0.02-0.04% in 2023-2025,
    but up to ~52% in 2026).
    """
    csv = data_dir / "btc_usd_coinbase_close.csv"
    if csv.exists():
        s = pd.read_csv(csv, index_col=0, parse_dates=True)["close"]
        return s.rename("price")
    reserve = load_metric("btc_exchange_reserve", data_dir)
    reserve_usd = load_metric("btc_exchange_reserve_usd", data_dir)
    print("WARNING: using implied price fallback - unreliable from 2026-01-01, "
          "run fetch_prices.py for real Coinbase closes")
    return (reserve_usd / reserve).rename("price")


def load_panel(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Feature metrics + BTC price, aligned on a daily grid."""
    cols = {name: load_metric(name, data_dir) for name in FEATURES}
    cols["price"] = load_price(data_dir)
    return pd.DataFrame(cols).sort_index()


def rolling_zscore(s: pd.Series, window: int = Z_WINDOW, clip: float = Z_CLIP) -> pd.Series:
    """Z-score using only past data (rolling window ending at t)."""
    mu = s.rolling(window, min_periods=window // 2).mean()
    sd = s.rolling(window, min_periods=window // 2).std()
    return ((s - mu) / sd).clip(-clip, clip)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Stationarize, z-score, and sign-orient each feature."""
    out = {}
    for name, (transform, sign, _) in FEATURES.items():
        s = panel[name]
        if transform == "dlog":
            s = np.log(s).diff()
        out[name] = sign * rolling_zscore(s)
    return pd.DataFrame(out)


def build_signal(features: pd.DataFrame, min_features: int = 4) -> pd.Series:
    """Equal-weight composite; NaN until enough features are live."""
    score = features.mean(axis=1)
    score[features.notna().sum(axis=1) < min_features] = np.nan
    return score.rename("score")


@dataclass
class BacktestResult:
    returns: pd.Series      # daily strategy returns, net of fees
    position: pd.Series     # 0/1 position actually held
    equity: pd.Series
    stats: dict


def backtest_long_flat(
    score: pd.Series,
    price: pd.Series,
    fee_bps: float = FEE_BPS_PER_SIDE,
    delay: int = 0,
) -> BacktestResult:
    """
    Long when score > 0, flat otherwise.

    Timing: score at t uses data up to day t; position is held over the
    return from close t to close t+1 (position = signal.shift(1) vs
    same-day return), so the signal never sees the return it predicts.

    Execution caveat: with delay=0 the fill is assumed AT close t, although
    the score needs data that is only complete at close t. That fill is not
    achievable live, so delay=0 is optimistic. delay=d fills at close t+d.
    """
    ret = np.log(price).diff()
    target = (score > 0).astype(float)
    target[score.isna()] = np.nan
    position = target.shift(1 + delay)      # fill at close t + delay
    turnover = position.diff().abs().fillna(0.0)
    strat = position * ret - turnover * fee_bps / 1e4
    strat = strat.dropna()

    equity = strat.cumsum().apply(np.exp)
    bh = ret.reindex(strat.index)

    def _stats(r: pd.Series) -> dict:
        sharpe = r.mean() / r.std() * np.sqrt(ANN) if r.std() > 0 else np.nan
        eq = r.cumsum().apply(np.exp)
        dd = (eq / eq.cummax() - 1).min()
        return {
            "cagr": float(np.exp(r.mean() * ANN) - 1),
            "sharpe": float(sharpe),
            "max_drawdown": float(dd),
            "hit_rate": float((r[r != 0] > 0).mean()),
        }

    stats = {
        "strategy": _stats(strat),
        "buy_and_hold": _stats(bh),
        "n_days": int(len(strat)),
        "time_in_market": float(position.reindex(strat.index).mean()),
        "avg_daily_turnover": float(turnover.reindex(strat.index).mean()),
        "fee_bps_per_side": fee_bps,
    }
    return BacktestResult(strat, position.reindex(strat.index), equity, stats)


def backtest_positions(target: pd.Series, price: pd.Series,
                       fee_bps: float = FEE_BPS_PER_SIDE,
                       delay: int = 0) -> dict:
    """Generic fractional-position backtest; target(t) earns the
    t+delay -> t+delay+1 return (fill at close t+delay)."""
    ret = np.log(price).diff()
    position = target.shift(1 + delay)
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


def information_coefficients(features: pd.DataFrame, price: pd.Series) -> pd.Series:
    """Spearman rank IC of each oriented feature vs next-day return."""
    fwd = np.log(price).diff().shift(-1)
    return features.corrwith(fwd, method="spearman").rename("IC_1d")


def main() -> None:
    panel = load_panel()
    features = build_features(panel)
    score = build_signal(features)

    ics = information_coefficients(features, panel["price"])
    comp_ic = pd.concat(
        [ics, information_coefficients(score.to_frame("composite"), panel["price"])]
    )

    result = backtest_long_flat(score, panel["price"])

    RESULTS_DIR.mkdir(exist_ok=True)
    comp_ic.to_json(RESULTS_DIR / "information_coefficients.json", indent=2)
    with open(RESULTS_DIR / "backtest_stats.json", "w") as f:
        json.dump(result.stats, f, indent=2)
    pd.DataFrame(
        {"score": score, "position": result.position, "strategy_ret": result.returns}
    ).to_csv(RESULTS_DIR / "signal_timeseries.csv")

    print("=== 1-day Spearman IC (oriented) ===")
    print(comp_ic.round(4).to_string())
    print("\n=== Backtest (net of fees) ===")
    print(json.dumps(result.stats, indent=2))

    try:
        plot(panel, score, result)
    except ImportError:
        print("matplotlib not installed — skipping plot")


def plot(panel: pd.DataFrame, score: pd.Series, result: BacktestResult) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ret = np.log(panel["price"]).diff().reindex(result.returns.index)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(result.returns.cumsum().apply(np.exp), label="Strategy (net)")
    axes[0].plot(ret.cumsum().apply(np.exp), label="Buy & hold", alpha=0.7)
    axes[0].set_yscale("log")
    axes[0].set_title("BTC on-chain composite signal — long/flat, 10 bps/side")
    axes[0].legend()
    axes[1].plot(score.reindex(result.returns.index), lw=0.8)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_title("Composite score")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "equity_curve.png", dpi=150)
    print(f"Plot saved to {RESULTS_DIR / 'equity_curve.png'}")


if __name__ == "__main__":
    main()
