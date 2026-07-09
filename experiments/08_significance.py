"""
Experiment: statistical significance of everything claimed in this repo.

Pre-committed design (fixed before evaluation):
  1. Circular block bootstrap (block length 21 days, B = 10,000, seed 0) on
     JOINTLY resampled daily return pairs, preserving cross-correlation.
     Comparisons: baseline vs buy & hold; combined vs baseline;
     overlay vs baseline (each on its own common window).
     Reported: 95% CI and two-sided p-value for the annualized Sharpe
     difference (p = 2 * min(share of bootstrap ΔSR <= 0, >= 0)).
  2. Probabilistic & Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).
     Trial set for the deflation benchmark: the strategy variants this repo
     actually evaluated (listed in TRIALS below), N = number of variants.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

import json
import numpy as np
import pandas as pd
from scipy import stats
from signal_model import (load_panel, build_features, build_signal,
                          backtest_long_flat, backtest_positions, ANN)
from tda_features import load_tda, build_tda_features, instability, multiplier

BLOCK = 21
B = 10_000
SEED = 0


def circular_block_bootstrap_sharpe_diff(ra: pd.Series, rb: pd.Series,
                                         block: int = BLOCK, n_boot: int = B):
    """Bootstrap distribution of annualized ΔSharpe = SR(ra) - SR(rb),
    resampling time blocks jointly (same indices for both series)."""
    df = pd.concat([ra, rb], axis=1).dropna()
    a, b = df.values[:, 0], df.values[:, 1]
    T = len(a)
    rng = np.random.default_rng(SEED)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    offs = np.arange(block)
    idx = ((starts[:, :, None] + offs[None, None, :]) % T).reshape(n_boot, -1)[:, :T]
    sa, sb = a[idx], b[idx]
    sr = lambda x: x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(ANN)
    d = sr(sa) - sr(sb)
    obs = (a.mean()/a.std(ddof=1) - b.mean()/b.std(ddof=1)) * np.sqrt(ANN)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"observed_dSharpe": round(float(obs), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4),
                     round(float(np.percentile(d, 97.5)), 4)],
            "p_two_sided": round(float(p), 4), "n_days": T}, d


def psr(r: pd.Series, sr_benchmark_daily: float) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > benchmark), non-normal returns."""
    r = r.dropna().values
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark_daily) * np.sqrt(T - 1) / denom))


def expected_max_sharpe(trial_srs_daily: np.ndarray) -> float:
    """E[max SR] among N independent trials (Bailey & Lopez de Prado)."""
    N = len(trial_srs_daily)
    v = trial_srs_daily.var(ddof=1)
    gamma = 0.5772156649
    z1 = stats.norm.ppf(1 - 1 / N)
    z2 = stats.norm.ppf(1 - 1 / (N * np.e))
    return float(np.sqrt(v) * ((1 - gamma) * z1 + gamma * z2))


def main():
    panel = load_panel(); price = panel["price"]
    feats7 = build_features(panel)
    tda = load_tda().reindex(panel.index)
    tda_feats = build_tda_features(tda)

    score_base = build_signal(feats7)
    score_comb = build_signal(pd.concat([feats7, tda_feats], axis=1), min_features=5)
    base_t = (score_base > 0).astype(float); base_t[score_base.isna()] = np.nan
    comb_t = (score_comb > 0).astype(float); comb_t[score_comb.isna()] = np.nan
    m = multiplier(instability(tda))
    over_t = base_t * m; over_t[base_t.isna() | m.isna()] = np.nan

    r_base = backtest_positions(base_t, price)["returns"]
    r_comb = backtest_positions(comb_t, price)["returns"]
    r_over = backtest_positions(over_t, price)["returns"]
    r_bh = np.log(price).diff().reindex(r_base.index)

    boots, dists = {}, {}
    for name, (ra, rb) in {
            "baseline_vs_buyhold": (r_base, r_bh),
            "combined_vs_baseline": (r_comb, r_base),
            "overlay_vs_baseline": (r_over, r_base.reindex(r_over.index))}.items():
        boots[name], dists[name] = circular_block_bootstrap_sharpe_diff(ra, rb)

    # --- deflated Sharpe: trial set = the variants this repo evaluated ---
    hyst_targets = {}
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("hy", Path(__file__).parent / "06_hysteresis.py")
    hy = module_from_spec(spec); spec.loader.exec_module(hy)
    for b_ in [0.05, 0.10, 0.20]:
        hyst_targets[f"hysteresis_{b_}"] = hy.hysteresis_position(score_base, b_)
    tda_only_t = (build_signal(tda_feats, min_features=2) > 0).astype(float)

    trials = {"baseline": base_t, "combined": comb_t, "tda_only": tda_only_t,
              "overlay": over_t, **hyst_targets}
    trial_srs = []
    for name, tgt in trials.items():
        r = backtest_positions(tgt, price)["returns"]
        trial_srs.append(r.mean() / r.std(ddof=1))
    trial_srs = np.array(trial_srs)
    # variants evaluated but not easily re-run here (slope x2, causal mapper,
    # fitted logit, 20bps grid) are counted in N via their recorded daily SRs:
    extra = np.array([0.3394, 0.6004, -0.4063, 0.6217, 0.5212, 0.57, 0.8167]) / np.sqrt(ANN)
    all_trial_srs = np.concatenate([trial_srs, extra])

    sr_max = expected_max_sharpe(all_trial_srs)
    out = {
        "block_bootstrap": boots,
        "psr_vs_zero": {
            "baseline": round(psr(r_base, 0.0), 4),
            "combined": round(psr(r_comb, 0.0), 4),
            "overlay": round(psr(r_over, 0.0), 4)},
        "deflated_sharpe": {
            "n_trials": int(len(all_trial_srs)),
            "expected_max_sharpe_annualized": round(sr_max * np.sqrt(ANN), 4),
            "DSR_baseline": round(psr(r_base, sr_max), 4),
            "DSR_combined": round(psr(r_comb, sr_max), 4)},
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open(RESULTS / "significance_results.json", "w"), indent=2)
    np.savez(RESULTS / "significance_bootstrap_dists.npz", **dists)
    return out, dists

if __name__ == "__main__":
    main()
