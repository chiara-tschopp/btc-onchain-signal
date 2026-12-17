# BTC On-Chain Composite Signal — a fit-free baseline, plus a TDA extension

A daily long/flat BTC timing model built from free on-chain and derivatives data,
with **zero parameters fitted on returns**: feature signs are economic priors,
weights are equal. On top of it, a topological data analysis (TDA) layer —
persistent homology as a causal crash-warning feature, Mapper as an exploratory
regime map. The point of this repo is not the Sharpe; it is the research process:
data validation against an independent source, signals built from past data only,
and negative results reported instead of tuned away.

## TL;DR (Dec 2022 – Jul 2026, net of 10 bps/side, real Coinbase prices)

| | 7 on-chain + 2 TDA | 7 on-chain baseline | Buy & hold |
|---|---|---|---|
| Sharpe (ann. 365) | **0.85** | 0.80 | 0.66 |
| CAGR | 30.6% | 29.2% | 36.1% |
| Max drawdown | **−28.5%** | −30.6% | −53.1% |
| Time in market | 46% | 49% | 100% |

![Equity curves](results/tda_equity_comparison.png)

Five things a reviewer should know up front:

1. **The data source's price proxy silently broke in 2026** — reserve_usd is computed
   with a frozen constant (88,847.1) in the July snapshot (since then corrected). Caught by cross-validating against
   Coinbase closes; all results use real prices. Details below.
2. **Two features have the "wrong" sign in this sample** (exchange netflow, MVRV).
   They are reported as-is; flipping signs on the sample that revealed them would be
   in-sample fitting.
3. **TDA has zero 1-day predictive power (IC ≈ 0) and inconclusive 21-day power (IC 0.06–0.10)**
   — The 21-day returns overlap, leaving about 57 independent periods, and the 95% block-bootstrap intervals include zero. The sign is consistent with Gidea & Katz (2018), but this is a hypothesis, not a finding.
4. **None of the Sharpe differences are statistically significant** (block bootstrap
   p ≥ 0.69; deflated Sharpe ≈ 0.65). The headline table is descriptive, not proof —
   quantified in the significance experiment below.
5. **The headline assumes a fill at the same close that completes the data**, which is
   not achievable live. Filling one day later cuts the baseline Sharpe from 0.80 to
   0.35, below buy & hold — see the execution-delay experiment below.

## Repository map

```
.
├── src/                       # shared engine (imported by everything)
│   ├── signal_model.py        #   data loading, features, composite, backtests
│   └── tda_features.py        #   persistent homology + TDA signal helpers
├── experiments/               # one study per file, numbered chronologically
│   ├── 01_tda_combined.py     #   baseline vs TDA-only vs combined
│   ├── 02_mapper_exploratory.py  # Mapper regime graph (in-sample by design)
│   ├── 03_tda_overlay.py      #   TDA sizing overlay (works: cuts drawdown)
│   ├── 04_causal_mapper.py    #   walk-forward Mapper (negative result)
│   ├── 05_norm_slope.py       #   norm slope vs level (negative result)
│   ├── 06_hysteresis.py       #   hysteresis band (cost-regime dependent)
│   ├── 07_walkforward_combiner.py # fitted vs fit-free (tie; priors win on cost)
│   ├── 08_significance.py     #   block bootstrap + deflated Sharpe (nothing significant)
│   └── 09_execution_delay.py  #   fills 1-2 days later (headline is fragile)
├── scripts/                   # data acquisition
│   ├── download_data.py       #   on-chain JSONs from the source repo
│   └── fetch_prices.py        #   BTC-USD daily closes from Coinbase (no key)
├── tests/test_engine.py       # pytest: fee/lag arithmetic, z-score causality
├── forward_log.py             # daily live signal logger (run by GitHub Actions)
├── live/forward_log.csv       # append-only out-of-sample record, committed by CI
├── data/                      # committed snapshot: inputs pinned for reproducibility
└── results/                   # committed: stats (JSON), figures (PNG), Mapper HTML
```

Data is committed on purpose: the source repo already broke once (see below), so
the exact inputs behind the reported numbers are pinned here.

## Data

On-chain features: [Crypto Market Data](https://github.com/ErcinDedeoglu/crypto-market-data)
(daily, Dec 2022 – present, ~1,300 obs, gapless). Prices: Coinbase Exchange public API.

### Validating the source's implied price — and finding it broken

The source repo has no price file, but `exchange_reserve_usd / exchange_reserve`
gives an implied USD/BTC price. Checked against Coinbase daily closes:

| Period | Median abs. deviation | Max |
|---|---|---|
| 2023 | 0.04% | 10.7% |
| 2024 | 0.03% | 0.2% |
| 2025 | 0.02% | 0.6% |
| **2026** | **24.7%** | **51.8%** |

Essentially exact through 2025, then broken: from 2026-01-01 the repo computes
`reserve_usd` with a frozen price constant (88,847.1) — both reserve series update
daily but their ratio is a constant. A backtest on the implied price misses the
entire 2026 drawdown (BTC ~$110k → ~$60k). All results here use Coinbase closes;
the implied price survives only as a loudly-warned fallback in `load_price()`.

## Baseline method

Features, one per information channel (22 other files excluded for redundancy,
non-stationarity, price leakage, or short history — rationale in comments):

| Feature | Channel | Prior sign |
|---|---|---|
| `btc_exchange_netflow` | Spot sell pressure (coins → exchanges) | − |
| `stablecoin_exchange_netflow` | Dry powder (stables → exchanges) | + |
| `btc_funding_rates` | Perp crowding (contrarian) | − |
| `btc_open_interest` (Δlog) | Leverage build-up | − |
| `btc_taker_buy_sell_ratio` | Aggressive order-flow imbalance | + |
| `btc_coinbase_premium_index` | US institutional demand | + |
| `btc_mvrv_ratio` | Valuation regime | − |

Pipeline: stationarize → rolling 90-day z-score (**past data only**, winsorized ±3)
→ multiply by prior sign → equal-weight mean = composite score → long if score > 0,
flat otherwise, 10 bps/side on turnover. The score at close t earns the t → t+1 return,
so the signal never sees the return it predicts — but this assumes a **fill at close t
itself**, the same close that completes the data. That is optimistic; the
execution-delay experiment measures by how much.

1-day Spearman ICs (oriented): stablecoin netflow +0.054, ΔOI +0.051, Coinbase
premium +0.037, taker ratio +0.016, composite +0.029. Exchange netflow is **−0.039**
and MVRV −0.023 — their classic interpretations failed in this sample; kept as-is.

Correctness is asserted in code, not by eyeball: the position series is verified to
equal the lagged signal, and perturbing the final row of inputs is verified to leave
all earlier signal values unchanged (no leakage through the rolling windows).

## TDA extension

Following Gidea & Katz (2018), *Topological data analysis of financial time series:
Landscapes of crashes*.

**Persistent homology (causal, tradable).** For each day, two point clouds from a
trailing 60-day window only: a Takens delay embedding (dim 3, lag 1) of log returns,
and the 60×7 cloud of oriented feature z-scores. Vietoris–Rips H1 diagrams are
summarized by persistence-landscape L1/L2 norms (`ripser` + `persim`). Rising norms
= more loop structure in the trailing state space = instability. Prior sign −1.

Findings, as measured:

- 1-day ICs ≈ 0 (−0.003 to +0.005): TDA does not predict tomorrow.
- ICs grow monotonically with horizon: 0.06–0.10 at 21 days across all five TDA
  features (feature-cloud L2 norm best, 0.101).
- Ahead of the worst-200 21-day forward returns, the return-embedding L2 norm
  z-score averaged +0.31 vs +0.08 unconditionally — elevated before selloffs.
- Combined 9-feature composite: Sharpe 0.85 vs 0.80, max DD −28.5% vs −30.6%.
  TDA-only is weak (Sharpe 0.26): it is a risk overlay, not standalone alpha.
- Causality verified by recomputing features on truncated data (identical values).

**Mapper (exploratory, explicitly in-sample).** Graph over the 7-feature space
(lens = 2-component PCA, 10 cubes, 40% overlap, DBSCAN): 41 regime nodes whose mean
forward 5-day returns span −3.2% to +3.0%. See `results/mapper_regimes.html`
(interactive) and `results/mapper_node_summary.csv`. The graph is fit on full
history, so it is hypothesis generation — wiring it into the backtest would be
look-ahead bias. The causal version was subsequently tested — see the negative-result
experiment below.

### Experiment: TDA as a position-sizing overlay

`experiments/03_tda_overlay.py`. Hypothesis pre-committed before evaluation: TDA's information is
at ~monthly horizon, so instead of voting in the daily composite it should scale
position *size*. Rules fixed in advance (no tuning): instability = mean rolling
z-score of the two landscape L2 norms; size multiplier 1.0 below z = +1, 0.5 in
[+1, +2), 0.0 at/above +2, applied to the baseline long/flat target.

Fair comparison, identical dates (Mar 2023 – Jul 2026, net of costs):

| | Overlay | Baseline | Buy & hold |
|---|---|---|---|
| Sharpe | 0.71 | 0.70 | 0.60 |
| CAGR | 24.9% | 25.3% | 32.4% |
| Max drawdown | **−23.3%** | −30.6% | −53.1% |

![Overlay equity and drawdown](results/tda_overlay_equity.png)

Read: risk-adjusted return unchanged, max drawdown cut by 7 pp — the overlay
behaves as a risk overlay should, and its benefit concentrates in the 2026 selloff.
The multiplier binds rarely (13% of days at half size, <1% at zero), so this is a
tail-risk trim, not a re-design.

**Vol-residual diagnostic** (is TDA just repackaged volatility?): Spearman
correlation of the norms with 20-day realized vol is ≈ 0 (−0.03 and −0.17), and the
21-day ICs survive residualizing on vol (0.064 → 0.062; 0.101 → 0.092). The
topological signal is not a volatility proxy. One measurement honesty note: raw
norm *levels* show a much larger 21d IC (~0.24), but that is trend-inflated
(non-stationary levels vs drifting returns); the z-scored numbers are the ones to
trust.

### Experiment: causal Mapper regime signal — a negative result

`experiments/04_causal_mapper.py`. The exploratory Mapper showed regime nodes with forward
5-day returns spanning −3.2% to +3.0% — but in-sample. This experiment tests the
causal version, pre-committed: identical Mapper hyperparameters (no retuning),
expanding window refit every 63 days (min 500 days), node statistic = training-only
mean forward 5-day return (final 5 training days excluded as their forward returns
are unknown at refit), live days assigned to the nearest node centroid, long if the
node's training stat is positive.

Result (Jun 2024 – Jul 2026, identical dates, net of costs): **Sharpe −0.41** vs
baseline +0.52 and buy-and-hold −0.07. The node signal's Spearman ICs are negative
at every horizon (−0.03 at 1d, −0.08 at 5d, **−0.16 at 21d**): days assigned to
historically-bullish regimes went on to *underperform*.

![Causal Mapper equity](results/causal_mapper_equity.png)

Diagnosis: with ~40 nodes over 500–1,200 training days, each node's mean forward
return is estimated from ~25 noisy observations — picking the sign of that mean is
fitting noise, and the systematically negative out-of-sample IC suggests the noise
mean-reverts (regimes persist as *locations* in feature space; their return premia
do not). Causality was verified by truncated-data recomputation (100% signal
agreement), so this is a genuine property of the approach, not leakage. Conclusion:
Mapper stays an exploratory tool in this project; regime *return* forecasting from
unsupervised clusters does not survive walk-forward evaluation here.

### Experiment: norm slope instead of level — a negative result

`experiments/05_norm_slope.py`. Gidea & Katz's published statistic is the *growth* of the
landscape norms ahead of crashes, so the derivative is a natural variant.
Pre-committed: 15-day OLS slope of each L2 norm, sign −1, same z-scoring;
evaluated on the same three tests as the level version.

The slope loses on all three. ICs are weaker at every horizon (21d: 0.057/0.073
vs 0.064/0.101 for the levels, and ~0 at 5–10d where the feature-cloud level
already shows 0.02–0.06); the combined composite drops to Sharpe 0.34 (vs 0.85
with levels); the slope-based sizing overlay *hurts* (Sharpe 0.60 vs 0.67
baseline on identical dates, with no drawdown benefit). The pre-selloff
elevation is also fainter (+0.15σ vs the level's +0.31σ).

![IC profile: level vs slope](results/norm_slope_ic_profile.png)

Interpretation: each norm is already a smooth statistic of a 60-day window, so
its 15-day difference mostly amplifies estimation noise while discarding the
persistent elevation that carries the warning. In this sample the *level* is the
early-warning variable; the published "growth" effect, if present, likely lives
at longer differencing horizons than tested here — testing more horizons now
would be data mining, so it is left as a documented non-result.

### Experiment: hysteresis band — cost-regime dependent, headline mildly negative

`experiments/06_hysteresis.py`. The binary rule flips whenever the score crosses zero
(~0.26 trades/day). Pre-committed: long above +0.10, flat below −0.10, hold in
between; sensitivity grid (bands 0.05/0.10/0.20 × fees 10/20 bps) declared in
advance and reported in full.

At the pre-committed parameters (band 0.10, 10 bps) the band **slightly hurts**:
net Sharpe 0.77 vs 0.80, even though turnover drops 32% (0.26 → 0.17/day). The
zero-fee decomposition explains why: gross Sharpe falls from 1.09 to 0.96 —
delayed entries/exits cost more than the fees saved at this cost level. At
20 bps the picture flips: every band beats the baseline (0.52/0.57/0.82 vs
0.51), because fee savings dominate.

![Sharpe vs band width](results/hysteresis_sharpe_vs_band.png)

The 0.20 band looks excellent net (0.94 at 10 bps) but is **not** claimed: it was
not the pre-committed value, and its gross loss is non-monotonic in band width
(0.96 at 0.10 vs 1.06 at 0.20) — a noise signature, not structure. Conclusion:
at ~10 bps costs, trade the signal directly; hysteresis earns its keep as costs
rise. A live deployment paying taker fees plus impact would revisit this.

## Live forward log (true out-of-sample record)

`forward_log.py` + `.github/workflows/forward_log.yml`. Every day at 06:30 UTC a
GitHub Action refreshes the data, recomputes the signal exactly as the backtests
do, and appends one row to [`live/forward_log.csv`](live/forward_log.csv): the
composite scores, the TDA instability reading, and the resulting position targets
(baseline, combined, sizing overlay). Rows are never edited after being written.

Because each row is committed by the CI bot on the day it is computed, the git
history is a tamper-evident timestamp: the signal is provably recorded *before*
the returns it will later be scored against. This is the record no backtest can
substitute for. The daily data refresh stays ephemeral in CI — only the log is
committed, so the repo's pinned input snapshot stays pinned.

**Gap, July to December 2026.** The log holds no rows between 8 July and mid-December
2026. After the scripts moved to `scripts/`, refreshed data was saved to the wrong
folder, so every run saw the July snapshot, reported "already logged" and ended green.
GitHub then paused the schedule in September because the repo was inactive. The missing
days are **not** back-filled, since they could not be proven to be out-of-sample. Runs
now fail if the newest data is more than three days old, and unfinished UTC days are
never logged.

### Experiment: walk-forward fitted combiner — fitting does not beat the priors

`experiments/07_walkforward_combiner.py`. The capstone question: with ~1,300
daily observations, does *fitting* the feature weights beat equal weights with
economic prior signs? Pre-committed: logistic regression (sklearn defaults) on
the same 9 oriented z-features, expanding window (min 500 days), refit every
63 days, long when P(up) > 0.5.

Result (Sep 2024 – Jul 2026, identical dates, net of costs): **Sharpe 0.62 vs
0.63** for the fit-free composite — a tie — with 60% higher turnover
(0.40 vs 0.25 trades/day). The coefficient evolution explains it: across the 11
refits the fit agrees with the prior 100% of the time exactly where the sample
IC is strong (stablecoin netflow, ΔOI), disagrees 100% of the time where the
prior failed in this sample (exchange netflow, funding), and flips sign
unstably everywhere else (18–46% agreement) — i.e. the model relearns what the
ICs already showed and adds noise where there is nothing to learn.

![Fitted combiner vs fit-free](results/walkforward_combiner.png)

Conclusion: at this sample size, informed priors are as good as fitting, and
cheaper in turnover. This is why the fit-free baseline is the headline model.

### Experiment: significance layer — none of it is statistically settled

`experiments/08_significance.py`. Every Sharpe comparison in this repo,
stress-tested. Pre-committed: circular block bootstrap (21-day blocks,
B = 10,000, seed 0) on jointly resampled daily returns, plus the Probabilistic
and Deflated Sharpe Ratios (Bailey & López de Prado 2014) with the deflation
benchmark built from the 14 strategy variants this repo actually evaluated.

| Comparison | ΔSharpe | 95% CI | p (two-sided) |
|---|---|---|---|
| Baseline vs buy & hold | +0.14 | [−0.65, +0.93] | 0.69 |
| Combined (+TDA) vs baseline | +0.05 | [−0.43, +0.53] | 0.85 |
| Overlay vs baseline | +0.01 | [−0.16, +0.18] | 0.90 |

![Bootstrap distributions](results/significance_bootstrap.png)

PSR (probability the true Sharpe exceeds zero): baseline 93%, combined 95% —
suggestive, short of the conventional 97.5% bar. Deflated Sharpe: with 14
trials on this sample, *pure noise* would be expected to produce a max Sharpe
of ≈ 0.60 annualized; the probability that baseline/combined exceed that
noise benchmark is only 65%/68%.

The honest read of the whole repo, quantified: 3.6 years of daily data cannot
distinguish Sharpe differences of this size. Every equity-curve comparison
above is *descriptive*, and the baseline's drawdown reduction mostly disappears
with a one-day execution delay (experiment 09). This is precisely why the live
forward log exists — accumulating the only evidence that can settle it.

### Experiment: execution delay — the headline is fragile

`experiments/09_execution_delay.py`. The backtest fills at close t, but the score at t
needs data that is only complete at close t, so that fill is not achievable live. This
reruns the same signals with fills one and two full days later, nothing else changed.
It is a robustness check added after the other results were known, not a pre-committed
hypothesis; every delay tested is shown.

Net of 10 bps/side, identical dates (Jan 2023 – Jul 2026; buy & hold Sharpe 0.67):

| Sharpe (max drawdown) | Same close | +1 day | +2 days |
|---|---|---|---|
| Baseline | 0.80 (−30.6%) | **0.35 (−49.4%)** | 0.56 (−32.3%) |
| Combined (+TDA) | 0.85 (−28.5%) | 0.54 (−36.9%) | 0.33 (−43.6%) |

Read: with one day of delay both versions fall below buy & hold, and most of the
baseline's drawdown reduction disappears. The drop is itself noisy — block bootstrap
of the baseline difference: +0.44, 95% CI [−0.29, +1.17], p = 0.23 — and the baseline
doing better at two days than at one has no economic explanation. So this does not
prove the edge is fake; it shows the data cannot establish that it is real.

A full day is harsher than live trading, where the delay would be hours. Daily closes
cannot resolve that. The right test is hourly prices with fills after each data
source's actual publication time.

## Honest limitations

- ~1,300 daily observations ≈ 1.5 regimes; nothing here is statistically settled —
  now quantified in the significance experiment (bootstrap p ≥ 0.69 throughout).
- Daily on-chain data finalizes at the UTC close, but the backtest fills at that same
  close. One day of delay cuts the baseline Sharpe from 0.80 to 0.35 (experiment 09).
- Turnover (~0.25 flips/day) is high for a binary daily rule; the hysteresis
  experiment (below/above) shows a band only pays for itself at ~20 bps+ costs.
- With ~10 TDA variants available, trying all and keeping the best would be data
  mining. Only the two pre-committed hypotheses (landscape norms of the two clouds,
  sign −1) were evaluated and reported.

## Next steps

Hourly prices with fills after actual data publication times. Vol-targeted sizing. (Done: TDA sizing overlay; causal Mapper — negative;
norm slope — negative; hysteresis — cost-dependent; fitted combiner — tie;
significance layer — nothing statistically settled, as expected.)

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest tests/                    # engine unit tests
python scripts/download_data.py            # refresh on-chain JSONs (optional)
python scripts/fetch_prices.py             # refresh Coinbase closes (optional)
python src/signal_model.py                 # baseline: ICs + stats -> results/
python src/tda_features.py                 # regenerate TDA features (~1 min)
python experiments/01_tda_combined.py      # then any experiment, in any order
```

Python ≥ 3.10. Deterministic given the committed data snapshot.

## License & attribution

Code: MIT (see LICENSE). On-chain data in `data/*.json` is redistributed from
[Crypto Market Data](https://github.com/ErcinDedeoglu/crypto-market-data) by
Ercin Dedeoglu under CC BY 4.0 — attribution required, retained here and in any
downstream use. Price data from the Coinbase Exchange public API.
Not financial advice; research/educational use only.
