# BTC On-Chain Composite Signal — a fit-free baseline, plus a TDA extension

A daily long/flat BTC timing model built from free on-chain and derivatives data,
with **zero parameters fitted on returns**: feature signs are economic priors,
weights are equal. On top of it, a topological data analysis (TDA) layer —
persistent homology as a causal crash-warning feature, Mapper as an exploratory
regime map. The point of this repo is not the Sharpe; it is the research process:
data validation against an independent source, strict no-look-ahead construction,
and negative results reported instead of tuned away.

## TL;DR (Dec 2022 – Jul 2026, net of 10 bps/side, real Coinbase prices)

| | 7 on-chain + 2 TDA | 7 on-chain baseline | Buy & hold |
|---|---|---|---|
| Sharpe (ann. 365) | **0.85** | 0.80 | 0.66 |
| CAGR | 30.6% | 29.2% | 36.1% |
| Max drawdown | **−28.5%** | −30.6% | −53.1% |
| Time in market | 46% | 49% | 100% |

![Equity curves](results/tda_equity_comparison.png)

Three things a reviewer should know up front:

1. **The data source's price proxy silently broke in 2026** — reserve_usd is computed
   with a frozen constant (88,847.1) all year. Caught by cross-validating against
   Coinbase closes; all results use real prices. Details below.
2. **Two features have the "wrong" sign in this sample** (exchange netflow, MVRV).
   They are reported as-is; flipping signs on the sample that revealed them would be
   in-sample fitting.
3. **TDA has zero 1-day predictive power (IC ≈ 0) but real 21-day power (IC 0.06–0.10)**
   — an early-warning indicator, not short-horizon alpha, consistent with Gidea & Katz (2018).

## Repository map

```
.
├── signal_model.py        # baseline: features -> composite score -> long/flat backtest
├── tda_features.py        # persistent homology: sliding-window Rips H1 -> landscape norms
├── tda_backtest.py        # baseline vs TDA-only vs combined comparison
├── mapper_analysis.py     # Mapper regime graph (exploratory, in-sample by design)
├── download_data.py       # pulls the 9 on-chain JSONs from the source repo
├── fetch_prices.py        # pulls BTC-USD daily closes from Coinbase (no API key)
├── data/                  # committed snapshot: inputs are pinned so results reproduce
│   ├── *.json             # on-chain metrics (CC BY 4.0, see Attribution)
│   ├── btc_usd_coinbase_close.csv
│   └── tda_features.csv   # derived; regenerate with tda_features.py (~1 min)
└── results/               # committed: stats (JSON), figures (PNG), Mapper HTML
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
flat otherwise, **executed with a 1-day lag**, 10 bps/side on turnover.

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
look-ahead bias. The causal version (walk-forward node assignment) is future work.

## Honest limitations

- ~1,300 daily observations ≈ 1.5 regimes; nothing here is statistically settled.
- Daily on-chain data finalizes at the UTC close; live execution carries data latency
  the backtest ignores.
- Turnover (~0.25 flips/day) is high for a binary daily rule; hysteresis is the
  obvious first fix.
- With ~10 TDA variants available, trying all and keeping the best would be data
  mining. Only the two pre-committed hypotheses (landscape norms of the two clouds,
  sign −1) were evaluated and reported.

## Next steps

Hysteresis band on the score; vol-targeted sizing; TDA as position-sizing overlay at
its actual (21-day) horizon, with a volatility-residual check to confirm the norms
are not repackaged realized vol; walk-forward fitted combiner benchmarked against
this fit-free baseline; causal Mapper regime assignment.

## Reproduce

```bash
pip install -r requirements.txt
python download_data.py    # refresh on-chain JSONs (optional; snapshot committed)
python fetch_prices.py     # refresh Coinbase closes (optional)
python signal_model.py     # baseline: ICs + stats -> results/
python tda_features.py     # persistence features -> data/ (~1 min)
python tda_backtest.py     # baseline vs TDA comparison -> results/
python mapper_analysis.py  # Mapper regime map -> results/
```

Python ≥ 3.10. Deterministic given the committed data snapshot.

## License & attribution

Code: MIT (see LICENSE). On-chain data in `data/*.json` is redistributed from
[Crypto Market Data](https://github.com/ErcinDedeoglu/crypto-market-data) by
Ercin Dedeoglu under CC BY 4.0 — attribution required, retained here and in any
downstream use. Price data from the Coinbase Exchange public API.
Not financial advice; research/educational use only.
