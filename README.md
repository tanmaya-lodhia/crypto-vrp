# The crypto variance risk premium

Is implied volatility a biased forecast of subsequent realised volatility in
crypto, and is the gap — the variance risk premium (VRP) — a harvestable premium
or compensation for crash risk?

Built on free, self-contained public data: Deribit's **DVOL** 30-day implied-vol
index (BTC & ETH) and Binance spot for realised vol. No API keys, no auth.

## Pre-registration (stated before looking — see `VOL_PROJECT_START.md`)
- **Primary:** sign and magnitude of the average VRP, and the Mincer–Zarnowitz
  slope `b` in `RV[t,t+30] = a + b·DVOL[t] + e`. Unbiased forecast ⟹ `a=0, b=1`.
- **Harvestable vs. crash compensation:** a positive mean VRP that detonates in
  selloffs is crash compensation, not alpha. The decision rule — short-vol Sharpe
  **and** its worst tail drawdown, reported together — was fixed in advance.
- **Inference discipline:** 30-day-ahead RV sampled daily ⟹ ~30-day overlapping
  windows ⟹ Newey–West / non-overlapping-monthly SEs, not naive OLS.

## Data
| series | source | span |
|---|---|---|
| DVOL (implied, 30d) | Deribit `get_volatility_index_data`, daily | 2021-03-24 → today |
| spot (realised) | Binance hourly klines (`data.binance.vision`) | 2021-03 → today |

Pull it (writes to `data/`, git-ignored):
```
python scripts/download_dvol.py            # BTC, ETH DVOL, paginated full depth
python scripts/download_binance_klines.py  # BTCUSDT, ETHUSDT hourly spot
python scripts/build_panel.py              # merged daily VRP panel -> results/
```

## Method
- Realised vol over `[t, t+30]` from hourly log returns, annualised to vol points
  (`src/crypto_vrp/rv.py`), matching DVOL's units and 30-day horizon.
- Mincer–Zarnowitz regression with Newey–West(30) SEs and a non-overlapping
  monthly cross-check (`src/crypto_vrp/regression.py`, `scripts/run_mz.py`).

## First-pass results (2021-03 → 2026-05, n≈1891 days)
| | mean VRP (vol pts) | VRP>0 | β (NW se) | β=1 reject |
|---|---|---|---|---|
| BTC | +8.3 | 75.6% | 0.65 (0.08) | p<0.001 |
| ETH | +5.4 | 66.6% | 0.70 (0.10) | p<0.01 |

Implied vol sits above subsequent realised most of the time (the premium) and
over-responds (`β<1`). OLS SEs understate the slope SE ~5× — the overlap
correction matters. See `paper/figures/implied_vs_realised_*.png`.

### Harvestable vs. crash compensation (variance swap, non-overlapping monthly, n=64)
| | mean | Sharpe (ann.) | hit | worst month | as × mean |
|---|---|---|---|---|---|
| BTC short-var | +0.137 | **1.75** | 77% | −0.569 | ~4× |
| ETH short-var | +0.107 | **0.80** | 67% | −2.097 | **~20×** |

Short variance pays a real premium and grinds up steadily, but a single crash
month erases months of carry — ETH's worst month is ~20× its average monthly
premium. Sharpe and worst tail drawdown reported together, per pre-registration:
this is harvestable carry *with* a fat left tail, i.e. partly crash compensation.
See `paper/figures/short_variance_pnl.png` (worst drawdown is the May-2021 entry).

### Crash decomposition and stability (`run_conditioning.py`)
The premium is **not uniform** — and BTC and ETH diverge sharply:

- **In-window crash split** (a ≤−10% spot day during the held month): ETH gives
  the premium *back* in crash months (mean −0.07, Sharpe −0.32, hit 41%); **BTC
  holds it** (still +0.15 mean, though Sharpe falls 2.5→0.9 and hit 80%→56%).
- **Vol regime:** carry is concentrated in the **high-DVOL tercile** (BTC Sharpe
  3.2 vs 0.1 in the low tercile; ETH similar). You are paid only for selling
  *expensive* implied vol.
- **Subsample stability:** BTC survives into the calm period (late Sharpe 1.70,
  95% CI [0.57, 3.29], excludes 0). **ETH does not** — both subsamples' Sharpe
  CIs include 0. So BTC looks like a harvestable premium; ETH is closer to crash
  compensation that is not reliably distinguishable from zero.

> Caveat: the high-DVOL tercile and the early (2021–22) subsample overlap heavily,
> so the regime and early-sample results are partly the *same* observations, not
> independent evidence. See `paper/figures/crash_decomposition.png`.

### Transaction costs (`measure_spread.py`, `run_costs.py`)
Cost is modelled as an entry haircut (sell implied at DVOL − c, hold to expiry —
cross the option spread once). The anchor is measured, not assumed: live ~30-day
ATM round-trip spreads are **BTC ≈ 0.8, ETH ≈ 2.0 vol points** (ETH ~2× wider).

| | measured spread | late-sample breakeven | survives? |
|---|---|---|---|
| BTC | 0.8 | **4.8** vol pts | yes, ~6× margin (late Sharpe ≈1.5 at cost) |
| ETH | 2.0 | **1.6** vol pts | **no** — spread exceeds breakeven, late P&L < 0 |

This is the third independent leg of the asymmetry: ETH fails on subsample
stability, crash behaviour, *and* its own measured spread; BTC passes all three.
See `paper/figures/cost_sensitivity.png`.

> Caveat: entry-cost-only is *favourable* — it ignores rolling and the spot
> delta-hedge bleed, so even BTC's margin is an upper bound. The delta-hedged
> straddle layer stress-tests this. 2026 spreads also understate the thinner
> 2021-22 book, but the verdict is drawn on the late sample where current quotes
> are most representative.

### Delta-hedged short straddle (`options.py`, `run_straddle.py`)
The realistic, path-dependent test: a 1-month ATM straddle priced at DVOL[t] with
Black-Scholes (r=0, K=spot), delta-hedged daily along the realized spot path,
selling at the bid (measured option half-spread) and paying a per-rehedge spot
cost. This is the only test that prices gamma path-dependence and hedge slippage.

Both-frictions result (5bp hedge + measured entry spread, per unit spot):
| | full Sharpe | crash months | late-sample Sharpe (95% CI) |
|---|---|---|---|
| BTC | **1.62** | +0.40 (holds) | 1.08 **[−0.00, 2.77]** |
| ETH | 0.87 | −0.83 (loses) | 0.74 [−0.30, 2.05] |

It confirms the cross-asset ranking but correctly tempers BTC: full-sample and
crash-month evidence is solid, but the late-sample Sharpe CI just touches zero
under full frictions — BTC is harvestable and economically meaningful, yet the
recent-only evidence is suggestive rather than decisive (and n≈42 late months is
small). ETH is not reliably harvestable on any cut. The cumulative-P&L figure
(`paper/figures/straddle_pnl.png`) shows BTC grinding up through 2023-26 while
ETH flattens from ~2024 — the late-sample divergence, visually.

## Status
Empirical core complete: MZ bias, premium, crash decomposition, costs, and the
delta-hedged straddle all point to **BTC harvestable / ETH crash-compensation**,
each on multiple independent legs with frictions anchored in measured spreads.

## Paper
A full first-draft LaTeX paper is in `paper/main.tex` (13 pp, compiles clean):
*Harvestable Premium or Crash Compensation? The Crypto Variance Risk Premium in
Bitcoin and Ethereum.* Framed around the equity systematic-vs-idiosyncratic VRP
distinction — BTC behaves like the index (harvestable), ETH like a high-beta
single name (crash compensation), with measured liquidity the proposed gate.
Build: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

### Realised-vol estimator robustness (`run_rv_robustness.py`)
Rebuilding forward RV from 5-minute bars (`CRYPTO_VRP_INTERVAL=5m
download_binance_klines.py`) instead of hourly: the premium and sub-one slope
survive for both assets and the BTC≫ETH ranking holds (ETH is *weaker* at 5-min).
But the premium shrinks ~⅓ — hourly understates RV and overstates the premium —
and ETH's forecast-bias joint null is no longer rejected at 5-min (p=0.27, vs BTC
p=0.003). Magnitude is estimator-sensitive; the ranking is not. See
`results/rv_robustness.md`.

### Forward surface collector (`collect_surface.py`)
Daily snapshot of the live Deribit surface for the liquid alts (SOL, XRP, AVAX,
TRX) plus BTC/ETH controls, writing raw per-instrument IV and a ~30-day ATM
IV/spread summary under `data/`. No free *historical* alt IV exists, so run this
daily to accumulate the dataset a future cross-section paper needs.

Scheduled on this machine as a Windows task `CryptoVRP-SurfaceSnapshot` (daily
12:00 local, `StartWhenAvailable` so a missed run fires on next wake; logs to
`data/collector.log`). Manage it with:
```
Get-ScheduledTaskInfo -TaskName CryptoVRP-SurfaceSnapshot   # last run / result
Start-ScheduledTask    -TaskName CryptoVRP-SurfaceSnapshot   # run now
Unregister-ScheduledTask -TaskName CryptoVRP-SurfaceSnapshot # remove
```

## Next (writeup polish, not new risk)
- Final eyeball of the `references.bib` crypto cites is done (Crossref-verified:
  Alexander–Imeraj 2023 = Quant. Finance 23(5):799–817).
- Optional: 5-minute realised-vol robustness pass; forward alt-coin surface
  collector to seed the true cross-section (future paper).

## Deployable strategy (personal use)
Translating the research into a live short-vol strategy, phased
signal → paper → live. **Advisory only so far; nothing places orders.**

Rules straight from the paper: BTC only (ETH not harvestable); sell vol *only when
implied is expensive* (top-DVOL-tercile regime filter — the premium concentrates
there); **defined risk always** (short iron condor with long protective wings,
never naked, because the premium is given back in crashes); size to a fixed
max-loss budget per cycle.

- **Phase 1 — signal engine (`run_signal.py`, done):** pulls live DVOL, the BTC
  surface and recent spot, and emits an ENTER/FLAT call with a concrete condor and
  size. Pure logic in `signal.py` (unit-tested). Logs to `results/signals.csv`.
  Run: `python scripts/run_signal.py 10000 0.02` (capital, risk fraction).
  > Note: USD max-loss is a Phase-1 approximation (Deribit BTC options are
  > inverse-settled); made exact in the Phase-2 paper layer.
- **Strategy backtest (`run_strategy_backtest.py`):** point-in-time rolling-threshold
  regime timing (no look-ahead) + a modelled iron condor. The regime filter trades
  only ~19% of months but with a conditional Sharpe ~3 and cuts max drawdown ~20×
  (variance-swap maxDD −0.57 → −0.025); deployed Sharpe at constant size is *lower*
  than always-on (idle capital), so its value is survivability and safe up-sizing,
  not a fully-invested return boost. The defined-risk condor caps the tail but the
  wings eat most of the carry (Sharpe ~0.4 deployed), the honest cost of not being
  naked. Condor is modelled (BS + skew), so suggestive only.
- **Phase 2 — paper trading (`run_paper.py`, done):** opens/marks/settles the condor
  on live Deribit quotes with **exact inverse-settlement P&L** (`paper.py`), the
  thing Phase 1 only approximated. Realistic fills (sell shorts at bid, buy wings at
  ask), Deribit delivery price at expiry, state in `data/paper_state.json`, closed
  trades in `data/paper_ledger.csv`. No real orders. Run daily alongside the signal.
  Shared live fetchers now in `crypto_vrp/live.py`.
  > Inverse nuance the exact math captures: in a crash the BTC-denominated loss
  > *grows* as spot falls and your BTC collateral devalues at the same time.

  Scheduled as Windows task `CryptoVRP-PaperTrade` (daily 12:05 local, logs to
  `data/paper.log`), so the open→mark→settle lifecycle runs itself once the regime
  turns elevated. Manage with `Get-ScheduledTaskInfo` / `Start-ScheduledTask` /
  `Unregister-ScheduledTask -TaskName CryptoVRP-PaperTrade`.
- **Phase 3 — live execution tooling (`go_live.py`, armed):** turns an ENTER signal
  into concrete Deribit order tickets. Pure logic in `execution.py` (hard micro-size
  cap of 0.1 BTC, preflight gate). **Default mode prints tickets to place by hand**
  (no keys, no code can fire an order). `--submit` uses the API, defaulting to
  **testnet** (no real money); `--submit --mainnet` is real money behind env keys,
  the size/loss caps, and a typed confirmation — meant to be run *by you*.
  > Honest size floor: Deribit's minimum order is 0.1 BTC, so the smallest real
  > condor risks a few hundred USD (shown before you act), not "a few dollars".
  > Going live is gated on the signal being ENTER — it refuses to sell cheap vol.

> This is a tail-risky short-volatility carry strategy with a modest (~1) Sharpe,
> not an alpha printer; the regime filter and the wings are what make it
> survivable. Run at small size.

## Tests
`pytest` (35 tests, ~5s): `python -m pytest`. Known-answer coverage of the BS
pricing/greeks and delta-hedged straddle (`test_options.py`), realised-vol
recovery on a constant-vol series (`test_rv.py`), MZ coefficient recovery and the
HAC-vs-OLS overlap correction (`test_regression.py`), and the grid / crash
conditioner / cost-breakeven / bootstrap-CI logic (`test_strategy.py`).

## Layout
```
src/crypto_vrp/   data loaders, realised vol, MZ regression, plot style
scripts/          download + build + analysis entry points
results/          merged panels (git-ignored)
paper/figures/    tracked figures
```
