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

## Next
- **Refine the crash conditioner:** drawdown-from-ATH is too persistent in crypto
  (BTC sits below peak 43/64 months) to isolate crash entries — switch to a
  realised-vol regime or ex-post in-window-crash split.
- **Straddle robustness layer:** delta-hedged short straddle from the live Deribit
  surface, to add hedge-frictions realism on top of the variance-swap result.
- Term structure (short vs long expiries) from the live option surface.

## Layout
```
src/crypto_vrp/   data loaders, realised vol, MZ regression, plot style
scripts/          download + build + analysis entry points
results/          merged panels (git-ignored)
paper/figures/    tracked figures
```
