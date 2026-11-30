# Threshold-Ladder Prediction Market Forecasting & Opening-Quote Sniper

A modular Python 3.11+ algorithmic trading and probabilistic forecasting system for threshold-ladder prediction markets (e.g., **Kalshi** hourly temperature/macro ladders and **Polymarket CLOB**), structured around a distributional **"ladder + log-odds ensemble + opening-quote sniper"** architecture.

## Architecture Overview

```text
src/
├── schemas.py                 # Strict Pydantic v2 schemas (rungs, L2 orderbooks, CDFs, risk limits)
├── cli.py                     # CLI entrypoint (--dry-run enabled by default)
├── data/
│   ├── features.py            # Live-vs-baseline disagreement features (live_actual - baseline_forecast)
│   ├── feeds.py               # DataFeed interface, METAR parser, and skewed synthetic generator
│   └── live_feeds.py          # Zero-auth NOAA METAR, HRRR CONUS, and IEM NBM public data loaders
├── models/
│   ├── base.py                # PAVA monotonicity projection & survival <-> PMF transforms
│   ├── ladder_xgb.py          # N independent binary XGBoost classifiers for P(Delta >= k)
│   ├── nn_model.py            # Lightweight PyTorch MLP with differentiable monotonicity penalty
│   ├── benchmark_feed.py      # External NBM station bulletin & Black-Scholes IV distribution adapters
│   └── ensemble.py            # Log-odds (log-linear pool) ensemble + Brier Score & exact discrete CRPS
├── execution/
│   ├── adapter.py             # ExchangeAdapter ABC + Paper, Kalshi (REST/WS stub), Polymarket (CLOB stub)
│   ├── edge.py                # Executable best-ask / best-bid net edge & exchange taker fee models
│   ├── risk.py                # Lot caps, notional caps, snipe windows, daily max-loss kill switch
│   ├── ws_client.py           # Async orderbook WebSocket listener & market-implied CDF reconstruction
│   └── sniper.py              # Pre-cached :00 Opening-Quote Sniper execution engine
└── backtest/
    └── engine.py              # Event-driven historical orderbook backtester & Sharpe/correlation report
```

## Core Mathematical Pipeline

1. **Distributional Ladder Models (`ladder_xgb.py`, `nn_model.py`)**
   Instead of assuming symmetric Gaussian residuals, $N$ binary classifiers predict exceedance probabilities $S(k) = P(\Delta \ge k)$ across discrete delta rungs $k \in \{-4, -3, \dots, +5\}$, projected onto the non-increasing cone via the Pool Adjacent Violators Algorithm (PAVA) and mapped to an $(M+1)$-bin discrete PMF.
2. **Log-Odds Ensemble (`ensemble.py`)**
   Combines the ladder XGBoost, PyTorch MLP, and independent external benchmark (e.g., NOAA NBM station bulletins or implied-volatility distribution) in log-probability space:
   $$\log P_{\text{blend}}(x) = w_1 \log P_{\text{ladder}}(x) + w_2 \log P_{\text{nn}}(x) + w_3 \log P_{\text{benchmark}}(x) - \log Z$$
   with default weights `(0.375, 0.500, 0.115)` and `scipy` weight optimization against **CRPS**, **Brier Score**, or **log-loss**.
3. **Executable-Only Edge & Opening-Quote Sniper (`edge.py`, `sniper.py`)**
   - **Long YES** net edge: $P_{\text{blend}}(Y \ge T) - \text{best\_ask} - \text{fee}(\text{best\_ask})$
   - **Short YES (Buy NO)** net edge: $\text{best\_bid} - P_{\text{blend}}(Y \ge T) - \text{fee}(\text{best\_bid})$
   - Midpoint prices are strictly excluded from trade triggers.
   - Ensemble inference is pre-cached ahead of `:00` open so opening quotes are evaluated with zero ML latency on the hot path, subject to per-trade/rung/event lot caps and a daily max-loss kill switch.

## Safety Guardrails

- `--dry-run` / `TradingMode.DRY_RUN` is **enabled by default** across all adapters and CLI commands.
- Live order submission requires valid exchange credentials, `confirm_live_trading=True`, and the explicit confirmation phrase `I_UNDERSTAND_REAL_MONEY_AT_RISK`.

## Quickstart

> **macOS note**: XGBoost requires OpenMP (`libomp.dylib`). Install via `brew install libomp` (or point `DYLD_LIBRARY_PATH` to the `libomp.dylib` bundled with `scikit-learn` / `torch`).

```bash
# With uv
uv sync --group dev
uv run pytest
uv run pred-market-sniper backtest --dry-run
uv run pred-market-sniper snipe-demo --dry-run
uv run pred-market-sniper live-dry-run --series KXTEMPLAXHS --polls 2
uv run pred-market-sniper live-dry-run --series KXTEMPNYCHS --benchmark-only --polls 2

# Or with standard venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m src.cli live-dry-run --series KXTEMPLAXHS --polls 2
```
