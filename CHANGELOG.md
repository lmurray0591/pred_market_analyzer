# Changelog

All notable changes to `pred_market_analyzer` are documented in this file.

## [0.2.4] - 2026-12-15

### Kalshi Weather Index Alignment & Execution Guardrails
- **Multi-station Kalshi Weather Index baskets (`src/data/live_feeds.py`, `src/data/historical.py`)**: Added official member baskets (`KNYC` 8 airports, `KLAX` 5, `KMIA` 5, `KORD` 5) with batched live 5-min ASOS + AWC METAR fetching (`>= 80%` quorum, median `observed_at`) and composite historical basket training in `HistoricalDatasetBuilder`.
- **Official Kalshi settlement grading (`src/data/shadow_eval.py`)**: Updated `evaluate-shadow` to grade `KXTEMP*` hourly markets directly against Kalshi's official `result` and `expiration_value` (keeping unsettled Kalshi events in `pending_events` rather than falling back to single-station IEM ASOS).
- **Two-sided quotes + single best-Kelly rung per event (`src/schemas.py`, `src/execution/edge.py`, `src/execution/risk.py`, `src/execution/sniper.py`)**: Added `RiskLimits.require_two_sided_book` (rejects one-sided stub books), `RiskLimits.max_rungs_per_event` (enforced across fills, reservations, and persisted state), and Fractional Kelly ranking in `OpeningQuoteSniper.on_orderbook_batch`.
- **Tight `live-snipe` defaults & freshness gate (`src/data/quality.py`, `src/cli.py`)**: Added `--max-rungs-per-event` (default `1`), `--min-price`/`--max-price` (default `0.25`/`0.75`), `--require-two-sided` (default `True`), `--max-obs-age-minutes` (default `15.0`), and `--snipe-window` (default `180s` = 3 min) for `live-snipe`.

## [0.2.3] - 2026-12-14

### Live Kalshi RSA-PSS Order Execution
- **Kalshi API v2 RSA-PSS signing & live REST transport (`src/execution/adapter.py`, `pyproject.toml`)**: Added `cryptography`, `KalshiCredentials.from_env()` (`KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH` / `KALSHI_PRIVATE_KEY_PEM`, optional `KALSHI_BASE_URL` for demo/prod), `KalshiAdapter.build_auth_headers`, `fetch_balance_usd()`, and live RSA-PSS signed `POST /portfolio/orders`, `DELETE /portfolio/orders/{id}`, and `cancel_all`.
- **`live-snipe` CLI command (`src/cli.py`)**: Added `pred-market-sniper live-snipe` with `--live`, `--confirm-live-trading`, `--max-notional-per-event`, and `--max-worst-case-loss` caps. Refuses to trade live without credentials, confirmation phrase, and a trained per-station model bundle in `models/<STATION>/`.

## [0.2.2] - 2026-12-14

### Low-Latency Execution & Concurrency
- **Parallel multi-rung IOC order submission (`src/execution/sniper.py`, `src/execution/risk.py`, `src/execution/ws_client.py`, `src/execution/adapter.py`)**: Added `OpeningQuoteSniper.on_orderbook_batch`, `OrderbookWebSocketClient(on_batch=...)`, and `KalshiAdapter.stream_orderbook_batches` so all triggered rungs in a poll/WS burst are evaluated by descending `net_edge`, reserved atomically via `RiskManager.reserve_order` / `settle_reservation` / `release_reservation`, and submitted concurrently via `asyncio.gather` outside `_inflight_lock`.
- **Warm HTTP/TLS connection pooling (`src/execution/adapter.py`, `src/execution/sniper.py`, `src/cli.py`)**: Configured `httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=60.0)` in `KalshiAdapter`, added `warm_connection()` (`GET /exchange/status`) invoked after pre-caching and before listening, and kept the warm pool open into `sniper.run_event(..., keep_connected=True)` in `run_live_dry_run`.
- **Kalshi WebSocket v2 L2 delta state machine (`src/execution/adapter.py`)**: Added `KalshiAdapter.apply_kalshi_ws_message` supporting both `orderbook_snapshot` and incremental `orderbook_delta` payloads (fixed-point dollar and legacy cent formats, translating NO deltas to YES asks).
- **Background 5-min ASOS/SPECI observation watcher (`src/execution/sniper.py`)**: Added optional `observation_watcher` / `forecast_refresher` background task in `OpeningQuoteSniper.run_event` to refresh cached distributions mid-window when a fresher observation shifts temperature.

## [0.2.1] - 2026-12-11

### Production Guardrails & Calibration Diagnostics
- **Removed silent synthetic fallback in `live-dry-run` (`src/cli.py`)**: When no trained per-station bundle exists in `models/<STATION>/`, `run_live_dry_run` now falls back cleanly to pure live NOAA (HRRR disagreement + NBM) rather than fitting on `SyntheticWeatherGenerator`.
- **Pre-inference data quality gates (`src/data/quality.py`, `src/cli.py`)**: Added `validate_feature_snapshot` to reject stale METARs (`> 75 min`), out-of-range temperatures, implausible single-step sensor jumps (`> 15°F`), extreme live-vs-HRRR divergence (`> 20°F`), and non-causal forecast timestamps (`issued_at > target_time`).
- **JSONL shadow audit logger (`src/data/quality.py`, `src/cli.py`)**: Added `ShadowAuditLogger` (`--shadow-log logs/shadow_audit.jsonl`) to record live forecasts, Kalshi L2 best bid/ask quotes, spreads, and signals for real out-of-sample market-disagreement auditing.
- **Strict historical settlement-window causality (`src/data/historical.py`)**: Added `strict_settlement_window_minutes=15.0` and lookahead guards to `HistoricalDatasetBuilder.align` so off-hour SPECIs cannot contaminate top-of-hour settlement targets.
- **Exponential recency weighting (`src/models/persistence.py`, `ladder_xgb.py`, `nn_model.py`, `parametric_normal.py`)**: Added `compute_recency_weights` (`--recency-half-life-days 365.0`) and `sample_weight` support across all base models, with `train-station` defaulting to a 365-day lookback.
- **Walk-forward reliability & PIT diagnostics (`src/models/ensemble.py`, `src/models/persistence.py`, `src/cli.py`)**: Added `reliability_curve` (Expected Calibration Error), `randomized_pit_diagnostics` (Czado discrete PIT histogram & dispersion status), Brier Skill Score vs. NBM, and per-regime (`day`/`night`) OOF metrics.
- **Improvement backlog (`ROADMAP.md`)**: Created `ROADMAP.md` tracking future statistical, data, monitoring, and execution enhancements.

## [0.2.0] - 2026-12-11

### Bug Fixes
- **Local solar geometry & `is_daytime` fix (`src/data/features.py`)**: Replaced the UTC hour heuristic (`7.0 <= hour_frac <= 19.0`) with astronomical solar elevation & local solar time computed from station `(latitude, longitude)` and `target_time` (with built-in `KNOWN_STATION_COORDS` fallback), plus `solar_elevation_deg` and 1-hour `solar_elevation_change`.
- **Target-hour HRRR covariates (`src/data/live_feeds.py`, `src/data/features.py`)**: Extracted HRRR covariates at both `curr_idx` and `targ_idx` (`BaselineForecast.target_covariates`) and added `baseline_target_*` and `baseline_delta_*` (`target - current`) features.
- **Preserved T-group precision (`src/cli.py`, `src/models/persistence.py`)**: Removed premature integer rounding of `feature_snap.live.actual_value` in `run_live_dry_run` and added monotone survival interpolation (`interpolate_survival_to_deltas`) onto exact Kalshi strikes.

### Hourly Model & Feature Upgrades
- **Richer meteorological features (`src/data/features.py`, `src/data/feeds.py`, `src/data/live_feeds.py`)**: Added meteorological wind vector `(wind_u, wind_v)`, dewpoint depression (`live`, `baseline`, `disagreement`, `target`), barometric pressure (`pressure_hpa` from METAR `SLP`/`Axxxx` and Open-Meteo `pressure_msl`), and 3-hour pressure tendency (`pressure_tendency_3h` from METAR RMK `5appp` and multi-hour history).
- **Heteroscedastic parametric Gaussian baseline (`src/models/parametric_normal.py`)**: Added `HeteroscedasticNormalModel` (smooth NGBoost-style $\mathcal{N}(\mu(x), (\text{sigma\_scale} \cdot \sigma(x))^2)$ anchor with OOF residual log-variance modeling and OOF NLL $\sigma$-calibration).
- **Calibration, early stopping & walk-forward CV (`src/models/nn_model.py`, `src/models/ladder_xgb.py`, `src/models/ensemble.py`, `src/models/persistence.py`)**:
  - Added chronological validation split, early stopping with best-weight restoration, LR scheduling, and `state_bundle()` persistence to `LadderMLPModel`.
  - Added contiguous out-of-fold temperature calibration (`calibrate_temperature`, `calibrate_temperature_from_oof`) to `LadderXGBModel`.
  - Added regime-conditional (`day`/`night`) weight fitting and blending to `LogOddsEnsemble`.
  - Upgraded `train_station_bundle` to multi-fold expanding walk-forward CV over the 4-component ensemble (`ladder`, `nn`, `parametric`, `benchmark`).
- **Real historical data pipeline & persistence (`src/data/historical.py`, `src/models/persistence.py`, `src/cli.py`)**: Added `IEMHistoricalASOSClient`, `OpenMeteoHistoricalForecastClient`, `HistoricalDatasetBuilder`, `save_station_bundle`/`load_station_bundle`, and the `train-station` CLI command.
- **Intra-hour 5-min ASOS/SPECI & stale cache invalidation (`src/data/live_feeds.py`, `src/execution/sniper.py`)**: Added `IEMFiveMinuteASOSClient` and atomic `OpeningQuoteSniper.invalidate_forecast` / `refresh_if_newer_observation`.

### Daily High/Low Market Support
- **2°F bracket contracts (`src/schemas.py`, `src/execution/edge.py`, `src/execution/adapter.py`, `src/execution/sniper.py`, `src/backtest/engine.py`)**: Added `ContractType` (`AT_OR_ABOVE`, `AT_OR_BELOW`, `BETWEEN`), `ForecastDistribution.prob_between` / `prob_at_or_below` / `prob_for_contract`, `KalshiAdapter.fetch_event_rungs(..., include_brackets=True)`, and full bracket settlement in `EventDrivenBacktester`.
- **Daily forecasting pipeline & NWS CLI feeds (`src/models/daily.py`, `src/data/daily_feeds.py`)**: Added `DailyWeatherForecastPipeline` centered on NBM/HRRR/ECMWF/GFS consensus daily high/low (`deltas = -6..+6`), `NWSCLIBiasAdjuster` (5-min peak vs. hourly METAR bias), `apply_intraday_extreme_truncation` (`T_max_so_far`/`T_min_so_far`), `IEMNWSCLIClient`, and `OpenMeteoMultiModelDailyClient`.

### Risk & Execution Polish
- **L2 orderbook depth sweeping (`src/execution/edge.py`, `src/schemas.py`)**: Added `RiskLimits.sweep_l2_depth` and multi-level L2 ask/bid sweeping with VWAP `executable_price`, `levels_swept`, and `effective_limit_price`.
- **Correlated event-level PMF risk limits (`src/execution/risk.py`, `src/schemas.py`)**: Added `RiskLimits.max_event_worst_case_loss_usd`, `RiskManager.event_outcome_pnl_profile`, `RiskManager.event_worst_case_loss_usd`, and $O(M)$ correlated PMF worst-case loss sizing across all open rungs of an event.

## [0.1.0] - Initial Release
- Initial threshold-ladder XGBoost + PyTorch MLP + NBM log-odds ensemble, executable bid/ask edge calculator, risk manager, dry-run opening-quote sniper, and event-driven backtester.
