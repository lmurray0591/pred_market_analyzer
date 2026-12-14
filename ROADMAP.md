# Improvement Roadmap (`pred_market_analyzer`)

A prioritized backlog of statistical, modeling, data-engineering, and execution improvements to incrementally harden live Kalshi weather forecasting and trading performance.

---

## Priority 1 — Data Hygiene & Historical Fidelity

- [ ] **NOAA AWS S3 HRRR GRIB archive loader (`noaa-hrrr-bdp-pds`)**:
  - *Why:* Open-Meteo's historical forecast API stitches archived runs, whereas NOAA's public S3 HRRR archive stores exact `f01`/`f02` forecast files issued at each cycle hour (`t-1h` / `t-2h`), guaranteeing zero issuance-time leakage and exposing ~20+ additional HRRR surface/boundary-layer variables (2m RH, PBL height, sensible heat flux, 850mb temp, soil moisture).
  - *Target files:* `src/data/historical.py`
- [ ] **Automated daily historical dataset builder (IEM NWS CLI + archived NBM/HRRR/ECMWF/GFS)**:
  - *Why:* Pair `IEMNWSCLIClient` with archived daily forecasts and intraday `T_max_so_far` snapshots (at 08:00, 11:00, 14:00, 17:00 local) so `DailyWeatherForecastPipeline` can be trained and persisted per station via a `train-daily-station` CLI command.
  - *Target files:* `src/data/daily_feeds.py`, `src/models/daily.py`, `src/cli.py`
- [ ] **Local disk caching (Parquet/NPZ) for historical archives**:
  - *Why:* Avoid re-downloading 2–3 years of hourly IEM ASOS + Open-Meteo data on every retraining run; support incremental daily append.
  - *Target files:* `src/data/historical.py`

---

## Priority 2 — Statistical Calibration & Ensemble Regularization

- [ ] **Pairwise residual correlation diagnostics & L2/Dirichlet ensemble weight regularization**:
  - *Why:* When `LadderXGBModel` and `HeteroscedasticNormalModel` share features, their OOF errors can correlate strongly ($r > 0.85$). Adding a small L2 penalty toward prior weights in `LogOddsEnsemble.fit_weights` prevents L-BFGS-B from overfitting noisy OOF folds.
  - *Target files:* `src/models/ensemble.py`
- [ ] **Per-rung Platt / isotonic recalibration on walk-forward OOF logits**:
  - *Why:* Scalar temperature scaling corrects global over/under-confidence, but extreme tail rungs (`-4`, `+5`) can still exhibit asymmetric S-curve bias. Per-rung OOF calibration improves tail pricing where Kalshi taker fees are lowest.
  - *Target files:* `src/models/ladder_xgb.py`, `src/models/nn_model.py`
- [ ] **Permutation feature importance & automated feature pruning**:
  - *Why:* With 55+ engineered features, pruning zero-importance or collinear features on walk-forward CRPS reduces variance and improves generalization.
  - *Target files:* `src/models/persistence.py`
- [ ] **Conditional regime weighting beyond binary day/night**:
  - *Why:* Coastal/lake stations (`KLAX`, `KBOS`, `KORD`) behave differently under onshore vs. offshore wind and clear vs. overcast skies. Test 4-regime conditioning (e.g., `day_clear`, `day_cloudy`, `night_clear`, `night_cloudy`).
  - *Target files:* `src/models/ensemble.py`, `src/models/persistence.py`

---

## Priority 3 — Production Monitoring, Drift Detection & Shadow Analytics

- [x] **Shadow audit evaluation CLI (`evaluate-shadow`)**:
  - *Done:* Implemented `src/data/shadow_eval.py` and `pred-market-sniper evaluate-shadow` joining `logs/shadow_audit.jsonl` (hourly METAR + daily NWS CLI) to compute realized P&L, Win Rate, Model vs. Kalshi Mid Brier/BSS, and market-disagreement Pearson/Spearman correlation.
- [ ] **Rolling 14-day live drift monitor & auto-halt**:
  - *Why:* NOAA upgrades HRRR/NBM periodically and ASOS sensors get recalibrated. If rolling 14-day live BSS vs. NBM or Kalshi mid drops below threshold, automatically down-weight or halt live trading and alert.
  - *Target files:* `src/execution/risk.py`, `src/data/quality.py`

---

## Priority 4 — Execution, Sizing & Market Microstructure

- [ ] **Fractional Kelly / edge-scaled position sizing**:
  - *Why:* Currently `RiskManager` sizes up to `min(available_size, max_lots_per_trade, ...)` regardless of whether net edge is `+10%` or `+35%`. Fractional Kelly sizing ($f^* = \lambda \cdot \frac{p - c}{1 - c}$) allocates more capital to high-conviction disagreements while reducing variance on marginal trades.
  - *Target files:* `src/execution/risk.py`
- [x] **Live background 5-min ASOS/SPECI watcher integrated into `OpeningQuoteSniper.run_event`**:
  - *Done:* Added `observation_watcher` / `forecast_refresher` background task in `OpeningQuoteSniper.run_event` plus parallel multi-rung IOC submission (`on_orderbook_batch`), `RiskManager` in-flight reservations, and warm HTTP/TLS keep-alive pooling.
- [ ] **Authenticated Kalshi WebSocket L2 streaming (`wss://.../ws/v2`) & RSA-PSS signed REST order execution**:
  - *Why:* `KalshiAdapter.apply_kalshi_ws_message` already parses `orderbook_snapshot` and incremental `orderbook_delta` frames, and `OpeningQuoteSniper` submits parallel IOCs over warm HTTP/TLS sockets. What remains for full sub-second live sniping is adding `cryptography` RSA-PSS request/WS handshake signing using your Kalshi API key + private PEM to stream live authenticated `orderbook_delta` feeds and execute `POST /portfolio/orders` / `DELETE /portfolio/orders`.
  - *Target files:* `src/execution/adapter.py`, `pyproject.toml`
- [ ] **US-East (`us-east-1`) VPS deployment (systemd / Docker)**:
  - *Why:* Running from a local laptop over Wi-Fi adds ~60–150ms of round-trip network latency to Kalshi's matching engine compared to ~2–10ms from a US-East cloud VPS, increasing adverse selection on stale opening quotes. Package a minimal Docker/systemd runner with automated hourly/daily scheduling and log rotation.
  - *Target files:* `Dockerfile`, `deploy/`
- [ ] **Cross-rung arbitrage execution module**:
  - *Why:* `EventOrderbookState` already detects vertical-spread monotonicity violations (`higher_best_bid > lower_best_ask`), but does not yet submit paired atomic IOC legs when gross lock-in exceeds 2x taker fees.
  - *Target files:* `src/execution/ws_client.py`, `src/execution/sniper.py`
