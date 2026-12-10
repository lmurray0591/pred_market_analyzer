# Model & Strategy Change Tracker (`MODEL_CHANGELOG.md`)

A chronological log of every model, data, execution, and risk change made to `pred_market_analyzer`, why it was made, and observed real-world results. Consult this file before making future changes so we never repeat unsuccessful experiments.

---

## Summary of Active Lessons Learned
1. **Hourly `sell_yes` during morning warming (13:00–15:00 UTC) loses heavily (`0W/11L`, `-$29.35`)**: stale METAR readings + lagging sunrise warming estimates cause systematic cold bias.
2. **Overnight hourly trading (02:00–12:00 UTC) worked well (`9W/4L`, `69.2%`, `+$7.94`)**: smooth nocturnal temperature decay aligns with the Metro Index blend.
3. **100% TAKER fills (`hybrid` mode) bleed fees (`$4.65`) and adverse selection**: crossing the spread whenever our model disagrees with sharper market makers is negative EV.
4. **Multiple fills on the same losing rung amplify drawdowns**: repeating entries across 3-minute cycles turned ~$1.30 misses into ~$4–$5 losses.
5. **Chicago (`KORD`) hourly volatility is hard to price (`4W/13L`, `-$14.88`)**: winter lake-effect shifts cause 0.05°F coin-flip misses.

---

## Change History

| Date | Commit | Category | Change Made | Rationale | Observed Result / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-05 | `8a6f5f5` | Infra | Added hourly loop to `shadow_kalshi.py` | Continuous shadow paper-trading | Baseline shadow logging established |
| 2026-12-05 | `14c760f` | Execution / Model | Added Kalshi RSA-PSS live signing, 60-day NOAA/METAR historical training, and `live-snipe` CLI | Enable end-to-end live execution | Live pipeline operational |
| 2026-12-05 | `11131c5` | Data / Model | Trained `shadow_kalshi.py` on 60-day real NOAA/METAR history; deduplicated events | Replace synthetic training data with real station history | Improved baseline calibration |
| 2026-12-05 | `393069a` | Risk / Rules | Added `0.10–0.90` price band filter, `12%` min net edge, 7-station shadow default | Avoid illiquid extreme tails & low-edge trades | Reduced tail noise |
| 2026-12-06 | `a28ca38`, `b81e031` | Execution | Switched live order submission to Kalshi V2 `/portfolio/events/orders` with `self_trade_prevention_type` | Legacy `/portfolio/orders` returned HTTP 410 | Live orders accepted cleanly |
| 2026-12-06 | `82b2b88` | Risk / Model | Added position-aware lot caps, `max_net_edge` (0.45) sanity cap, ensemble temperature calibration | Prevent over-sizing and stale-data edge outliers | Prevented runaway position sizes |
| 2026-12-06 | `830d315` | Data / Risk | Tightened price band to `0.25–0.75`, added NWS sub-hourly obs, added `0.20` logit market-prior shrinkage | Shrink overconfident model probs toward market midpoint | Reduced extreme miscalibrations |
| 2026-12-06 | `01e138e` | Infra | Added 6h historical weather cache + HTTP 429 retry/backoff | Prevent Open-Meteo/Kalshi rate-limit failures | Stable API ingestion |
| 2026-12-07 | `fb92aae` | Risk / Execution | Tightened P&L guardrails and live execution fixes | Protect small live bankroll | Lowered per-trade risk |
| 2026-12-08 | `0d827bd` | Execution / Risk | Added Maker/Hybrid execution (`--execution-style`, `--maker-ttl`, `--cancel-resting`), quarter-Kelly sizing (`--kelly-fraction 0.25`), `live_feature_archive.jsonl`, nighttime `solar_flux` fix | Enable passive quoting, Kelly sizing, and feature archiving for future retraining | Hybrid still filled 100% taker in live run (`65/65` taker fills) |
| 2026-12-09 | `fd7b749` | Data / Infra | Aligned hourly models to multi-station **Kalshi Metro Index** (LAX/NYC/CHI/MIA sub-station blend + Kalshi settled-index offset), added `reconcile_settled_trades()`, added 24/7 `live-daemon` (`0.30–0.70` band, `:56` blackout), Open-Meteo 20-min disk cache | Fix single-station vs. Kalshi Metro Index mismatch; automate continuous trading on Mac | Early morning `6W/1L (+$1.85)`, overnight `9W/4L (+$7.94)`, but **morning heating `sell_yes` (`13:00–15:00 UTC`) went `0W/11L (-$29.35)`** and `KORD` went `4W/13L (-$14.88)`. Net across 65 trades: `27W/38L (41.5%)`, `-$31.12`. |
| 2026-12-09 | `20379cc` | Data / Strategy | Added **Daily High/Low temperature** (`KXHIGH*`/`KXLOW*`) support (`daily_feeds.py`, 27 US NWS CLI stations, LST day bounds, observed-max lock-in, multi-model Open-Meteo blend, bucket probs) | Expand to higher-liquidity daily markets less sensitive to 1-hour timing lag | Running in background dry-run (`daily_dryrun.log`); awaiting Dec 9/10 settlement scoring |

---

## Pending / Proposed Next Changes (Not Yet Implemented)
- [ ] **Model**: Add `minutes_to_settlement` and `obs_age_minutes` features + morning-warming bias correction / per-hour-of-day residual calibration.
- [ ] **Model / Online Learning**: Build an automated **Online Calibration & Self-Review Engine** inside `live-daemon` that tracks rolling P&L/win-rate/bias per `(station, side, hour_bucket)` from settled trades, automatically shifts residual bias, and **auto-pauses (circuit-breaks)** any station/side/regime whose rolling performance drops below threshold.
- [ ] **Execution / Rules**: Switch hourly daemon to `maker`-only (stop paying taker fees into informed flow), cap 1 active entry per rung/event, and gate/disable `sell_yes` during rapid morning warming (13:00–15:00 UTC) until model cold-bias is fixed.
- [ ] **Training Data**: Retrain on joined `live_feature_archive.jsonl` + actual Kalshi `expiration_value` settlements to eliminate train/serve skew.
