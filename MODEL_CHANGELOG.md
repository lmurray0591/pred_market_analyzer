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
| 2026-12-10 | `268a58b` | Model / Data / Risk / Execution | (1) Defaulted `live-daemon` to **maker-only** & `max_fills_per_rung=1`; (2) Added **symmetric fast-change guard** (`warming_fast` blocks `SELL_YES`, `cooling_fast` blocks `BUY_YES`); (3) Scaled HRRR trajectory by exact remaining time `(target_time - observed_at)` (no double-counting or feature distortion); (4) Built **`OnlineSelfReviewEngine`** (Empirical-Bayes auto-circuit-breaker per `station × side × regime` with legacy isolation + deduplicated unshifted online bias shift); (5) Merged `live_feature_archive.jsonl` + real Kalshi settlements into daily retraining; (6) Enabled read-only real account balance sizing in `--dry-run` | Eliminate morning-heating cold-bias (`0W/11L`, `-$29.35`), stop taker fee bleed (`$4.65`), prevent rung stacking, and auto-pause losing slices without manual intervention (plus reviewer fixes for MLP zero-variance features, nowcast double-counting, daily maker lock-out, and archive feedback loop) | Afternoon hourly dry-run still `3W/8L (27.3%)`; Daily High dry-run `11W/7L (61.1%), +$10.90` |
| 2026-12-10 | *(current)* | Data / Risk / Rules | (1) Tightened anti-adverse-selection defaults (`market_prior_weight=0.45`, `max_net_edge=0.22`); (2) Added `--overnight-only` (`02:00–12:00 UTC`) & `--open-snipe-only` (`:00:00–:01:30`) hourly daemon filters; (3) Raced **IEM `currents.json`** sub-hourly ASOS feed concurrently against NWS `/observations/latest` and AWC METAR to always pick the freshest observation | Eliminate adverse selection against sharp daytime hourly market makers | Ready for hourly dry-run |

---

## Pending / Proposed Next Changes (Not Yet Implemented)
- [x] **Model**: Exact remaining-horizon scaling `(target_time - observed_at)` for HRRR/NBM anchoring (deferred raw `obs_age_minutes` MLP feature until sufficient sub-hourly archived training samples exist).
- [x] **Model / Online Learning**: Automated `OnlineSelfReviewEngine` inside `live-daemon` with Empirical-Bayes auto-circuit-breaker per `(station, side, regime)` + deduplicated online residual bias shift.
- [x] **Execution / Rules**: Default `live-daemon` to `maker`-only, cap 1 fill per rung (`max_fills_per_rung=1`), and add symmetric fast-change guard (`warming_fast` / `cooling_fast`).
- [x] **Training Data**: Merge `live_feature_archive.jsonl` + actual Kalshi `expiration_value` settlements chronologically into retraining.

