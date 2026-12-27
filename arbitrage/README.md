# `arbitrage/` — Cross-Platform Prediction Market Arbitrage & Sharp-Consensus `+EV`

Local-first, `$0/mo` Phase 1 subsystem co-located in `pred_market_analyzer` alongside `src/` with zero breaking changes to existing threshold-ladder workflows.

## Approved Phase 1 Engines
1. **Sharp-Consensus `+EV` (Primary Scalable Engine):** Devigged Pinnacle/Circa fair odds (Power devig via `scipy.optimize.brentq`) vs. executable Kalshi & Polymarket US orderbooks; maker-preferred (`≥1.5%` maker / `≥2.5%` taker net edge), `0.25×` fractional Kelly sizing.
2. **Manual Book-First → Exchange-Second Arbitrage:** DraftKings/FanDuel/BetMGM vs. Kalshi/Polymarket US; natural rounded sportsbook stakes (`$25/$50/$100/$150/$200`), `≥1.2%` net ROI after post-Dec 31 exchange fees + `0.5¢` slippage haircut. Never automates sportsbook clicks — emits copy-pasteable alerts.
3. **APR-Gated Entertainment Dislocations:** Kalshi ↔ Polymarket US (Oscars, Grammys, Box Office) gated at `≥30%` annualized ROC (APR) for hold-to-expiry, or tagged `ENTERTAINMENT_CONVERGENCE` for human-reviewed early-exit swings.

## Quickstart CLI Commands

```bash
# 1. Verify connectivity & credentials (non-destructive; public reads work with zero keys)
uv run pred-market-arb verify-auth

# 2. One-shot live public scan (Kalshi + Polymarket US; skips optional book APIs if keys unset)
uv run pred-market-arb scan --leagues nfl,nba,nhl,oscars

# 3. Run paper-trading loop (SQLite WAL ledger + daily JSONL audit log)
uv run pred-market-arb paper-run --leagues nfl,nba,nhl,oscars --interval-seconds 60 --max-cycles 1

# 4. Evaluate Gate 1 quantitative readiness report
uv run pred-market-arb report --days 30
```

## Environment Variables

| Variable | Required? | Purpose |
| :--- | :---: | :--- |
| `KALSHI_API_KEY_ID` | Optional (read) / Required (live) | Kalshi RSA-PSS API Key UUID |
| `KALSHI_PRIVATE_KEY_PATH` or `KALSHI_PRIVATE_KEY_PEM` | Optional (read) / Required (live) | Kalshi RSA private key PEM |
| `POLYMARKET_US_API_KEY` | Optional (read) / Required (live) | Polymarket US Ed25519 API key ID |
| `POLYMARKET_US_PRIVATE_KEY` or `POLYMARKET_US_PRIVATE_KEY_PATH` | Optional (read) / Required (live) | Polymarket US Ed25519 key (base64/hex/PEM) |
| `THE_ODDS_API_KEY` | Optional | The Odds API v4 key (500 cr/mo free tier, guarded by SQLite credit tracker) |
| `SHARPAPI_KEY` | Optional | SharpAPI free tier key (12 req/min, 60s delayed DK/FD quotes) |
| `ARB_WEBHOOK_URL` | Optional | Discord/Telegram webhook for manual sportsbook arb alerts |
| `ARB_BANKROLL_USD` | Optional | Total bankroll USD (default `500.0`) |

## Safety Guardrails
- **Zero Synthetic Data:** Live `scan` and `paper-run` always hit real public APIs and skip unconfigured optional feeds rather than fabricating quotes.
- **Strict `--dry-run` Default:** `ArbExecutor(dry_run=True)` by default. Live order routing requires triple-lock opt-in: `dry_run=False`, exact phrase `I_UNDERSTAND_REAL_MONEY_AT_RISK`, and valid venue credentials.
- **Settlement-Rule Safety Matrix:** Hard-blocks 3-way vs 2-way mismatches, ambiguous side orientations, and expiry divergences; blocks NFL heavy-favorite tie asymmetry and MLB Polymarket-US LFMP vs book void divergence by default.
- **Circuit Breakers:** Daily realized loss kill switch (`$50` default) and Polymarket US 5-second stopgap circuit breaker (5-minute cooldown).
