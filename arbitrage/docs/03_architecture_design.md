# Stage 3: System Architecture & Build Specification (`arbitrage/`)

**Date:** December 27, 2026  
**Stage:** 3 of 5 — System Architect  
**Inputs:** [01_feasibility_investigation.md](file:///home/antigravity/lmurray0591/pred_market_analyzer/arbitrage/docs/01_feasibility_investigation.md), [02_roi_evaluation.md](file:///home/antigravity/lmurray0591/pred_market_analyzer/arbitrage/docs/02_roi_evaluation.md), [pyproject.toml](file:///home/antigravity/lmurray0591/pred_market_analyzer/pyproject.toml), [adapter.py](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py), [edge.py](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/edge.py)  
**Approved Scope (Checkpoint 1 — CONDITIONAL GO, $0/mo Phase 1):**
1. **Primary Scalable Engine:** Sharp-consensus `+EV` trading on Kalshi & Polymarket US (devigged Pinnacle/Circa fair odds; maker-preferred, `0.25×` Kelly sizing).
2. **Short-Term Bankroll Builder:** Manual Soft Sportsbook (DraftKings/FanDuel) ↔ Exchange (Kalshi/Polymarket US) arbitrage alerts ("Book First → Exchange Hedge Second").
3. **Secondary Entertainment Engine:** Kalshi ↔ Polymarket US Entertainment/Culture dislocations (Oscars, Grammys, box office) gated at **≥30% annualized ROC (APR)** for hold-to-expiry, or tagged `CONVERGENCE_SWING` for human-approved early-exit trades.
4. **Explicitly Out of Scope:** Pure Kalshi ↔ Polymarket US taker-taker HFT arb (negative EV post-Dec 31 at 3.49¢ fee floor), automated sportsbook clicking/browser automation, and any paid API/VPS spend in Phase 1.

---

## 1. System Overview & Data Flow

The `arbitrage/` package is a self-contained, async-first Python 3.11+ subsystem co-located in `pred_market_analyzer` with **zero breaking changes to `src/`** and **zero new third-party dependencies** (reusing `httpx`, `pydantic>=2.7`, `cryptography>=42.0`, `numpy`, `scipy`, and stdlib `sqlite3`).

```mermaid
flowchart LR
    subgraph Feeds["Venue Connectors (arbitrage/connectors/)"]
        K["kalshi.py\nexternal-api-read.kalshi.com\nRSA-PSS Auth"]
        P["polymarket_us.py\ngateway.polymarket.us\napi.polymarket.us (Ed25519)"]
        S["sportsbooks.py\nThe Odds API (500 cr/mo guard)\nSharpAPI Free (12 req/min)"]
    end

    subgraph Core["Matching & Detection"]
        M["matcher.py\nCanonical League/Team IDs\nSettlement Safety Matrix\nSide-Inversion Guard"]
        D["detector.py\n1. Sharp +EV (0.25x Kelly)\n2. Book->Exchange Arb\n3. >=30% APR Entertainment"]
    end

    subgraph Runtime["Validation & Execution"]
        PT["paper_trader.py\nSQLite + JSONL Audit\n5s / 20s Quote Persistence\nCLV & Gate 1 Report"]
        EX["executor.py\n--dry-run Default\nLive Opt-In Guardrails\nManual Book Alert Formatter"]
    end

    K --> M
    P --> M
    S --> M
    M --> D
    D --> PT
    D --> EX
    PT -->|"pred-market-arb report"| R["Gate 1 Pass / Fail Dashboard"]
    EX -->|"Copy-Paste Alert / Webhook"| U["Operator (Manual Sportsbook Leg)"]
```

---

## 2. Local-First vs. Cloud Deployment Analysis

### Deployment Architecture Comparison

| Dimension | Local-First (macOS / Linux Workstation or Home Mini-PC) | US-East Cloud VPS (Hetzner / DO / Vultr, ~$6–$12/mo) | Serverless Cloud (Google Cloud Run / AWS Lambda) |
| :--- | :--- | :--- | :--- |
| **Phase 1 Monthly Cost** | **$0/mo** (matches Checkpoint 1 budget) | $6–$12/mo (violates $0/mo Phase 1 gate) | $0–$15/mo (free tier limited; cold starts + egress) |
| **Network Latency to Exchanges** | 25–80 ms RTT (residential broadband; ample for pre-game `+EV` maker orders & 20s manual book arbs) | **2–15 ms RTT** (Ashburn/NY/Chicago POPs near Kalshi & Cloudflare/Polymarket US) | 15–50 ms RTT + cold-start jitter (500ms–3s) |
| **24/7 Uptime & Reliability** | Moderate (laptop sleep/Wi-Fi drops unless on always-on Linux box or `caffeinate`/`systemd`) | **High (99.9%+)** via `systemd` or Docker restart policies | High for HTTP triggers; poor for stateful WebSocket/5s-persistence loops |
| **GeoComply & IP Reputation Risk** | **Lowest Risk.** Residential US IP; manual sportsbook app runs natively on user's phone/browser on same home network. Zero datacenter-IP flags on public REST reads. | **Low for Exchanges / Fatal for Sportsbooks.** Exchanges allow VPS IPs; NEVER touch sportsbook apps/logins from VPS (GeoComply ban). Cloudflare may rate-limit shared VPS IPs on `gateway.polymarket.us`. | **Moderate.** Shared cloud egress IPs frequently trigger Cloudflare 429s on `gateway.polymarket.us` and Kalshi public reads. |
| **Secrets & Key Security** | Keys stay on local encrypted disk (`~/.config/pred-market-arb/.env` + `chmod 600` PEM files) | Requires SSH hardening + env/secret management | Native Secret Manager, but adds IAM/deploy overhead |
| **Maintenance Overhead** | Minimal (`uv run pred-market-arb ...`; zero Docker/SSH/firewall ops) | Low–Moderate (OS patches, `systemd`, log rotation) | Moderate (container builds, IAM, stateless DB migration to Cloud SQL/Postgres) |

### Recommended Phase 1 Runtime (Local-First, $0/mo)
- **Execution Command:** Run directly via `uv run pred-market-arb paper-run ...` on the user's macOS or Linux machine.
- **Storage:** Local SQLite database (`data/arbitrage/paper_ledger.db`, WAL mode enabled for concurrent `report` reads while `paper-run` writes) + append-only daily JSONL audit log (`data/arbitrage/audit_YYYYMMDD.jsonl`).
- **Optional Background Scheduling (Zero Cost):**
  - **macOS:** `launchd` plist (`~/Library/LaunchAgents/com.predmarket.arb.plist`) running `paper-run` during peak pre-game windows (e.g., 16:00–23:30 ET) or continuous daemon with `KeepAlive`.
  - **Linux:** `systemd --user` unit or `cron` invoking `uv run pred-market-arb scan` every 15 minutes during active slates.
- **Zero-Friction Phase 2/3 Cloud Upgrade Path (Post-Gate 2, $5K+ Bankroll):**
  - Because `arbitrage/` is 100% pure Python + SQLite/JSONL with all config injected via environment variables, moving to a US-East VPS ($6–$12/mo) requires only:
    1. A single `Dockerfile` (`python:3.12-slim` + `uv sync --frozen --no-dev`) with a mounted `/app/data` volume.
    2. Switching sportsbook alerts from stdout to Discord/Telegram webhook (`ARB_WEBHOOK_URL`) so the operator still places manual sportsbook bets from their **personal phone/home IP** (never from the VPS).
    3. Optionally swapping `sqlite3` for Postgres/TimescaleDB only at Tier 3 ($25K+).

---

## 3. Exact Package Layout & `pyproject.toml` Additions

### Directory & Module Layout

```text
arbitrage/
├── __init__.py                     # Package version & public exports
├── config.py                       # Env-loaded ArbConfig (bankroll split, fee flags, thresholds, paths)
├── schemas.py                      # Canonical Pydantic v2 frozen models (Events, Quotes, Pairs, Signals, Gate1)
├── fees.py                         # Exact post-Dec 31 Kalshi ($0.0001 + NFL maker) & Polymarket US (0.0695) fees
├── matcher.py                      # Deterministic team/award canonicalizer, side-inversion guard, settlement matrix
├── detector.py                     # Engine 1 (+EV / 0.25x Kelly), Engine 2 (Book->Exch Arb), Engine 3 (>=30% APR Ent)
├── paper_trader.py                 # SQLite WAL + JSONL logger, 5s/20s quote-persistence verifier, CLV & Gate 1 report
├── executor.py                     # Strict --dry-run executor, live opt-in guardrails, stopgap breaker, manual book alerts
├── cli.py                          # `pred-market-arb` CLI entrypoint (verify-auth, scan, paper-run, report)
├── connectors/
│   ├── __init__.py
│   ├── base.py                     # Async rate-limiter (token bucket), HTTP retry/backoff helper, VenueConnector ABC
│   ├── kalshi.py                   # Kalshi v2 REST (dual read/write host + fallback, RSA-PSS auth, Sports/Ent parser)
│   ├── polymarket_us.py            # Polymarket US REST (gateway public reads + api Ed25519 auth, long/short mapping)
│   └── sportsbooks.py              # The Odds API (500 cr/mo budget guard) + SharpAPI Free + devigging math
├── docs/
│   ├── 01_feasibility_investigation.md
│   ├── 02_roi_evaluation.md
│   └── 03_architecture_design.md   # This document
└── tests/
    ├── __init__.py
    ├── conftest.py                 # Shared fixtures: synthetic quotes, mock httpx transports, temp SQLite DB
    ├── test_schemas_and_fees.py    # Schema invariants, Kalshi $0.0001/NFL maker fees, PM US 0.0695 fees
    ├── test_connectors.py          # Mocked Kalshi/PM US/OddsAPI/SharpAPI parsing, Ed25519 signing, credit guard
    ├── test_matcher.py             # Team/slug normalization, side-inversion assertions, settlement safety matrix
    ├── test_detector.py            # Devigging, +EV 0.25x Kelly, Book->Exch arb net ROI, >=30% APR gate
    ├── test_paper_trader.py        # SQLite/JSONL persistence, 5s/20s survival, CLV t-test, Gate 1 report verdict
    ├── test_executor_and_cli.py    # --dry-run default, live confirmation phrase guard, stopgap handling, CLI args
    └── test_live_smoke.py          # Opt-in (`-m live`) public read & authenticated dry-run verification (Stage 5)
```

### Exact `pyproject.toml` Additions (Stage 4 Implementation)

Only three minimal sections in [pyproject.toml](file:///home/antigravity/lmurray0591/pred_market_analyzer/pyproject.toml) will be updated — `src/` and `pred-market-sniper` remain untouched:

```toml
[project.scripts]
pred-market-sniper = "src.cli:main"
pred-market-arb = "arbitrage.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src", "arbitrage"]

[tool.pytest.ini_options]
testpaths = ["tests", "arbitrage/tests"]
asyncio_mode = "auto"
addopts = "-v --tb=short"
markers = [
    "live: opt-in live network smoke tests (public reads & authenticated dry-run only; never places live orders)",
]
```

> **Dependency Note:** `pyproject.toml` already includes `pydantic>=2.7`, `httpx>=0.27`, `cryptography>=42.0`, `numpy>=1.26`, `scipy>=1.12`, `pytest`, and `pytest-asyncio`. No new packages need to be installed for Phase 1.

---

## 4. Core Data Schemas (`arbitrage/schemas.py`)

All models use Pydantic v2 with `ConfigDict(frozen=True)` and strict validation. **Design Rule (inherited from [edge.py](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/edge.py#L3-L8)):** Every trading decision uses executable `best_bid` / `best_ask` (with available size) — **never midpoints**.

### Enumerations

```python
class Venue(str, Enum):
    KALSHI = "kalshi"
    POLYMARKET_US = "polymarket_us"
    PINNACLE = "pinnacle"
    CIRCA = "circa"
    DRAFTKINGS = "draftkings"
    FANDUEL = "fanduel"
    BETMGM = "betmgm"


class MarketCategory(str, Enum):
    SPORTS_ML = "sports_ml"  # Single-game 2-way moneyline (NFL, NBA, MLB, NHL)
    SPORTS_FUTURES = "sports_futures"  # Championship futures (SB, NBA, NHL, MLB)
    ENTERTAINMENT = "entertainment"  # Oscars, Grammys, Golden Globes, Box Office


class League(str, Enum):
    NFL = "nfl"
    NBA = "nba"
    MLB = "mlb"
    NHL = "nhl"
    OSCARS = "oscars"
    GRAMMYS = "grammys"
    BOX_OFFICE = "box_office"
    OTHER = "other"


class SettlementRuleCompat(str, Enum):
    VERIFIED_COMPATIBLE = "verified_compatible"
    TIE_DIVERGENCE_WARNING = (
        "tie_divergence_warning"  # Regular-season NFL tie: Kalshi $0.50 vs Book void
    )
    RAINOUT_LFMP_WARNING = "rainout_lfmp_warning"  # MLB cancellation: PM US LFMP vs Book void
    SOURCE_CUTOFF_WARNING = (
        "source_cutoff_warning"  # Entertainment source/cutoff/dead-heat needs review
    )
    BLOCKED = "blocked"  # 3-way vs 2-way, inverted sides, mismatched rules


class ExecutionRole(str, Enum):
    MAKER = "maker"
    TAKER = "taker"


class SignalStrategy(str, Enum):
    SHARP_EV = "sharp_ev"
    BOOK_EXCHANGE_ARB = "book_exchange_arb"
    ENTERTAINMENT_APR_ARB = "entertainment_apr_arb"
    ENTERTAINMENT_CONVERGENCE = "entertainment_convergence"
```

### Canonical Models

| Model | Key Fields & Invariants |
| :--- | :--- |
| **`CanonicalEvent`** | `event_key: str` (deterministic, e.g. `nfl:2026-12-27:SF@KC` or `oscars:2027:best_picture:the_odyssey`), `category: MarketCategory`, `league: League`, `start_time_utc: datetime`, `settlement_time_utc: datetime`, `home_entity_id: str \| None`, `away_entity_id: str \| None`, `outcome_entity_id: str` (the specific team/nominee whose YES resolution is quoted), `display_name: str`, `is_regular_season: bool = True`. |
| **`BookLevel`** | `price: float` (`0.0001 <= price <= 0.9999`), `size: float` (`> 0.0`; float to support Polymarket US `0.01` partial contracts). |
| **`VenueQuote`** | `venue: Venue`, `event_key: str`, `outcome_entity_id: str`, `venue_market_id: str` (Kalshi ticker, PM US slug, or Odds API event ID), `venue_side_label: str` (e.g., `"YES"`, `"LONG"`, `"SHORT"`, `"ML_AWAY"`), `yes_bid: float \| None`, `yes_ask: float \| None`, `yes_bid_size: float`, `yes_ask_size: float`, `bids: tuple[BookLevel, ...]`, `asks: tuple[BookLevel, ...]`, `american_odds: int \| None`, `decimal_odds: float \| None`, `series_ticker: str \| None`, `fee_multiplier: float = 1.0`, `is_maker_fee_series: bool = False`, `min_tick_size: float = 0.01`, `fetched_at_utc: datetime`, `source_delay_seconds: float = 0.0`. Validators reject crossed books (`yes_bid >= yes_ask`) and enforce executable prices. |
| **`MatchedMarketPair`** | `pair_id: str`, `event: CanonicalEvent`, `leg_a: VenueQuote`, `leg_b: VenueQuote`, `leg_a_buys_outcome_yes: bool`, `leg_b_buys_outcome_yes: bool` (explicit orientation proof!), `settlement_compat: SettlementRuleCompat`, `warning_codes: tuple[str, ...]`, `matched_at_utc: datetime`, `side_orientation_verified: bool`. Validator enforces `side_orientation_verified == True` whenever `settlement_compat != BLOCKED`. |
| **`EvSignal`** | `signal_id: str`, `event: CanonicalEvent`, `quote: VenueQuote`, `target_side: Literal["BUY_YES", "BUY_NO"]`, `execution_role: ExecutionRole`, `target_price: float`, `sharp_fair_prob: float`, `sharp_sources: tuple[Venue, ...]`, `devig_method: Literal["power", "multiplicative"]`, `gross_edge: float`, `fee_per_contract: float`, `net_edge: float`, `kelly_fraction: float` (`0.25`), `recommended_contracts: int`, `recommended_stake_usd: float`, `available_size: float`, `created_at_utc: datetime`. |
| **`ArbSignal`** | `signal_id: str`, `pair: MatchedMarketPair`, `book_venue: Venue`, `book_outcome_name: str`, `book_american_odds: int`, `book_decimal_odds: float`, `book_stake_usd: float` (rounded natural `$25/$50/$100`), `exchange_venue: Venue`, `exchange_market_id: str`, `exchange_side: Literal["BUY_YES", "BUY_NO"]`, `exchange_limit_price: float`, `exchange_contracts: int`, `exchange_fee_usd: float`, `slippage_haircut_usd: float` (`0.005 * contracts`), `total_outlay_usd: float`, `guaranteed_payout_usd: float`, `net_profit_usd: float`, `net_roi: float`, `created_at_utc: datetime`. |
| **`EntertainmentDislocationSignal`** | `signal_id: str`, `pair: MatchedMarketPair`, `strategy: Literal[ENTERTAINMENT_APR_ARB, ENTERTAINMENT_CONVERGENCE]`, `buy_yes_venue: Venue`, `buy_yes_price: float`, `buy_no_venue: Venue`, `buy_no_price: float`, `gross_dislocation: float`, `estimated_fees: float`, `net_return: float`, `lockup_days: float`, `annualized_roc_apr: float`, `requires_human_approval: bool = True`, `recommended_contracts: int`, `created_at_utc: datetime`. |
| **`PaperTrade`** | `trade_id: str`, `signal_id: str`, `strategy: SignalStrategy`, `event_key: str`, `venue: Venue`, `venue_market_id: str`, `side: str`, `execution_role: ExecutionRole`, `entry_price: float`, `contracts: float`, `stake_usd: float`, `fee_usd: float`, `slippage_usd: float`, `expected_net_edge: float`, `persisted_5s: bool \| None`, `persisted_20s: bool \| None`, `price_at_5s: float \| None`, `price_at_20s: float \| None`, `status: Literal["OPEN", "SETTLED", "EXPIRED_UNFILLED"]`, `realized_pnl_usd: float \| None`, `opened_at_utc: datetime`, `settled_at_utc: datetime \| None`. |
| **`ClvSnapshot`** | `snapshot_id: str`, `signal_id: str`, `event_key: str`, `outcome_entity_id: str`, `signal_entry_prob: float`, `closing_fair_prob: float`, `closing_sources: tuple[Venue, ...]`, `clv_delta: float` (`closing_fair_prob - signal_entry_prob` for YES, sign-flipped for NO), `captured_at_utc: datetime`, `minutes_before_start: float`. |
| **`Gate1Metrics`** | `window_start_utc: datetime`, `window_end_utc: datetime`, `total_qualified_signals: int`, `signals_per_week: float`, `ev_sample_size: int`, `ev_mean_clv: float \| None`, `ev_clv_pvalue: float \| None`, `arb_sample_size: int`, `arb_mean_net_roi: float \| None`, `persistence_5s_rate: float \| None`, `persistence_20s_rate: float \| None`, `side_inversion_errors: int`, `unflagged_settlement_errors: int`, `gate1_status: Literal["PASS", "FAIL", "INSUFFICIENT_DATA"]`, `failed_criteria: tuple[str, ...]`. |

---

## 5. Venue Connectors (`arbitrage/connectors/`)

### 5.1 Shared Base & Rate Limiting (`arbitrage/connectors/base.py`)
- **`AsyncTokenBucket`**: Async rate limiter configurable per venue (`rate_per_sec`, `burst`) plus exponential backoff with jitter on HTTP `429` / `503`.
- **`VenueConnector` ABC**: Async context manager (`connect()`, `disconnect()`, `verify_auth() -> AuthStatus`, `fetch_quotes(...) -> list[VenueQuote]`).

### 5.2 Kalshi Connector (`arbitrage/connectors/kalshi.py`)
- **Dual Read/Write Endpoints (with Safe Fallback):**
  - Default Read Host (`GET`): `https://external-api-read.kalshi.com/trade-api/v2` (override via `KALSHI_READ_BASE_URL` or `KALSHI_BASE_URL`).
  - Default Write Host (`POST`/`DELETE`): `https://external-api.kalshi.com/trade-api/v2` (override via `KALSHI_WRITE_BASE_URL` or `KALSHI_BASE_URL`).
  - Automatic fallback to `https://api.elections.kalshi.com/trade-api/v2` if `external-api-read.kalshi.com` returns DNS/connection error (or if user explicitly sets `KALSHI_BASE_URL` to the demo host `https://demo-api.kalshi.co/trade-api/v2`).
- **Authentication (Reusing Repo Logic):**
  - Loads credentials via [`KalshiCredentials.from_env()`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L310-L343) (`KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH` / `KALSHI_PRIVATE_KEY_PEM`).
  - Reuses the exact RSA-PSS SHA-256 MGF1 signing logic from [`KalshiAdapter.build_auth_headers()`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L411-L445) signing `{timestamp_ms}{METHOD}{full_path_without_query}`.
  - `verify_auth()` executes signed `GET /portfolio/balance` (read-only, zero trade risk) and reports balance in USD.
- **Market Discovery & Orderbook Fetching:**
  - Sports single-game series: `KXNFLGAME`, `KXNBAGAME`, `KXNHLGAME`, `KXMLBGAME`.
  - Sports futures series: `KXSB`, `KXNBA`, `KXNHL`, `KXMLB`.
  - Entertainment series: `KXOSCARPIC`, `KXOSCARACT`, `KXOSCARACTRESS`, `KXGRAMMYAOTY`, `KXGRAMMYBNA`, plus dynamic discovery via `GET /series?category=Entertainment`.
  - Public rate limit hygiene: Unauthenticated reads throttle to `<= 4 req/s` (token bucket) to avoid `429` bursts; authenticated reads throttle to `<= 15 req/s` (Basic tier = 20 req/s).
  - Orderbook parsing: Reuses the fixed-point `orderbook_fp` (`yes_dollars` / `no_dollars` → YES bids & YES asks at `1.0 - p_no`) + legacy cent fallback from [`KalshiAdapter.parse_kalshi_orderbook_message()`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L525-L583).
  - **2-Market-Per-Game Normalization:** Kalshi lists two separate binary tickers per game (e.g., `KXNFLGAME-26DEC27SFKC-SF` and `...-KC`). Each ticker emits a `VenueQuote` keyed to its specific `outcome_entity_id` (`SF` or `KC`).
- **Exact Fee Schedule (`arbitrage/fees.py`):**
  - Direct-member precision: **`$0.0001` rounding** (`math.ceil(raw_fee * 10_000 - 1e-12) / 10_000`), NOT `$0.01` (configurable `direct_member=True` default).
  - Taker fee: $M \times 0.07 \times C \times p \times (1 - p)$ where $M$ is fetched from `GET /series` (`fee_multiplier`, default `1.0`).
  - Maker fee: `$0.00` on standard series; $M \times 0.0175 \times C \times p \times (1 - p)$ on designated maker-fee series (`DESIGNATED_MAKER_FEE_SERIES = {"KXNFLGAME", "KXNBAGAME_PROP", ...}` — inspectable/overridable via `series` metadata).

### 5.3 Polymarket US Connector (`arbitrage/connectors/polymarket_us.py`)
- **Endpoints:**
  - **Public Reads (No Auth):** `https://gateway.polymarket.us`
    - `GET /v1/markets?categories=sports&closed=false&limit=100` (paginated)
    - `GET /v1/markets?categories=culture&closed=false&limit=100` (**CRITICAL:** category is `culture`, NOT `entertainment`!)
    - `GET /v1/markets/{slug}/bbo` (fast top-of-book bid/ask + size; `/v1/markets` list omits live BBO!)
    - `GET /v1/markets/{slug}/book` (full L2 depth for sizing/slippage)
  - **Authenticated Trading & Verification:** `https://api.polymarket.us`
    - `GET /v1/account/balances` (used by `verify-auth`)
    - `POST /v1/orders/preview` (used for **authenticated dry-run validation** in Stage 5 and pre-trade verification — returns estimated fees/slippage without placing an order!)
    - `POST /v1/orders` (live order placement — strictly blocked unless live guardrails pass)
    - `DELETE /v1/orders/{order_id}` (cancel)
- **Ed25519 Authentication:**
  - Env vars: `POLYMARKET_US_API_KEY` (UUID key ID), `POLYMARKET_US_PRIVATE_KEY` (base64 or hex 32-byte/64-byte Ed25519 seed/key, or `POLYMARKET_US_PRIVATE_KEY_PATH`).
  - Uses `cryptography.hazmat.primitives.asymmetric.ed25519.Ed25519PrivateKey` (already installed in `pyproject.toml`).
  - Signs `f"{timestamp_ms}{METHOD.upper()}{path_without_query}".encode("utf-8")` and sets headers:
    - `X-PM-Access-Key`: API key ID
    - `X-PM-Timestamp`: Unix epoch milliseconds (within ±30s of server time)
    - `X-PM-Signature`: Base64-encoded 64-byte Ed25519 signature
- **1-Market `long`/`short` Game Mapping (Zero Side-Inversion Design):**
  - Polymarket US represents a single-game moneyline as **one** market slug (e.g., `aec-nfl-sf-kc-2026-12-27-v2`) with `marketSides` (`long` = away team `SF`, `short` = home team `KC`).
  - The connector parses `marketSides` metadata explicitly (never assuming order without checking team name/abbreviation!) and emits **two complementary `VenueQuote` objects** from the single orderbook:
    1. Away team quote (`venue_side_label="LONG"`): `yes_bid = book.best_bid`, `yes_ask = book.best_ask`, `yes_bid_size = book.best_bid_size`, `yes_ask_size = book.best_ask_size`.
    2. Home team quote (`venue_side_label="SHORT"`): `yes_bid = round(1.0 - book.best_ask, 4)`, `yes_ask = round(1.0 - book.best_bid, 4)`, `yes_bid_size = book.best_ask_size`, `yes_ask_size = book.best_bid_size`.
  - Respects dynamic `orderPriceMinTickSize` (e.g., `$0.001` sub-cent ticks on NFL/NBA) and `minimumTradeQty` (down to `0.01`).
- **Rate Limit & Latency Stopgap:**
  - Token bucket capped at `<= 15 req/s` (well under 25 req/s shared IP/CF POP limit).
  - Detects HTTP `400`/`503` containing `"Order Processing Max Delay Exceeded"` as a `PolymarketStopgapError` to trigger the executor circuit breaker.
- **Exact Post-Dec 31 Fee Schedule (`arbitrage/fees.py`):**
  - API Taker Fee (baseline 2027 steady state, ignoring expiring 70% promo):
    $$\text{Fee}_{\text{taker}} = 0.0695 \times C \times p \times (1 - p)$$
  - Straight-market Maker Fee (Tier 1 `<$10M/mo`): **`$0.00`**.

### 5.4 Sportsbook & Sharp Oracle Connector (`arbitrage/connectors/sportsbooks.py`)
- **Provider 1 — The Odds API (`https://api.the-odds-api.com/v4`, Free 500 Credits/Mo):**
  - Env var: `THE_ODDS_API_KEY`.
  - Queries `GET /v4/sports/{sport_key}/odds` with `regions=us,eu`, `markets=h2h`, `bookmakers=pinnacle,circa,draftkings,fanduel`, `oddsFormat=decimal`.
  - **Strict Credit-Budget Guard (Mandatory for $0/mo):**
    - Persists every call's `x-requests-used` and `x-requests-remaining` response headers in SQLite (`api_credit_usage` table).
    - Configurable monthly soft cap (`max_monthly_credits: int = 450`, leaving 50-credit buffer for CLV closing snapshots) and per-day budget (`daily_credit_budget: int = 15`, ~2–3 targeted scans during peak pre-game hours).
    - If budget is exhausted, raises `CreditBudgetExhausted` (caught gracefully so Kalshi/Polymarket US/SharpAPI scanning continues uninterrupted!).
    - `/v4/sports` and `/v4/sports/{sport_key}/events` are 0-credit endpoints and used freely for schedule discovery.
- **Provider 2 — SharpAPI Free (`https://api.sharpapi.io/v1`, 12 req/min, 60s delay, $0/mo):**
  - Env var: `SHARPAPI_KEY` (optional; gracefully skipped if unset).
  - Provides continuous DraftKings + FanDuel moneyline polling at `<= 10 req/min` (leaving headroom under 12 req/min) without burning The Odds API credits.
  - Marks all emitted `VenueQuote` objects with `source_delay_seconds=60.0` so the paper trader logs delay metadata clearly.
- **Odds Conversion & Devigging Math (`arbitrage/connectors/sportsbooks.py`):**
  - American → Decimal: $d = 1 + A/100$ if $A > 0$, else $d = 1 + 100/|A|$.
  - Implied raw probability: $q_i = 1 / d_i$, overround $S = q_1 + q_2 > 1$.
  - **Power Devig (Default for Pinnacle/Circa):** Solve $q_1^k + q_2^k = 1$ for $k > 1$ via `scipy.optimize.brentq` (1D bounded root on $[1.0, 10.0]$); fair probabilities are $p_i = q_i^k$. *(Power devig outperforms multiplicative on favorites/underdogs by accounting for favorite-longshot bias.)*
  - **Multiplicative Devig (Fallback / Comparison):** $p_i = q_i / (q_1 + q_2)$.
  - **Sharp Consensus Blending:** When both Pinnacle and Circa are present, compute equal-weighted (or inverse-overround-weighted) average of their devigged fair probabilities: $p_{\text{fair}} = \frac{\sum w_j p_{j}}{\sum w_j}$ where $w_j = 1 / \max(\text{overround}_j - 1, 0.005)$.

---

## 6. Cross-Platform Matcher & Settlement-Rule Validator (`arbitrage/matcher.py`)

### 6.1 Deterministic League & Team Canonicalizer
- **No blind fuzzy matching for automated execution.** Maintain complete deterministic alias dictionaries in `arbitrage/matcher.py` for:
  - **NFL (32 teams):** e.g., `SF` ← `{"sf", "sfo", "49ers", "san francisco", "san francisco 49ers", "saners"}`, `KC` ← `{"kc", "chiefs", "kansas city", "kansas city chiefs", "kanchi"}`, `BUF` ← `{"buf", "bills", "buffalo", "buffalo bills", "bufbil"}`, `LAR` ← `{"lar", "la rams", "los angeles rams", "los angeles r"}`, `NO` ← `{"no", "nola", "nola saints", "new orleans saints"}`, etc.
  - **NBA (30 teams)**, **MLB (30 teams)**, **NHL (32 teams)**.
- **Game Matching Key:** `(league, canonical_away_team, canonical_home_team, utc_game_date)` with a **±12-hour `start_time_utc` tolerance window** to handle UTC midnight rollovers on US West Coast night games.
- **Side-Orientation Verification Invariant (Zero Side-Inversion Bugs):**
  - Before constructing a `MatchedMarketPair`, the matcher asserts:
    1. Both legs resolve on the **exact same `CanonicalEvent.event_key`**.
    2. For a hedge pair (arb), `leg_a.outcome_entity_id != leg_b.outcome_entity_id` (opposite teams in a 2-way game) OR (`leg_a.outcome_entity_id == leg_b.outcome_entity_id` and one leg buys YES while the other buys NO).
    3. For Polymarket US `long`/`short`, verify that `long` team matches `away_entity_id` (or explicitly invert if Polymarket's `marketSides` metadata lists home as `long`, logging an audit warning). Any ambiguity sets `settlement_compat = SettlementRuleCompat.BLOCKED`.

### 6.2 Entertainment Award & Nominee Matcher
- Canonicalizes `(award_show, ceremony_year, category_slug, normalized_nominee)`:
  - Award show aliases: `{"oscars", "academy awards", "99th academy awards"} → "oscars"`.
  - Category aliases: `{"best picture", "bestpic", "oscarpic"} → "best_picture"`; `{"album of the year", "aoty"} → "aoty"`; `{"best new artist", "bna"} → "bna"`.
  - Nominee normalization: lowercase, strip punctuation/leading `"the "`, map known slug abbreviations (e.g., `odysse` / `ODY` → `the_odyssey`, `youcan` / `YOU` → `you_can_see_everything`) via explicit per-season alias table + exact normalized-title match.
  - All Entertainment matches default `requires_human_approval = True` for live orders.

### 6.3 Settlement-Rule Safety Matrix

| Condition Detected | `SettlementRuleCompat` | Warning Code | Detector Action |
| :--- | :--- | :--- | :--- |
| 3-way regulation line (`h2h_3_way` / soccer draw) matched to 2-way exchange market | `BLOCKED` | `THREE_WAY_VS_TWO_WAY` | **Hard reject** (no signal emitted) |
| Side orientation or team/nominee mapping ambiguous | `BLOCKED` | `SIDE_ORIENTATION_UNVERIFIED` | **Hard reject** |
| Resolution deadlines diverge by >24h (sports) or >7d (futures/awards) | `BLOCKED` | `EXPIRY_MISMATCH` | **Hard reject** |
| Regular-season NFL game across Exchange ↔ Sportsbook with heavy favorite (`p > 0.70` or `p < 0.30`) | `TIE_DIVERGENCE_WARNING` | `NFL_TIE_HEAVY_FAV_ASYMMETRY` | **Block arb signal** (tie costs −30¢ on Kalshi vs $0 void on book); allow `+EV` with warning |
| Regular-season NFL game across Exchange ↔ Sportsbook near 50/50 (`0.30 <= p <= 0.70`) | `TIE_DIVERGENCE_WARNING` | `NFL_TIE_MINOR_ASYMMETRY` | Allow with explicit alert warning |
| MLB single-game across Polymarket US ↔ Sportsbook | `RAINOUT_LFMP_WARNING` | `MLB_PM_LFMP_VS_BOOK_VOID` | **Block arb signal** by default (configurable override only after weather check) |
| Entertainment/Awards (Oscars/Grammys/Box Office) across Kalshi ↔ Polymarket US | `SOURCE_CUTOFF_WARNING` | `ENT_VERIFY_SOURCE_AND_DEAD_HEAT` | Allow scanner & paper signals; require human rulebook check before live execution |
| Verified 2-way NBA/NHL/NFL-playoff/MLB(Kalshi↔Book) ML with matching OT rules & deadlines | `VERIFIED_COMPATIBLE` | `()` | **Full green light** |

---

## 7. Signal Detection & Sizing (`arbitrage/detector.py`)

### Engine 1: Sharp-Consensus `+EV` (Primary Scalable Engine)
1. **Inputs:** Exchange `VenueQuote` (Kalshi or Polymarket US) + devigged Pinnacle/Circa consensus `p_fair` for the same `outcome_entity_id`.
2. **Candidate Price Evaluation (Maker-Preferred, Never Midpoints):**
   - **Maker candidate (BUY YES):** Join or improve best bid by 1 tick (`p_maker = min(yes_bid + tick, yes_ask - tick)` if spread ≥ 2 ticks, else `yes_bid`), using venue's exact **maker** fee (`$0.00` on Polymarket US & standard Kalshi; `0.0175 * M * p * (1-p)` on Kalshi NFL).
   - **Taker candidate (BUY YES):** Executable `yes_ask`, using venue's exact **taker** fee (`0.07 * M * p * (1-p)` Kalshi; `0.0695 * p * (1-p)` PM US).
   - Symmetrically evaluate **BUY NO** using `1 - yes_bid` (taker) and `1 - yes_ask + tick` (maker) against `1 - p_fair`.
3. **Edge Thresholds (from Stage 2):**
   - `net_edge = p_fair_side - p_exec - fee_per_contract`
   - Emit `EvSignal` if:
     - `execution_role == MAKER` and `net_edge >= 0.015` (**≥1.5%**)
     - `execution_role == TAKER` and `net_edge >= 0.025` (**≥2.5%**)
   - Reject if `p_exec < 0.05` or `p_exec > 0.95` (extreme tail noise) or `available_size < min_contracts`.
4. **0.25× Fractional Kelly Sizing:**
   - Effective unit cost $c = p_{\text{exec}} + \text{fee}$, payout = `$1.00`, net win odds $b = \frac{1 - c}{c}$.
   - Full Kelly fraction: $f^* = \frac{p_{\text{fair}} \cdot b - (1 - p_{\text{fair}})}{b} = \frac{p_{\text{fair}} - c}{1 - c}$.
   - Recommended stake:
     $$\text{stake\_usd} = \min\Big(0.25 \times f^* \times \text{venue\_bankroll},\; \text{max\_trade\_usd},\; \text{available\_size} \times c\Big)$$
   - `recommended_contracts = floor(stake_usd / c)`.

### Engine 2: Manual Soft Sportsbook ↔ Exchange Arbitrage (Bankroll Builder)
1. **Eligibility Gate:** `pair.settlement_compat == VERIFIED_COMPATIBLE` (or `NFL_TIE_MINOR_ASYMMETRY` if explicitly enabled), soft book in `{DRAFTKINGS, FANDUEL, BETMGM}`, exchange in `{KALSHI, POLYMARKET_US}`.
2. **Arb Math (Book First → Exchange Hedge Second):**
   - Suppose soft book offers Team A at decimal odds $d_{\text{book}}$ (implied $q_{\text{book}} = 1 / d_{\text{book}}$) and Exchange offers **opposing leg** (Team B YES or Team A NO) at executable ask $p_{\text{exch}}$.
   - Choose a **natural rounded sportsbook stake** $S_{\text{book}} \in \{25, 50, 100, 150, 200\}$ (account-longevity rule: never bet `$73.42`!) bounded by `max_book_stake_usd` and exchange top-of-book depth.
   - Equal-payout hedge contract count:
     $$C = \text{round}\big(S_{\text{book}} \times d_{\text{book}}\big)$$
   - Exchange outlay = $C \times p_{\text{exch}}$, exact post-Dec 31 exchange fee $F_{\text{exch}}(C, p_{\text{exch}})$, plus mandatory **`0.5¢` slippage haircut** ($0.005 \times C$).
   - Total outlay = $S_{\text{book}} + C \cdot p_{\text{exch}} + F_{\text{exch}} + 0.005 \cdot C$.
   - Guaranteed payout = $\min(S_{\text{book}} \cdot d_{\text{book}},\; C \cdot 1.00)$.
   - Net ROI:
     $$r_{\text{net}} = \frac{\text{Guaranteed Payout} - \text{Total Outlay}}{\text{Total Outlay}}$$
3. **Threshold:** Emit `ArbSignal` only if **`r_net >= 0.012` (≥1.2% net ROI after fees + 0.5¢ slippage)**, matching Stage 2 Gate 1.

### Engine 3: APR-Gated Entertainment Dislocations (Secondary)
1. **Scope:** Kalshi ↔ Polymarket US only (`MarketCategory.ENTERTAINMENT`). Never uses sportsbook odds APIs.
2. **Hold-to-Expiry Gate (Hard ≥30% APR):**
   - Compute best maker-taker (or taker-taker if >5¢ blowout) net return $r_{\text{net}}$ after exact post-Dec 31 fees and lockup duration $D = \max(1.0,\; (\text{settlement\_time\_utc} - \text{now}).\text{days})$.
   - Annualized ROC:
     $$\text{APR} = r_{\text{net}} \times \frac{365}{D}$$
   - Emit `ENTERTAINMENT_APR_ARB` **only if `APR >= 0.30` AND `net_spread >= 0.015`** (1.5¢). Automatically rejects low-APR traps like 77-day Oscars at 1.3% net (6.2% APR).
3. **Early-Exit Convergence Tag:**
   - If `APR < 0.30` but `gross_dislocation >= 0.025` (≥2.5¢) and both venues have ≥$100 depth, emit `ENTERTAINMENT_CONVERGENCE` with `requires_human_approval = True` (never auto-executed as hold-to-expiry).

---

## 8. Paper Trader, CLV Logger & Gate 1 Dashboard (`arbitrage/paper_trader.py`)

### 8.1 Persistence Layer (SQLite WAL + JSONL Audit)
- **JSONL Audit Log (`data/arbitrage/audit_YYYYMMDD.jsonl`):** Append-only line-delimited JSON of every raw signal, persistence check, and simulated fill for forensic replay.
- **SQLite Schema (`data/arbitrage/paper_ledger.db`, `PRAGMA journal_mode=WAL`):**
  - `signals (signal_id TEXT PK, strategy TEXT, event_key TEXT, outcome_entity_id TEXT, venue TEXT, venue_market_id TEXT, side TEXT, execution_role TEXT, entry_price REAL, fair_prob REAL, expected_net_edge REAL, net_roi REAL, apr REAL, settlement_compat TEXT, side_orientation_verified INT, payload_json TEXT, created_at_utc TEXT)`
  - `quote_persistence_checks (check_id TEXT PK, signal_id TEXT FK, delay_seconds INT, still_executable INT, rechecked_price REAL, rechecked_size REAL, rechecked_net_edge REAL, checked_at_utc TEXT)`
  - `paper_trades (trade_id TEXT PK, signal_id TEXT FK, strategy TEXT, venue TEXT, venue_market_id TEXT, side TEXT, execution_role TEXT, entry_price REAL, contracts REAL, stake_usd REAL, fee_usd REAL, slippage_usd REAL, status TEXT, realized_pnl_usd REAL, opened_at_utc TEXT, settled_at_utc TEXT)`
  - `clv_snapshots (snapshot_id TEXT PK, signal_id TEXT FK, event_key TEXT, outcome_entity_id TEXT, signal_entry_prob REAL, closing_fair_prob REAL, clv_delta REAL, closing_sources TEXT, minutes_before_start REAL, captured_at_utc TEXT)`
  - `api_credit_usage (id INTEGER PK AUTOINCREMENT, provider TEXT, endpoint TEXT, credits_used INT, credits_remaining INT, recorded_at_utc TEXT)`

### 8.2 Quote-Persistence Verification (5s Exchange / 20s Manual Book)
- Whenever `paper-run` logs a qualifying signal, it schedules lightweight async re-checks via `asyncio.create_task`:
  - **Exchange (`EvSignal`, `EntertainmentDislocationSignal`):** Re-fetch target venue BBO at **`t + 5s`** (and optional `t + 15s`) and record whether `rechecked_net_edge >= threshold` with `rechecked_size >= recommended_contracts`.
  - **Manual Sportsbook (`ArbSignal`):** Re-fetch exchange BBO at **`t + 20s`** (simulating human time to place the book bet first and then hedge on the exchange) and record whether net ROI still clears `>= 0.0` (non-losing) and `>= 0.012` (full target).

### 8.3 CLV Tracking & `pred-market-arb report` (Gate 1 Dashboard)
- **Closing Line Capture:** For every logged `+EV` event, `paper-run` schedules a targeted Pinnacle/Circa closing-line fetch **5–15 minutes before `start_time_utc`** (using reserved Odds API credits) and computes `clv_delta = closing_fair_prob - entry_price` (for BUY YES) or `(1 - closing_fair_prob) - (1 - entry_price)` (for BUY NO).
- **Gate 1 Report (`pred-market-arb report`):** Queries SQLite and evaluates all **5 Stage 2 Gate 1 criteria**:
  1. **Signal Volume:** `total_qualified_signals >= 100` AND `signals_per_week >= 20.0`.
  2. **`+EV` CLV Proof:** `ev_mean_clv >= 0.015` (+1.5%) AND one-sided one-sample t-test (`scipy.stats.ttest_1samp(..., popmean=0.0, alternative="greater")`) `p < 0.05`.
  3. **Arb Net ROI:** `arb_mean_net_roi >= 0.012` (+1.2% after post-Dec 31 fees + 0.5¢ slippage).
  4. **Quote Persistence:** `persistence_5s_rate >= 0.60` (exchange) AND `persistence_20s_rate >= 0.60` (manual book, when arb signals exist).
  5. **Execution Hygiene:** `side_inversion_errors == 0` AND `unflagged_settlement_errors == 0`.
- Outputs a crisp ASCII summary table (plus optional `--json` flag) with overall verdict: `PASS` (ready for Gate 1 Micro-Live), `INSUFFICIENT_DATA` (<100 signals), or `FAIL` (lists exact failed criteria).

---

## 9. Live-Guarded Executor & Alert Formatter (`arbitrage/executor.py`)

### 9.1 Safety & Live Opt-In Guardrails (Matching `src/` Conventions)
- **Strict `--dry-run` Default:** `ArbExecutor(dry_run=True)` by default. In dry-run mode, `execute_ev_signal()` calls Polymarket US `POST /v1/orders/preview` (if credentials configured) or local simulation, and never calls `POST /portfolio/events/orders` or `POST /v1/orders`.
- **Triple-Lock Live Opt-In:** Live order submission requires **ALL THREE**:
  1. CLI flag `--live` (`dry_run=False`).
  2. Exact confirmation phrase matching [`LIVE_TRADING_CONFIRMATION_PHRASE`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/schemas.py#L11): `--confirm-live-trading="I_UNDERSTAND_REAL_MONEY_AT_RISK"`.
  3. Valid venue credentials loaded from environment variables.
- **Hard Risk Guardrails:**
  - `max_stake_per_trade_usd` (default `$25.00` for Tier 1 Micro-Live)
  - `max_exposure_per_event_usd` (default `$50.00`)
  - `daily_max_loss_usd` (default `$50.00` kill switch, persisted to SQLite/JSON)
  - `min_book_depth_multiplier` (default `1.5×` order size)
- **Polymarket US 5-Second Stopgap Circuit Breaker:**
  - Any `PolymarketStopgapError` (`Order Processing Max Delay Exceeded`) immediately trips a 5-minute cooldown on Polymarket US order routing, logs a critical alert, and cancels any resting unhedged orders on the event.
  - For two-leg exchange execution (only when explicitly enabled on APR-gated Entertainment), always submit the **thinner/slower leg first** (`FOK` or resting maker), and only fire the liquid hedge upon confirmed fill.

### 9.2 Copy-Pasteable Manual Sportsbook Alert Formatter
For `ArbSignal`, `executor.py` NEVER touches any sportsbook API or browser. Instead, it emits a structured terminal alert (and optional Discord/Telegram webhook POST if `ARB_WEBHOOK_URL` is set):

```text
========================================================================
[ARB ALERT +1.74% NET] NFL: SF 49ers @ KC Chiefs (2026-12-27 21:25 UTC)
Settlement: VERIFIED_COMPATIBLE | Book Delay: 0s | Persist Target: 20s
------------------------------------------------------------------------
STEP 1 (BOOK FIRST - MANUAL):
  Venue:  DraftKings
  Bet:    SF 49ers ML @ +115 (2.150 decimal)
  Stake:  $50.00  -->  Payout if SF wins: $107.50
STEP 2 (EXCHANGE HEDGE SECOND - ONLY AFTER STEP 1 CONFIRMED):
  Venue:  Kalshi  (Ticker: KXNFLGAME-26DEC27SFKC-SF)
  Action: BUY NO  108 contracts @ $0.4900  (Cost: $52.92 + Fee: $1.89)
  Total Outlay: $104.81 + $0.54 slippage buffer = $105.35
  Guaranteed Payout: $107.50  |  Est. Net Profit: +$2.15 (+2.04% / +1.53% post-slippage)
========================================================================
```

---

## 10. CLI Specification (`arbitrage/cli.py`) & Stage 4/5 Test Blueprint

### 10.1 CLI Subcommands (`uv run pred-market-arb <command>`)

| Subcommand | Purpose | Key Flags |
| :--- | :--- | :--- |
| **`verify-auth`** | Non-destructive credential & connectivity check for Kalshi (`GET /portfolio/balance`), Polymarket US (`GET /v1/account/balances` + optional `POST /v1/orders/preview` dry-run), The Odds API (remaining credits via `GET /v4/sports`), and SharpAPI. | `--venues kalshi,polymarket_us,odds_api,sharpapi` `--preview-order` (runs PM US `/v1/orders/preview` only, zero live orders) |
| **`scan`** | One-shot cross-venue scan printing matched markets, settlement compatibility, and detected `+EV` / Book-Arb / Entertainment signals. | `--leagues nfl,nba,nhl,mlb,oscars,grammys` `--dry-run` (default) `--json` `--use-odds-api` (default off unless explicitly enabled or within budget) `--min-ev-maker 0.015` `--min-arb-roi 0.012` `--min-apr 0.30` |
| **`paper-run`** | Continuous paper-trading loop: polls Kalshi, Polymarket US, and free sportsbook feeds, logs signals to SQLite + JSONL, runs 5s/20s quote-persistence checks, and captures closing lines for CLV. | `--leagues nfl,nba,nhl,oscars` `--interval-seconds 60` `--max-cycles N` (optional bound for testing) `--bankroll-usd 500` `--db-path data/arbitrage/paper_ledger.db` `--webhook-url ""` |
| **`report`** | Generates the Gate 1 quantitative validation dashboard from SQLite (`paper_ledger.db`), checking all 5 Stage 2 thresholds. | `--db-path data/arbitrage/paper_ledger.db` `--days 30` `--json` |

### 10.2 Stage 4 & Stage 5 Test Blueprint (`arbitrage/tests/`)

1. **`test_schemas_and_fees.py`**
   - Rejects crossed orderbooks (`yes_bid >= yes_ask`), verifies `MatchedMarketPair` side-orientation invariant.
   - Verifies Kalshi `$0.0001` direct-member fee rounding at $p=0.50, 0.25, 0.10$, designated NFL maker fee (`0.0175`), and standard maker fee (`0.00`).
   - Verifies Polymarket US post-Dec 31 taker fee (`0.0695 * C * p * (1-p)`) and `$0.00` maker fee.
2. **`test_connectors.py`**
   - Mocked `httpx.MockTransport` tests for Kalshi dual-host routing + fallback, RSA-PSS header signature format, and `orderbook_fp` parsing.
   - Mocked tests for Polymarket US `gateway.polymarket.us` `/v1/markets?categories=culture`, `/bbo`, `long`/`short` team complement mapping, and Ed25519 signature verification against public key.
   - Mocked tests for The Odds API credit-budget guard (blocks call when remaining credits hit cap, persists `x-requests-remaining`), SharpAPI 60s delay tagging, and Power vs. Multiplicative devigging accuracy.
3. **`test_matcher.py`**
   - Exhaustive league/team canonicalization tests (Kalshi `LA Rams`/`NOLA Saints`, PM US `saners`/`bufbil`/`chibea`, Sportsbook full names) + ±12h UTC rollover window.
   - Explicit side-inversion regression tests (verifying away/home never flip on PM US `long`/`short`).
   - Settlement safety matrix tests: blocks 3-way vs 2-way, flags/blocks NFL heavy-favorite tie (`p=0.80`), flags/blocks MLB PM-US↔Book rainout LFMP, flags Entertainment source/cutoff.
4. **`test_detector.py`**
   - `+EV` detection (maker ≥1.5%, taker ≥2.5%), `0.25×` Kelly sizing bounds, rejection of extreme tail prices.
   - Book-First ↔ Exchange-Second arb math: rounded stake sizing, ≥1.2% net ROI after post-Dec 31 fee + 0.5¢ slippage, rejection of `BLOCKED`/`NFL_TIE_HEAVY_FAV_ASYMMETRY` pairs.
   - Entertainment APR gate: verifies 77-day *The Odyssey* at +1.30% net (6.16% APR) is **rejected** for hold-to-expiry, while 14-day Oscars at +1.50% net (39.1% APR) **passes**, and ≥2.5¢ gross dislocation tags as `ENTERTAINMENT_CONVERGENCE`.
5. **`test_paper_trader.py`**
   - SQLite WAL + JSONL write/read round-trip, 5s & 20s quote-persistence recording, CLV delta sign correctness (YES & NO), one-sample t-test p-value calculation, and `Gate1Metrics` PASS / FAIL / INSUFFICIENT_DATA logic.
6. **`test_executor_and_cli.py`**
   - Verifies `--dry-run` default, live opt-in rejection without exact `I_UNDERSTAND_REAL_MONEY_AT_RISK` phrase, daily loss kill switch, Polymarket 5s stopgap circuit breaker, copy-pasteable manual book alert formatting, and CLI argument parsing.
7. **`test_live_smoke.py` (`@pytest.mark.live` — Stage 5 Verification)**
   - **Public Read Smoke (Zero Auth):** Live fetch from Kalshi (`KXNFLGAME` / `KXNBAGAME` / `KXOSCARPIC`) and Polymarket US (`gateway.polymarket.us/v1/markets?categories=sports` & `categories=culture` + `/bbo`), verifying real cross-venue matching produces ≥1 valid `MatchedMarketPair` with `side_orientation_verified == True`.
   - **Authenticated Dry-Run Verification (When Env Keys Present):**
     - Kalshi signed `GET /portfolio/balance` returns HTTP 200 and non-negative balance.
     - Polymarket US Ed25519 signed `GET /v1/account/balances` returns HTTP 200, and `POST /v1/orders/preview` returns HTTP 200 preview response without creating any live order.
   - **Regression Gate:** Existing `pytest tests/` for `src/` must continue to pass 100% untouched.
