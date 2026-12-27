# Stage 1: Cross-Platform Arbitrage & +EV Feasibility Investigation

**Date:** December 27, 2026  
**Scope:** Sports (NFL, NBA, MLB, NHL moneylines & futures) and Entertainment/Awards (Oscars, Grammys, box office)  
**Target Venues:** Kalshi (CFTC DCM), Polymarket US (`polymarket.us`, QCX LLC CFTC DCM), and Traditional US Sportsbooks (DraftKings, FanDuel, BetMGM; sharp references Pinnacle/Circa via third-party odds APIs)  
**User Profile:** US resident in a state where Kalshi, Polymarket US, and regulated US sportsbooks are all legally accessible; starting at hobbyist/experimental cost ($0–low/mo) with scanner + paper-trading P&L simulator first, scaling to API-native automated execution (Kalshi + Polymarket US) and alert/manual-bet workflow (sportsbooks).

---

## 1. Executive Summary & Live Market Availability Snapshot

### Bottom-Line Feasibility Verdict

| Dimension | Verdict | Key Finding |
| :--- | :--- | :--- |
| **Kalshi (API-Native)** | **Highly Feasible (Ready Now)** | Existing [`KalshiAdapter`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L362-L1012) already implements RSA-PSS auth, fixed-point orderbook parsing, and order placement. Needs host migration (`external-api-read.kalshi.com` / `external-api.kalshi.com`), WebSocket consumer wiring, and fee-rounding update (`$0.0001` for direct members). |
| **Polymarket US (API-Native)** | **Highly Feasible (New Adapter Needed)** | **Critical finding:** Existing [`PolymarketAdapter`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L1038-L1176) targets international `clob.polymarket.com` (`py-clob-client` / Polygon), which is **geo-blocked to US residents**. Polymarket US (`polymarket.us`) is a separate CFTC-regulated exchange with a clean public REST gateway (`gateway.polymarket.us`), Ed25519-signed trading API (`api.polymarket.us`), WebSockets, and an official `polymarket-us` Python SDK. |
| **US Sportsbooks (Odds APIs + Manual Bet)** | **Feasible for Scanning / +EV; Infeasible for Automated Execution** | No US sportsbook offers a public bet-placement API; GeoComply + ToS prohibit automation. Third-party odds APIs (The Odds API, SharpAPI, TheRundown, PropLine, OddsPapi, SportsGameOdds) provide DraftKings/FanDuel/BetMGM/Circa/Pinnacle odds, **but sportsbook odds APIs have near-zero Entertainment/Awards coverage** (focused almost exclusively on sports + occasional US politics). |
| **Pure Riskless Taker-Taker Arb (Kalshi ↔ Polymarket US)** | **Structurally Compressed on Major Sports** | Live Dec 27, 2026 probes show NFL Week 17 moneylines and Super Bowl futures priced within **0.1¢–1.0¢** across Kalshi and Polymarket US, whereas combined taker+taker fees at $p = 0.50$ are **3.49¢** (post-Dec 31, 2026) or **2.27¢** (during Polymarket US's expiring 70% API taker rebate promo). Pure taker-taker arb will be **rare and fleeting** on liquid sports; **maker-taker arb, +EV vs. sharp consensus (Pinnacle/Circa), and thinner Entertainment/Awards or futures markets** are far more promising. |

---

### Live Public API Availability Snapshot (Probed Dec 27, 2026 ~16:08 UTC)

Both Kalshi and Polymarket US public read endpoints were probed live from this environment with zero authentication (HTTP `200 OK`):

#### A. Market & Series Counts

| Venue | Category / Series | Live Count (Dec 27, 2026) | Notes |
| :--- | :--- | :--- | :--- |
| **Kalshi** | `category=Sports` (all series) | **4,494 series** (1,142 matching NFL/NBA/MLB/NHL/championships) | Massive breadth; unauthenticated IP rate limit hit `429` after ~8 rapid sequential GETs. |
| **Kalshi** | `KXNFLGAME` (NFL single-game ML) | **52 open markets** (26 games × 2 team contracts) | Week 17 & Week 18 games; 1¢ spreads, $1M–$2.6M volume per game. |
| **Kalshi** | `KXNBAGAME` (NBA single-game ML) | **66 open markets** | Active daily slate; 4¢ spreads on far-out games, tighter near tipoff. |
| **Kalshi** | `KXNHLGAME` (NHL single-game ML) | **114 open markets** | Active slate; wider spreads (5¢) on games several days out. |
| **Kalshi** | `KXMLBGAME` (MLB single-game ML) | **0 open markets** | Off-season (Dec); `KXMLB` 2027 World Series futures has **30 open markets** (sub-cent ticks!). |
| **Kalshi** | `KXSB` / `KXNBA` / `KXNHL` (Futures) | **18 / 30 / 32 open markets** | Super Bowl (`KXSB-27`) has $25M+ volume on top contenders (SF, CHI, BUF). |
| **Kalshi** | `category=Entertainment` (all series) | **2,701 series** (215 matching Oscars/Grammys/box office) | `KXOSCARPIC` has **44 open markets** (note: legacy `OSCARPIC` is 0; `KX`-prefixed tickers are active). |
| **Polymarket US** | `categories=sports` | **100+ active open markets** (paginated) | Covers NFL, NBA, NHL, MLB futures & single-game moneylines (`football_team_full_game_winner`, `basketball_team_full_game_winner`). |
| **Polymarket US** | `categories=culture` | **100+ active open markets** (~2,995 culture markets platform-wide) | **Gotcha:** Category name is `culture`, NOT `entertainment` (`categories=entertainment` returns 0). Lists Oscars 2027 Best Picture (45 markets), Grammys 2027 AOTY (12 markets) & BNA (9 markets), Golden Globes Box Office (15 markets). |

#### B. Live Cross-Venue Price & Spread Comparison (Exact Same Events, Dec 27, 2026)

| Event / Outcome | Kalshi Ticker & Bid / Ask (Vol / OI) | Polymarket US Slug & Bid / Ask (OI) | Best Cross-Venue Cost (Buy YES + Buy NO) | Gross Arb Spread | Net Taker-Taker Arb (Post-Dec 31 Fees) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NFL Wk 17: SF 49ers @ KC Chiefs (SF Win)** | `KXNFLGAME-26DEC27SFKC-SF`<br>`0.5800 / 0.5900` (Vol 1.58M, OI 1.44M) | `aec-nfl-sf-kc-2026-12-27-v2`<br>`0.5810 / 0.5820` (OI 172.6K) | Buy PM YES `$0.582` + Buy Kalshi NO `$0.420` = **`$1.002`** | **-0.2¢** (No arb) | **-3.6¢** |
| **NFL Wk 17: CAR Panthers @ PIT Steelers (CAR Win)** | `KXNFLGAME-26DEC27CARPIT-CAR`<br>`0.6100 / 0.6200` (Vol 2.07M, OI 1.96M) | `aec-nfl-car-pit-2026-12-27-v2`<br>`0.6140 / 0.6150` (OI 123.0K) | Buy PM YES `$0.615` + Buy Kalshi NO `$0.390` = **`$1.005`** | **-0.5¢** (No arb) | **-3.8¢** |
| **Super Bowl 2027: San Francisco 49ers** | `KXSB-27-SF`<br>`0.3000 / 0.3100` (Vol 25.3M, OI 15.9M) | `tec-nfl-champ-2027-02-14-w-saners`<br>`0.3000 / 0.3100` (OI 1.56M) | Buy either YES `$0.310` + other NO `$0.700` = **`$1.010`** | **-1.0¢** (No arb) | **-4.0¢** |
| **Super Bowl 2027: Buffalo Bills** | `KXSB-27-BUF`<br>`0.1900 / 0.2000` (Vol 19.1M, OI 10.9M) | `tec-nfl-champ-2027-02-14-w-bufbil`<br>`0.2000 / 0.2100` (OI 1.90M) | Buy Kalshi YES `$0.200` + Buy PM NO `$0.800` = **`$1.000`** | **0.0¢** (Parity) | **-2.2¢** |
| **Oscars 2027 Best Picture: *The Odyssey*** | `KXOSCARPIC-27-ODY`<br>`0.5200 / 0.5300` (Vol 3.88M, OI 1.79M) | `tac-oscars-03-14-2027-bestpic-odysse`<br>`0.5500 / 0.5600` (OI 89.5K) | Buy Kalshi YES `$0.530` + Buy PM NO `$0.450` = **`$0.980`** | **+2.0¢ (+2.04%)** | **-1.46¢** taker-taker<br>(**+0.26¢** maker-taker) |
| **Oscars 2027 Best Picture: *You Can See Everything*** | `KXOSCARPIC-27-YOU`<br>`0.3600 / 0.3700` (Vol 3.22M, OI 1.73M) | `tac-oscars-03-14-2027-bestpic-youcan`<br>`0.3400 / 0.3500` (OI 47.5K) | Buy PM YES `$0.350` + Buy Kalshi NO `$0.640` = **`$0.990`** | **+1.0¢ (+1.01%)** | **-2.18¢** taker-taker |

> **Key Takeaway from Live Data:** Entertainment/Awards markets (*The Odyssey* at 2.0¢ gross dislocation) already exhibit real cross-exchange dislocations even during a quiet holiday weekend, whereas NFL moneylines trade at razor-thin 0.1¢–1.0¢ spreads across Kalshi and Polymarket US.

---

## 2. Venue-by-Venue Technical & API Matrix

| Feature | Kalshi (CFTC DCM) | Polymarket US (`polymarket.us`, QCX LLC CFTC DCM) | US Sportsbooks (via Odds APIs: The Odds API / SharpAPI / TheRundown) |
| :--- | :--- | :--- | :--- |
| **Production REST Base URLs** | **Reads (`GET`):** `https://external-api-read.kalshi.com/trade-api/v2`<br>**Writes (`POST`/`PUT`/`DELETE`):** `https://external-api.kalshi.com/trade-api/v2`<br>*(Legacy `api.elections.kalshi.com` still works for compatibility)* | **Public Reads (no auth):** `https://gateway.polymarket.us`<br>**Authenticated Trading:** `https://api.polymarket.us` (`/v1/*`)<br>*(Institutional: `api.prod.polymarketexchange.com`)* | **The Odds API:** `https://api.the-odds-api.com/v4`<br>**SharpAPI:** `https://api.sharpapi.io/v1`<br>**TheRundown:** `https://therundown.io` v2 REST |
| **Demo / Sandbox** | `external-api-read.demo.kalshi.co` / `external-api.demo.kalshi.co` (separate keys) | Pre-prod institutional (`api.preprod.polymarketexchange.com`); retail uses live prod + `POST /v1/orders/preview` | Free API keys return live/delayed real odds (no bet placement) |
| **WebSockets / Streaming** | **Market Data:** `wss://external-api-ws.kalshi.com/trade-api/ws/v2` (auth required)<br>**Fills/Orders:** `wss://user-ws.kalshi.com/trade-api/ws/v2` | **Market Data:** `wss://api.polymarket.us/v1/ws/markets` (`SUBSCRIPTION_TYPE_MARKET_DATA` / `_LITE`)<br>**Private:** `wss://api.polymarket.us/v1/ws/private` (auth required) | **The Odds API:** REST only (no WS)<br>**SharpAPI:** SSE/WS add-on ($99–$149/mo)<br>**TheRundown:** WS on Ultra ($599/mo)+<br>**PropLine:** WS on $39/mo+ |
| **Authentication Scheme** | **RSA-PSS** (SHA-256, MGF1) or Ed25519.<br>Headers: `KALSHI-ACCESS-KEY`, `KALSHI-ACCESS-TIMESTAMP` (ms), `KALSHI-ACCESS-SIGNATURE` over `{ts}{METHOD}{path_no_query}`. | **Ed25519** (Retail API) via `polymarket.us/developer`.<br>Headers: `X-PM-Access-Key`, `X-PM-Timestamp` (ms, ±30s skew), `X-PM-Signature` over `{ts}{METHOD}{path}`. *(Institutional uses RSA Private Key JWT).* | Simple API Key in query param (`apiKey=...`) or header (`X-API-Key`). |
| **Public Read Access (No Auth)** | Yes: `/markets`, `/events`, `/series`, `/markets/{ticker}/orderbook` (strict IP rate limits; 429 after ~8 rapid bursts). | Yes: `/v1/markets`, `/v1/events`, `/v1/sports`, `/v1/search`, `/v1/markets/{slug}/book`, `/v1/markets/{slug}/bbo`. *(Note: `/v1/markets` list omits live BBO; fetch `/bbo`, `/book`, or WS).* | Requires free API key registration (email, no credit card). |
| **Rate Limits** | **Token bucket** (default 10 tokens/req):<br>• Basic: 200 read / 100 write tok/s (~20R / 10W req/s), 200 WS conns<br>• Advanced (1 API trade): 300R / 300W (~30/30 req/s)<br>• Expert–Prestige: up to 12,000R / 9,600W | **Retail API:** 25 req/s general (shared per source IP + Cloudflare POP).<br>Exceptions: `/v1/combos` & `/v1/rfqs` = 1 req/s; RFQ quotes = 400 req/s.<br>**5-second latency stopgap** rejects delayed inbound orders (`Order Processing Max Delay Exceeded`). | **The Odds API:** 500 credits/mo free (1 credit = 1 region × 1 market).<br>**SharpAPI:** 12 req/min free (17,280/day, 60s delay).<br>**TheRundown:** 3 books free (DK, BetMGM, FD), 60s delay on Starter. |
| **Order Placement Support** | Full REST (`POST /portfolio/events/orders`, IOC/FOK/GTC, batch create/cancel) + FIX (Premier+). | Full REST (`POST /v1/orders`, v2, batch create/cancel/modify, `preview`, `close-position`). Official `polymarket-us` Python SDK. | **NONE.** Read-only odds feeds. Manual execution in mobile/web app required. |
| **Price Tick & Contract Structure** | `$0.01` standard (`$0.001` sub-cent on select series like MLB futures). Single-game sports list **2 separate binary markets** (1 per team). | Dynamic `orderPriceMinTickSize` (live NFL/NBA moneylines use **`$0.001` sub-cent ticks!**) & `minimumTradeQty` (down to `0.01` partial contracts). Single-game sports list **1 binary market** with `marketSides` (long = away team). | American (`-110`, `+145`) or Decimal (`1.91`, `2.45`) odds. |
| **Existing Repo Reuse** | **High Reuse:** [`KalshiAdapter`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L362-L1012), [`KalshiCredentials`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L295-L343), [`KalshiFeeModel`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/edge.py#L46-L76), [`OrderbookWebSocketClient`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/ws_client.py), [`PaperExchangeAdapter`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L101-L293). Needs dual read/write host support & `$0.0001` fee rounding mode. | **Zero Direct Reuse from [`PolymarketAdapter`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L1038-L1176):** Existing stub is for international Polygon CLOB (`py-clob-client`). Build new `PolymarketUSAdapter` implementing [`ExchangeAdapter`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/adapter.py#L40-L99) using `httpx` + `cryptography.hazmat.primitives.asymmetric.ed25519` (already in `pyproject.toml`!). | **New Adapter Needed:** Build `SportsbookOddsAdapter` (read-only) with pluggable providers (`TheOddsAPIProvider`, `SharpAPIProvider`, etc.) feeding normalized implied probabilities + devigged sharp fair values. |

### Contrast: Polymarket US (`polymarket.us`) vs. Global Polymarket (`polymarket.com`)
- **Legal/Geo:** `polymarket.com` (offshore, Polygon USDC CLOB, UMA Optimistic Oracle) is **prohibited for US residents** under CFTC settlement terms. `polymarket.us` (QCX, LLC d/b/a Polymarket US) is a **CFTC-regulated Designated Contract Market (DCM)** operating with USD fiat collateral, KYC identity verification, and centralized exchange clearing.
- **Technical:** `polymarket.com` uses `clob.polymarket.com` + `gamma-api.polymarket.com` + Ethereum/Polygon EIP-712 wallet signing (`py-clob-client`). `polymarket.us` uses `gateway.polymarket.us` + `api.polymarket.us` + Ed25519 API key signing (no crypto wallet or gas needed).
- **Liquidity:** Polymarket US sports futures & NFL moneylines have meaningful liquidity ($120K–$1.9M OI per market), while Polymarket US culture/entertainment currently trails Kalshi in daily volume (~$8K/day vs. Kalshi's ~$859K/day, $1.8M vs. $44M OI per DeFi Rate Dec 22, 2026) — which cuts both ways: **more mispricings, smaller executable clip sizes**.

---

## 3. Fee Schedules, Vig & Minimum Spread Floor

### Exact Fee Formulas

#### 1. Kalshi (Effective July 7, 2026; verified Dec 2026)
- **Taker Fee:**
  $$\text{Fee}_{\text{taker}} = M \times 0.07 \times C \times p \times (1 - p)$$
  where $C$ = contract count, $p \in (0, 1)$ = contract price in USD, and $M$ = series multiplier (standard $M = 1$; inspect `fee_multiplier` via `GET /series`). Peaks at **$1.75 per 100 contracts (1.75¢/contract)** at $p = 0.50$.
- **Maker Fee:**
  - Most series: **$0.00** (0%).
  - Designated maker-fee series (notably **NFL single-game markets** and select high-volume sports series):
    $$\text{Fee}_{\text{maker}} = M \times 0.0175 \times C \times p \times (1 - p)$$
    (25% of taker rate; peaks at **$0.44 per 100 contracts** at $p = 0.50$).
- **Rounding Rule (Important Codebase Update):** Per Kalshi's current Fee Rounding spec, **direct members** (individual accounts opened on kalshi.com) have balances aligned to **`$0.0001` (0.01¢)** with a per-order fee accumulator — *not* `$0.01` per fill! Only non-direct/FCM-cleared members round to `$0.01`. Our existing [`KalshiFeeModel`](file:///home/antigravity/lmurray0591/pred_market_analyzer/src/execution/edge.py#L46-L76) defaults to `round_up_to_cent=True`, which overstates fees on small direct-member orders.
- **Settlement / ACH Funding:** $0 settlement fee; $0 ACH deposit/withdrawal fee.

#### 2. Polymarket US (Effective Nov 25, 2026; verified Dec 2026)
- **Taker Fee Formula:**
  $$\text{Fee}_{\text{taker}} = \Theta \times C \times p \times (1 - p)$$
  - **API Takers (all volumes):** Flat **$\Theta = 0.0695$** (peaks at **$1.7375 per 100 contracts** at $p = 0.50$).
  - **Promotional 70% API Taker Rebate:** Active Nov 21 – **Dec 31, 2026** (expiring in 4 days!). Effective $\Theta_{\text{promo}} = 0.02085$ (0.52¢ at $p = 0.50$). **Do NOT build long-term ROI models assuming the 70% promo continues into 2027** — model baseline $\Theta = 0.0695$.
  - *(App/Web Retail Takers pay higher tiered rates: $\Theta = 0.11$ below $10K/30d, $0.10$ to $50K, $0.09$ to $250K, $0.0695$ at $250K+ — another strong reason to execute via API!)*
  - **Volume Taker Rebates:** 0% below $250K/mo; 3% at $250K–$1M; 5% at $1M–$10M; up to 30% at $50M+.
- **Maker Fee / Rebates:**
  - Straight markets: **$0.00** maker fee for Tier 1 (<$10M/mo maker volume); maker rebates of 5%–15% of standard fee only above $10M–$200M/mo.
  - Combo markets: Maker fee coefficient $0.03$; no maker rebates.
- **Funding Friction (Hidden Cost!):** As of Dec 1, 2026, Polymarket US charges **2% on card/Apple Pay/PayPal deposits** after the first deposit (0.05% stablecoin; bank/ACH avoids card fees).

#### 3. Traditional US Sportsbooks (DraftKings, FanDuel, BetMGM, Pinnacle/Circa)
- **No explicit commission**, but **embedded vig/overround**:
  - **Mainline 2-way moneylines (NFL/NBA/MLB/NHL):** Typically **4.0%–4.8% total overround** (`-110 / -110` = 4.55% hold; ~2.27% half-vig per side).
  - **Sharp books (Pinnacle / Circa):** Typically **1.8%–2.5% total overround** (`-104 / -104` to `-105 / -105` on NFL/NBA moneylines) — ideal for computing **no-vig fair probability** via Shin or power/multiplicative devigging.
  - **Futures & Awards (Super Bowl, Oscars, Grammys):** Typically **12%–25%+ total overround** across multi-way fields, though individual longshots or mispriced favorites can still offer positive cross-venue arbitrage against exchanges.

---

### Minimum Gross Spread Floor (Breakeven Table for Two-Sided Arbitrage)

For a two-sided binary arb buying YES at $p_A$ on Venue A and NO at $1 - p_B$ on Venue B (total payout = `$1.00`), the gross spread is $S = p_B - p_A$ (equivalently $1 - (p_A + (1 - p_B))$). Net profit requires $S > \text{Fee}_A(p_A) + \text{Fee}_B(p_B)$.

| Market Midpoint $p$ | Kalshi Taker Fee | Polymarket US API Taker Fee ($\Theta=0.0695$) | **Min Spread: Kalshi Taker + PM US Taker** (Post-Dec 31) | **Min Spread: Kalshi Maker ($0) + PM US Taker** | **Min Spread: Kalshi NFL Maker ($0.0175) + PM US Taker** | **Min Spread: Exchange Taker + Sportsbook** (zero explicit book fee) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.50** | `1.75¢` | `1.74¢` | **3.49¢ (3.5%)** | **1.74¢ (1.7%)** | **2.18¢ (2.2%)** | **1.75¢ (1.8%)** |
| **$0.35 / $0.65** | `1.59¢` | `1.58¢` | **3.17¢ (3.2%)** | **1.58¢ (1.6%)** | **1.98¢ (2.0%)** | **1.59¢ (1.6%)** |
| **$0.25 / $0.75** | `1.31¢` | `1.30¢` | **2.62¢ (2.6%)** | **1.30¢ (1.3%)** | **1.63¢ (1.6%)** | **1.31¢ (1.3%)** |
| **$0.15 / $0.85** | `0.89¢` | `0.89¢` | **1.78¢ (1.8%)** | **0.89¢ (0.9%)** | **1.11¢ (1.1%)** | **0.89¢ (0.9%)** |
| **$0.10 / $0.90** | `0.63¢` | `0.63¢` | **1.26¢ (1.3%)** | **0.63¢ (0.6%)** | **0.78¢ (0.8%)** | **0.63¢ (0.6%)** |

> **Strategic Implication:**
> 1. **Taker-taker arb between Kalshi and Polymarket US requires a ≥3.5¢ spread near 50/50** — almost non-existent on liquid NFL/NBA moneylines, and rare even on Oscars (today's *The Odyssey* 2.0¢ spread fails taker-taker!).
> 2. **Exchange-vs-Sportsbook arb** has **half the explicit fee floor (1.75¢ at 50¢)** because the sportsbook's vig is already baked into the quoted American odds! If DraftKings hangs `+115` (`46.51%` implied) while Kalshi offers NO at `50¢` (total outlay `96.51¢` + `1.75¢` Kalshi fee = `98.26¢`), that's a **+1.74% guaranteed return**!
> 3. **+EV / Line-Discrepancy trading** (using devigged Pinnacle/Circa sharp consensus to trade single-leg on Kalshi or Polymarket US, ideally as maker on 0%-maker-fee series) only needs to beat **0.00¢–1.75¢** one-way fee, making it dramatically more scalable than pure two-sided taker arb.

---

## 4. Critical Hidden Risks

### A. Settlement-Rule Divergence (The #1 "Fake Arb" Trap)
Two contracts that appear identical on screen can settle differently in edge cases, turning a "riskless arb" into a **double loss** or **stranded exposure**:

| Edge Case | Kalshi | Polymarket US | DraftKings / FanDuel (US Sportsbooks) | Arb Risk Level |
| :--- | :--- | :--- | :--- | :--- |
| **Overtime / Extra Innings / NHL Shootouts** | Game-winner contracts generally include OT/extra innings/shootouts; **however**, Kalshi has had historical controversies on specific soccer/hockey markets where shootout rules differed from regulation+OT. Always verify per-series contract rules! | Explicitly includes overtime, extra innings, and shootouts on US game-winner contracts (except soccer 90m+stoppage). | 2-way ML includes OT, extra innings, and NHL shootouts. (3-way regulation lines exclude OT — never match 3-way book lines to 2-way exchange markets!). | **High if matching 3-way or totals/props**; Low on verified 2-way NFL/NBA/MLB/NHL ML. |
| **NFL Ties (Regular Season)** | **Pays $0.50 to both YES and NO** (does NOT void!). | Check per-market rulebook (2-way tie typically settles 50/50 or LFMP depending on contract). | **Push / Void** (stake refunded 100%). | **Medium** (~0.3% of NFL games, but breaks hedge math: book refunds stake while Kalshi settles at $0.50!). |
| **Postponed / Cancelled Games & Pre-Event Withdrawals** | Often stays open until rescheduled date (or settles at last fair price / specific deadline in rules). | Settles cancellations/withdrawals at **Last Fair Market Price (LFMP)** at the time of announcement — *not* voided at entry cost! | Typically **voided / refunded** if not played within 24–48 hours (league-dependent, e.g., MLB doubleheaders/rainouts). | **High** (especially MLB rainouts & futures). If a game is cancelled, Book voids your bet while Polymarket US settles at LFMP! |
| **Dead Heats / Co-Winners (Awards, Golf, Futures)** | Specific tie-breaker / split payout rules per contract; some resolve YES for all co-winners or split $1/N. | 3-tier source hierarchy (governing body → official scorecard → AP/Reuters/ESPN); dead-heat / co-winner rules vary by market. | Standard **Dead Heat Reduction** (stake divided by number of tied winners). | **High** on Entertainment/Awards & player futures. |
| **Expiration Deadlines & Source Agencies (Entertainment/Box Office)** | Binds to a single named Source Agency (e.g., Box Office Mojo *actuals* vs *estimates*) and specific ET morning cutoff. | May use different cutoff time (e.g., 11:59 PM ET) or different reporting source. | Sportsbooks rarely list box office; Oscars settle on official Academy announcement. | **Critical** for box office & Rotten Tomatoes; Low for Oscars/Grammys winner. |

**Mandatory Engineering Mitigation:** Every cross-venue match in `arbitrage/` must carry a **settlement-compatibility flag** (`VERIFIED_COMPATIBLE`, `TIE_DIVERGENCE_WARNING`, `BLOCKED`) and explicitly reject 3-way lines or mismatched resolution deadlines.

---

### B. Market Matching Complexity
1. **Asymmetric Contract Representation:** Kalshi creates **two binary markets per game** (`KXNFLGAME-26DEC27SFKC-SF` and `...-KC`), whereas Polymarket US creates **one binary market per game** (`aec-nfl-sf-kc-2026-12-27-v2`) with `long` = away team and `short` = home team, and sportsbooks quote a single 2-way event with `home_team` / `away_team`. A bug flipping home/away inverts the entire hedge!
2. **Team Name & Abbreviation Normalization:** Kalshi uses `LA Rams` / `Los Angeles R` / `NOLA Saints`, Polymarket US uses slugs like `saners` / `bufbil` / `chibea` + `question` strings, and sportsbooks use full names (`San Francisco 49ers`). Deterministic canonical team-ID mapping tables (NFL 32, NBA 30, MLB 30, NHL 32) + game-date UTC window (±12h) are mandatory — never rely solely on fuzzy string matching for automated execution.
3. **Entertainment Nominee Wording:** Film/album titles vary slightly (`Dune: Part Three` vs `Dune 3`; artist vs album name on Grammys; `Oscars 2027` vs `99th Academy Awards`). Requires canonical entity resolution + human-in-the-loop approval before any live execution on Entertainment markets.

---

### C. Leg Risk & Partial Fills on Two-Sided Arbitrage
- Executing Leg 1 (e.g., Kalshi IOC) and Leg 2 (Polymarket US IOC) sequentially or concurrently can result in **one leg filling while the other misses or partially fills**, leaving an unhedged directional position.
- **Polymarket US 5-Second Latency Stopgap:** Under elevated exchange load, Polymarket US rejects inbound orders not processed within 5 seconds (`Order Processing Max Delay Exceeded`). If Kalshi fills instantly and Polymarket US rejects due to stopgap, you are naked on Kalshi.
- **Mitigations:**
  1. Always check L2 orderbook depth on *both* venues and size to `min(depth_A, depth_B, max_clip)`.
  2. Leg into the **thinner / slower venue first** (typically Polymarket US on Entertainment/futures, or whichever leg has lower depth), and only fire the liquid leg upon confirmed fill (or use `FOK` on the thinner leg).
  3. Maintain an automated **unwind/hedge circuit breaker** if Leg 2 fails after Leg 1 fills.

---

### D. Sportsbook Account Limiting, GeoComply & Regulatory Landscape
1. **Why Automated Sportsbook Execution Is Infeasible:**
   - DraftKings, FanDuel, BetMGM, and Caesars provide **zero public bet-placement APIs**.
   - All legal US sportsbooks enforce **GeoComply** (hardware/OS-level geolocation + anti-VM/anti-VPN/anti-remote-desktop/anti-bot integrity checks). Running automated browser/script clicks from a cloud VM or headless browser triggers instant GeoComply blocks and account suspension/fund freezes under ToS.
   - **Architecture implication:** Sportsbooks MUST remain **alert + manual mobile/web bet placement** (human clicks bet in DraftKings/FanDuel app, then optionally triggers or confirms the exchange hedge).
2. **Account Limiting Reality (Empirical 2026 Data):**
   - US soft books aggressively limit bettors who consistently beat the Closing Line Value (CLV), hit stale/off-market lines, or bet niche props/futures.
   - DraftKings' own Oct 2026 statement to CBS News confirmed limiting accounts for "activity that appears designed to exploit errors or target discrepancies in odds" — capping sharp accounts to **$0.49–$20 max stakes** (even if the account is net losing!).
   - **Shelf-life planning:** Expect a soft-book account hammering pure arbs to last **weeks to a few months** before limits tighten. Longevity tactics: round stakes to natural dollar amounts (`$50`, `$100` — never `$73.42`), stick to high-limit mainlines (NFL/NBA ML), avoid obvious bad-line errors, and **treat soft sportsbooks as a bonus alpha source while building primary long-term automation on Kalshi + Polymarket US** (exchanges welcome winners and do not limit sharp traders!).
3. **Regulatory Watch Item (Dec 2026):**
   - Both Kalshi and Polymarket US are CFTC-regulated DCMs, but state-level litigation over sports event contracts is active (e.g., Massachusetts preliminary injunction against Kalshi sports contracts upheld in 2026; 24 states challenging the CFTC's event-contract rule effective Feb 8, 2027). The user confirmed their state currently allows all three venues, so this is a **monitor-only** risk for now.

---

## 5. Monthly Cost & Infrastructure Breakdown

### Third-Party Sportsbook Odds API Comparison (Verified Dec 2026)

| Provider | Free Tier ($0/mo) | Paid Entry / Mid Tiers | Books Included (Free → Paid) | Latency & Delivery | Entertainment / Awards Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **The Odds API** | **500 credits/mo**<br>(1 credit = 1 sport × 1 market × 1 region; `/sports` & `/events` free) | **$30/mo** (20K credits)<br>**$59/mo** (100K credits)<br>**$119/mo** (5M credits)<br>**$249/mo** (15M credits) | Free: Most books (DK, FD, BetMGM, Pinnacle, **Circa added Nov 30, 2026!**).<br>Paid: All 100+ books + historical snapshots (10 credits/call). | REST only; ~15–60s cache refresh depending on sport/live state. | **Minimal / None** (Sports + US Politics; no Oscars/Grammys/box office). |
| **SharpAPI** | **12 req/min** (17,280/day!), **60s delay**, no card | **Hobby $79/mo** (real-time, 5 US books, arb)<br>**Pro $229/mo** (+EV, middles)<br>**Sharp $399/mo** (adds Pinnacle)<br>*SSE/WS add-on: +$99–$149/mo* | Free: DraftKings + FanDuel.<br>Hobby: +BetMGM, Caesars, etc.<br>Sharp: +Pinnacle. | Free: 60s delay REST.<br>Paid: real-time REST; SSE/WS is a paid add-on. | **None** (Sports only). |
| **TheRundown** | **$0/mo** (no card), 3 books | **Starter $69/mo** (60s delay)<br>**Pro $249/mo** (30s delay)<br>**Ultra $599/mo** (real-time + WS) | Free: DraftKings, BetMGM, FanDuel.<br>Paid: 30+ books incl. Pinnacle, Kalshi, Polymarket. | Starter 60s delay; Pro 30s delay; Ultra sub-second WS. | **None** (Sports only). |
| **PropLine** | **1,000 req/day** (30K/mo!), no card | **Hobby $9/mo** (5K/day)<br>**Pro $19/mo** (25K/day)<br>**Streaming Lite $39/mo** (250K/day + WS) | 110+ books (DK, FD, BetMGM, Pinnacle, Kalshi, Polymarket). Odds-API-compatible schema. | REST on Free/Hobby/Pro; WS on $39/mo+. *(Newer vendor — verify reliability in paper phase).* | **None** (Sports only). |
| **OddsPapi** | **250 req/mo** (all 300+ books + historical) | Starts **~$49/mo** | 300+ books including DK, FD, Pinnacle. | REST; higher tiers for streaming. | **None** (Sports only). |
| **SportsGameOdds** | Limited free tier (object-billed) | **$99–$499/mo** (pay per event object) | 85+ books. | REST; WS is enterprise-only. | **None** (Sports only). |

> **Critical Entertainment Coverage Gap:** None of the mainstream sportsbook odds APIs reliably cover Oscars, Grammys, or box office. For Entertainment/Awards, the arbitrage & +EV universe is **Kalshi ↔ Polymarket US** (both **100% free** to stream via their native APIs!), plus optional manual checks of DraftKings/FanDuel Oscars lines during Jan–Mar awards season.

---

### Polling Credit Burn Math (4 Sports: NFL, NBA, MLB, NHL)

Assume polling **pre-game + live moneylines (`h2h`)** for the **3 active sports at any given time of year** (e.g., Dec: NFL + NBA + NHL; Jun: MLB + NBA/NHL playoffs) plus **futures (`outrights`)** once per hour, querying **2 regions (`us` for DK/FD/BetMGM/Circa + `eu` for Pinnacle)** = **2 credits per sport-market call** on The Odds API:

| Polling Cadence (3 Active Sports × 2 Regions = 6 credits/cycle) | Credits / Day (12 active hrs/day) | Credits / Month (30 days) | Fits Which Tier? |
| :--- | :---: | :---: | :--- |
| **Every 60 minutes** (pre-game slow scan) | 72 (+ futures ~24) = **~96/day** | **~2,880/mo** | **Exceeds** The Odds API Free (500/mo); fits **$30/mo (20K)** or **SharpAPI Free (60s delay, DK+FD)** / **PropLine Free (1K/day)** |
| **Every 15 minutes** (active game days) | 288 + 24 = **~312/day** | **~9,360/mo** | Fits **The Odds API $30/mo (20K)** with 50% headroom |
| **Every 2 minutes** (pre-game & live arb) | 2,160 + 24 = **~2,184/day** | **~65,520/mo** | Fits **The Odds API $59/mo (100K)** |
| **Every 15 seconds** (aggressive arb) | 17,280 + 24 = **~17,304/day** | **~519,120/mo** | Fits **The Odds API $119/mo (5M)** |

*(Note: Using **SharpAPI Free** for 60s-delayed DK+FD scanning costs **$0/mo** for up to 17,280 req/day, while reserving **The Odds API Free 500 credits/mo** purely for targeted Pinnacle/Circa sharp-line spot checks on high-volume game days!)*

---

### Recommended 3-Tier Infrastructure & Cost Roadmap

| Tier | Monthly Cost | Data Feeds | Compute / Hosting | Best Use Case |
| :--- | :---: | :--- | :--- | :--- |
| **Tier 1: Hobbyist / Paper-Trading** | **$0/mo** | • Kalshi WS/REST ($0)<br>• Polymarket US WS/REST ($0)<br>• SharpAPI Free (DK+FD, 60s delay, $0) + The Odds API Free (500 cr/mo for Pinnacle/Circa spot checks, $0) + optional PropLine Free ($0) | Local machine / existing dev box + SQLite/Parquet logs + Discord/Telegram webhook alerts ($0) | **Phase 1 (Weeks 1–4):** Scanner + paper-trading P&L simulator across all 3 venue types; validate real arb frequency & CLV before spending $1. |
| **Tier 2: Mid / Active Hobbyist** | **$30–$45/mo** | • Kalshi WS/REST ($0)<br>• Polymarket US WS/REST ($0)<br>• **The Odds API 20K ($30/mo)** (includes DK, FD, BetMGM, Circa, Pinnacle; 15-min polling across all 4 sports + futures) | Small US East/Chicago VPS ($5–$12/mo, e.g. Hetzner/DigitalOcean/Vultr) for 24/7 scanner + automated Kalshi/PM US execution | **Phase 2:** Live automated Kalshi ↔ Polymarket US execution (maker-taker / +EV) + real-time sportsbook manual-bet alerts. |
| **Tier 3: Scaled / High-Frequency** | **$130–$260/mo** | • Kalshi Advanced/Expert WS ($0)<br>• Polymarket US WS ($0)<br>• **The Odds API 5M ($119/mo)** (15-sec polling + historical backtest snapshots) OR **SharpAPI Hobby + WS ($178/mo)** / **The Odds API 15M ($249/mo)** | Low-latency Chicago/NY VPS ($15–$40/mo) + Postgres/TimescaleDB | **Phase 3 (if bankroll ≥ $10K–$25K+):** Sub-minute cross-venue scanning, multi-sport live +EV, and full historical backtesting. |

---

## 6. Concrete Inputs & Open Questions for Stage 2 (Individual ROI Evaluator)

### Concrete Quantitative Inputs for Stage 2 Modeling
1. **Exchange Fee Parameters (Post-Dec 31, 2026 Steady State):**
   - Kalshi taker: `0.07 * p * (1 - p)` (rounded to `$0.0001` for direct members); Kalshi maker: `0.00` on most series, `0.0175 * p * (1 - p)` on NFL game series.
   - Polymarket US API taker: `0.0695 * p * (1 - p)` (assume 70% promo expires Dec 31, 2026); Polymarket US maker: `0.00` (<$10M/mo volume).
   - Two-sided taker-taker arb floor: **3.49¢ at $p=0.50$**, **2.62¢ at $p=0.25/0.75$**, **1.26¢ at $p=0.10/0.90$**.
   - Exchange-vs-Sportsbook arb floor: **1.75¢ at $p=0.50$**, **1.31¢ at $p=0.25/0.75$**.
2. **Observed Live Market Efficiency (Dec 27, 2026 Baseline):**
   - NFL single-game moneylines: Kalshi `1.0¢` spread vs. Polymarket US `0.1¢` spread; cross-venue gap `0.1¢–0.8¢` (0% taker-taker arb right now).
   - Super Bowl futures: `0.0¢–1.0¢` cross-venue gap; $1.5M–$15.9M OI.
   - Oscars 2027 Best Picture: **2.0¢ gross dislocation** observed live (*The Odyssey*: Kalshi `0.52/0.53` vs. Polymarket US `0.55/0.56`), with ~2.5-month capital lockup (resolves Mar 14, 2027) and smaller OI on Polymarket US ($89.5K).
3. **Bankroll & Capital Velocity Constraints:**
   - Single-game sports (NFL/NBA/MLB/NHL) settle in **<24 hours** (high capital turnover; 300+ turns/year possible).
   - Futures & Awards (Super Bowl, Oscars, Grammys) lock capital for **30–180 days** — annualized ROI (IRR) must beat risk-free cash (~4–5% APY) *plus* leg/settlement risk! (E.g., a 1.0% net arb locked for 77 days on Oscars = only ~4.7% annualized — barely beating T-bills!).
4. **Sportsbook Account Lifespan Constraint:**
   - Model realistic soft-book limiting: cap expected total lifetime EV extracted from DraftKings/FanDuel/BetMGM manual arbs rather than extrapolating infinite compounding.

### Key Open Questions for Stage 2 to Evaluate
1. **Pure Two-Sided Arb vs. Single-Leg +EV (Sharp-Book Consensus):** Given the 3.49¢ taker-taker fee wall between Kalshi and Polymarket US, does **devigged Pinnacle/Circa → Kalshi/Polymarket US +EV** (especially using maker limit orders at 0%–0.44% fee) generate 5×–10× higher expected monthly profit than pure two-sided arb?
2. **Maker-Taker Execution Viability:** On markets like Oscars (*The Odyssey*, 2.0¢ gross gap) or NBA/NHL games with 3¢–5¢ spreads, can resting a maker order on the wider/0%-maker-fee venue and immediately hedging on the tighter venue upon fill unlock positive net ROI without unacceptable adverse selection?
3. **Capital Lockup Threshold for Futures & Entertainment:** What minimum net spread % (or annualized IRR threshold, e.g., ≥25%–40% APR) should gate futures/awards trades so hobbyist bankroll isn't trapped for 3 months earning 4% APR?
4. **Sportsbook Data ROI:** At a starting hobbyist bankroll (e.g., $1K–$5K), does paying $30/mo for The Odds API 20K pay for itself in additional sportsbook arb/+EV profit, or should Phase 1 stay strictly at $0/mo (Kalshi + Polymarket US + SharpAPI Free / Odds API Free)?
5. **Minimum Viable Bankroll Split:** Since Kalshi, Polymarket US, and DraftKings/FanDuel require separate prefunded balances (no cross-margining), what is the minimum bankroll split (e.g., 35% Kalshi / 35% Polymarket US / 30% Sportsbooks) needed to avoid constant rebalancing drag and 2% card deposit fees?
