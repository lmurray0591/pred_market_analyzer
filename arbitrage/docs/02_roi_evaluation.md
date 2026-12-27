# Stage 2: Individual ROI & Worth-It Evaluation

**Date:** December 27, 2026  
**Role:** Independent Quantitative Evaluator (Skeptical Review of Stage 1)  
**Input:** [01_feasibility_investigation.md](file:///home/antigravity/lmurray0591/pred_market_analyzer/arbitrage/docs/01_feasibility_investigation.md)  
**Scope:** Sports (NFL, NBA, MLB, NHL moneylines & futures) and Entertainment/Awards (Oscars, Grammys, box office) across Kalshi, Polymarket US, and US Sportsbooks (DraftKings, FanDuel, BetMGM; Pinnacle/Circa sharp oracle)

---

## 1. Verdict Up Front: **CONDITIONAL GO** (Narrow Scope Only)

Building a generic "cross-platform prediction market arbitrage bot" on an individual machine in late 2026 is **not** worth it — the headline taker-taker arb between Kalshi and Polymarket US is structurally dead after December 31, 2026. However, a **narrowly scoped, $0/mo Phase 1 scanner + paper trader** focused on **sharp-consensus `+EV` trading (maker-preferred)** and **opportunistic manual sportsbook-vs-exchange arbitrage** *is* worth building as a gated R&D experiment, provided it clears strict quantitative validation thresholds before committing paid API tiers or scaled capital ($5K–$25K+).

### Verdict Breakdown by Sub-Strategy

| Sub-Strategy | Verdict | Brutal Summary | Primary Role in System |
| :--- | :---: | :--- | :--- |
| **(a) Pure Kalshi ↔ Polymarket US Taker-Taker Arb** | **NO-GO** | Post-Dec 31, 2026 combined taker fee floor is **3.49¢ at $p=0.50$** (2.62¢ at $0.25/0.75$). Live NFL/Super Bowl spreads are **0.0¢–1.0¢**; even the headline Oscars dislocation (*The Odyssey*, 2.0¢ gross) is **−1.46¢ net**. Institutional market makers (SIG, Jump, Kemet) sweep any rare >3.5¢ shock in <50ms. | **Do NOT build.** Keep only as a zero-cost passive alert if a thin market blows out >5¢. |
| **(b) Kalshi ↔ Polymarket US Maker-Taker / Resting-Order Arb** | **CONDITIONAL GO** *(Niche / Strictly Filtered)* | Halves explicit fees (1.74¢ at $p=0.50$ on 0%-maker series), **but** introduces toxic adverse selection and leg risk under Polymarket US's **5-second latency stopgap**. On 77-day Oscars lockups (*The Odyssey* at +1.28¢ net), annualized ROC is only **6.2%–6.3% APR** vs. **4.5% risk-free T-bills** — terrible risk-adjusted return unless exited early or traded near expiry. | **Secondary module only.** Restrict to fast-turnover markets (≤7–14 days) or ≥30% annualized ROC with ≥1.5¢–2.0¢ net spread after adverse-selection buffer. |
| **(c) Exchange ↔ Soft Sportsbook Arb (DK/FD/BetMGM)** | **CONDITIONAL GO** *(Finite-LTV Harvest)* | **Real structural retail moat:** GeoComply + manual app requirement keeps HFTs out, and explicit fee floor is half of exchange-exchange (**1.75¢ taker / 0.00¢ maker** on exchange). **Fatal limitation:** Soft books limit winning/CLV-positive accounts to $0.49–$20 max bets within **4–16 weeks** (~$2K–$10K realistic lifetime profit across 2–3 books). | **Short-term bankroll builder.** Manual book bet FIRST, then exchange hedge. Never rely on this to scale indefinitely to $25K+. |
| **(d) Sharp-Consensus `+EV` / Line-Discrepancy Trading** | **CONDITIONAL GO** *(Primary Engine)* | **Only truly scalable strategy** on Kalshi + Polymarket US (CFTC exchanges do not limit winners). Uses devigged Pinnacle/Circa fair odds to place single-leg maker orders (**0.00¢–0.44¢ fee**) or selective taker orders (**≤1.75¢ fee**) against slow retail exchange flow, plus Kalshi-as-oracle → Polymarket US in Entertainment. Zero leg risk; variance managed via 0.25× Kelly. | **Primary Phase 1 & long-term core.** Validate via Closing Line Value (CLV) over ≥100 paper signals before scaling capital. |

---

## 2. Quantitative P&L & Break-Even Model

### A. Capital Lockup & Annualized ROC vs. Risk-Free Yield (4.5% T-Bill Hurdle)

A fatal mistake retail arb traders make is celebrating a "+1.3% guaranteed return" without dividing by lockup duration. Cash in 3-month US Treasury bills / high-yield money market funds earns **~4.5% APY** with zero variance, zero leg risk, and zero engineering time.

For a trade earning net return $r_{\text{net}}$ over $D$ days of capital lockup:
$$\text{Simple APR} = r_{\text{net}} \times \frac{365}{D}, \qquad \text{Compounded APY} = (1 + r_{\text{net}})^{365/D} - 1$$

| Market / Example (Dec 27, 2026) | Lockup $D$ | Net Return $r_{\text{net}}$ | Simple APR | Compounded APY | Excess Over 4.5% T-Bills | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Single-Game NBA/NHL/NFL ML** (Book↔Exch Arb or +EV) | **1 day** | `+1.00%` | **365.0%** | — *(reinvested)* | **+360.5%** | **High Velocity** (target core) |
| **Single-Game NBA/NHL/NFL ML** | **1 day** | `+1.50%` | **547.5%** | — | **+543.0%** | **High Velocity** (target core) |
| **Super Bowl 2027 Futures** (Feb 14, 2027) | **49 days** | `+1.00%` | **7.45%** | **7.70%** | **+3.20%** | **FAIL** (not worth leg/tie risk) |
| **Super Bowl 2027 Futures** | **49 days** | `+4.00%` | **29.8%** | **33.9%** | **+29.4%** | **PASS** (clears 30% APR hurdle) |
| **Oscars 2027: *The Odyssey*** (Kalshi Taker `0.53` + PM Maker `0.45`) | **77 days** | `+0.26%` | **1.23%** | **1.24%** | **−3.26%** | **HARD FAIL** (loses to T-bills!) |
| **Oscars 2027: *The Odyssey*** (Kalshi Maker `0.52` + PM Taker `0.45`) | **77 days** | `+1.30%` | **6.16%** | **6.31%** | **+1.81%** | **FAIL** (1.8% excess for toxic-fill risk) |
| **Oscars 2027** (77 days out, minimum to hit 30% APR hurdle) | **77 days** | **`+6.33%`** | **30.0%** | **33.8%** | **+29.3%** | **Minimum Gate** for hold-to-expiry |
| **Oscars 2027** (Final 14 days before ceremony, Mar 1–14) | **14 days** | **`+1.15%`** | **30.0%** | **34.7%** | **+30.2%** | **PASS** (late-stage awards sweet spot) |
| **MLB 2027 World Series Futures** (~Oct 2027) | **~300 days** | `+5.00%` | **6.08%** | **6.11%** | **+1.61%** | **FAIL** (never hold-to-expiry; swing only) |

> **Hard Engineering Rule for Stage 3:** Gate every hold-to-expiry futures/awards signal on **Annualized ROC ≥ 30% APR** (i.e., $r_{\text{net}} \ge 0.30 \times D / 365$, with an absolute floor of $r_{\text{net}} \ge 1.0\%$ on single-game sports). Unless you explicitly run an early-exit convergence strategy, **long-dated futures are a capital trap for retail bankrolls.**

---

### B. 3-Tier Monthly P&L, Break-Even Volume & Opportunity Cost Model

#### Core Modeling Assumptions
- **Venue Split (No Cross-Margining):** Funds must be prefunded separately across Kalshi, Polymarket US, and Sportsbooks. Rebalancing via ACH takes 1–3 business days (**never** use cards/Apple Pay on Polymarket US — the **2% deposit fee** instantly wipes out 1–2 months of net edge!).
  - **Tier 1 ($500):** `$200` Kalshi (40%) / `$150` Polymarket US (30%) / `$150` 1 Sportsbook (30%). *Tight; restricts max clip to ~$15–$40.*
  - **Tier 2 ($5,000):** `$2,000` Kalshi (40%) / `$1,500` Polymarket US (30%) / `$1,500` 2 Sportsbooks (30%).
  - **Tier 3 ($25,000):** `$12,500` Kalshi (50%) / `$10,000` Polymarket US (40%) / `$2,500` Sportsbooks (10%, capped due to soft-book limiting).
- **Risk Sizing (Fractional Kelly):** For single-leg `+EV` trades with 2%–3% edge on near-even moneylines, **0.25× Kelly** sizes bets at **1.0%–1.5% of bankroll** (`$5–$7.50` at Tier 1; `$50–$75` at Tier 2; `$250–$375` at Tier 3).
- **Monthly Capital Turnover ($T_m$ = Total Monthly Dollars Wagered / Bankroll):**
  - **Bear:** $1.2\times–1.5\times$ (low fill rates, tight markets, strict filters) with **+0.4% to +0.5% net realized edge** after fees & slippage.
  - **Base:** $2.5\times–3.0\times$ (3–6 qualifying single-game trades/day across NBA/NHL/NFL/MLB + selective Entertainment) with **+1.2% to +1.5% net realized edge**. *(Note: Turnover and edge compress slightly at $25K due to orderbook depth limits on Polymarket US and reduced sportsbook share.)*
  - **Bull:** $4.0\times–5.0\times$ with **+1.8% to +2.5% net realized edge** (strong maker fill rates, active book arb before limiting, sharp-line lag capture).

#### Tier-by-Tier Financial Comparison

| Metric | **Tier 1: Hobbyist** (`$500` Bankroll) | **Tier 2: Mid Retail** (`$5,000` Bankroll) | **Tier 3: Scaled Individual** (`$25,000` Bankroll) |
| :--- | :---: | :---: | :---: |
| **Fixed Monthly Cost** | **$0 / mo**<br>*(Local box + free APIs)* | **$40 / mo** *(range $30–$45)*<br>*(Odds API $30 + VPS $10)* | **$150 / mo** *(range $100–$250)*<br>*(Odds API 5M $119 + VPS/DB $31)* |
| **Risk-Free T-Bill Baseline (4.5% APY)** | `$1.88 / mo` (`$22.50/yr`) | `$18.75 / mo` (`$225/yr`) | `$93.75 / mo` (`$1,125/yr`) |
| **Break-Even Monthly Volume** *(to cover fixed cost at 1.5% net edge)* | **$0 / mo** *(0.0×)* | **$2,667 / mo** *(0.53×)* | **$10,000 / mo** *(0.40×)*<br>*(At $250/mo: $16,667/mo, 0.67×)* |
| **Break-Even Monthly Volume** *(at 1.0% net edge)* | **$0 / mo** *(0.0×)* | **$4,000 / mo** *(0.80×)* | **$15,000 / mo** *(0.60×)*<br>*(At $250/mo: $25,000/mo, 1.00×)* |
| **Economic Hurdle** *(Fixed Cost + T-Bill Opportunity Cost)* | `$1.88 / mo` | `$58.75 / mo` | `$243.75 / mo` *(at $150 fixed)* |
| **Bear Case Net Monthly Profit** *(after fixed cost)* | **+$3.75 / mo**<br>*($750 vol @ +0.5%)* | **−$2.50 / mo**<br>*($7.5K vol @ +0.5% − $40)* | **−$30.00 / mo**<br>*($30K vol @ +0.4% − $150)* |
| **Base Case Net Monthly Profit** *(after fixed cost)* | **+$22.50 / mo**<br>*($1.5K vol @ +1.5%)* | **+$185.00 / mo**<br>*($15K vol @ +1.5% − $40)* | **+$600.00 / mo**<br>*($62.5K vol @ +1.2% − $150)* |
| **Bull Case Net Monthly Profit** *(after fixed cost)* | **+$62.50 / mo**<br>*($2.5K vol @ +2.5%)* | **+$510.00 / mo**<br>*($25K vol @ +2.2% − $40)* | **+$1,650.00 / mo**<br>*($100K vol @ +1.8% − $150)* |
| **Base Case Annualized Return on Bankroll** | **+54.0% APR** *(tiny $)* | **+44.4% APR** | **+28.8% APR** *(+$506/mo over T-bills)* |
| **Ongoing Time Cost** *(Monitoring + Manual Book Legs)* | 3–6 hrs/wk (~20 hrs/mo) | 3–5 hrs/wk (~16 hrs/mo) | 2–4 hrs/wk (~12 hrs/mo, mostly auto) |
| **Implied Ongoing Hourly Wage (Base Case)** | **~$1.13 / hr** | **~$11.56 / hr** | **~$50.00 / hr** *(Bull: ~$137/hr)* |

#### The Honest Opportunity-Cost Takeaway
1. **At $500 (Tier 1), this project is strictly R&D / tuition — NOT income.** Building the system requires ~40–70 hours of engineering. Earning `$22.50/mo` does not justify paying `$30/mo` for The Odds API (which would put Tier 1 **negative** every month!). **Tier 1 MUST stay strictly at `$0/mo` fixed cost.**
2. **At $5,000 (Tier 2), paid data ($30/mo) pays for itself easily in Base/Bull**, generating `~$185–$510/mo` (`$2.2K–$6.1K/yr`). However, ongoing hourly yield (`~$11.50/hr`) is only attractive if execution on Kalshi/Polymarket US is automated so maintenance stays under 2–3 hrs/week.
3. **At $25,000+ (Tier 3), the economics become genuinely compelling** (`$600–$1,650/mo`, `$7.2K–$19.8K/yr` net, `$50–$137/hr` ongoing) — **IF AND ONLY IF** the `+1.2% to +1.8%` net edge is real and survives liquidity limits. Never deploy $25K or pay $150/mo before proving the edge on $0/mo paper + $500–$2K live!

---

## 3. Why Individual Machines Lose vs. Where Individuals Can Actually Win

### Why Individual Machines Lose (The 4 Structural Traps)

1. **Institutional Market-Maker Dominance on Major Sports:**
   - Firms like Susquehanna (SIG), Jump Trading, and Kemet operate directly on Kalshi (Premier+ FIX connectivity, up to 12,000 read / 9,600 write tok/s) and Polymarket US (`api.prod.polymarketexchange.com`, institutional rebates above $10M–$200M/mo).
   - They price NFL/NBA moneylines off real-time optical/data-feed models in **<10ms**. An individual Python script over residential/VPS internet polling REST or consuming retail WS (50–250ms RTT) will **lose 99% of speed races** on liquid mainlines.
2. **Adverse Selection & Polymarket's 5-Second Latency Stopgap:**
   - On Maker-Taker arb, your resting limit order gets filled disproportionately when **news breaks** (toxic flow). If a star NBA player is scratched, an informed taker sweeps your resting Kalshi bid at the exact instant Polymarket US reprices 8¢ against you — or worse, Polymarket US enters spike load and rejects your hedge under the **5-second latency stopgap** (`Order Processing Max Delay Exceeded`).
   - **Adverse Selection Math:** Even a **10% toxic-fill rate** costing `5¢` to unwind eats **`0.50¢/contract`** of expected value across *all* trades. Any maker-taker strategy targeting `<1.0¢` net spread is **mathematically negative EV** once adverse selection is included.
3. **The Soft-Sportsbook Limiting Clock (Finite LTV):**
   - DraftKings, FanDuel, and BetMGM systematically profile and limit accounts that consistently beat Closing Line Value (CLV) or hammer stale lines (confirmed by DraftKings' Oct 2026 statement capping sharp accounts to `$0.49–$20`).
   - Realistic lifetime value per US retail account doing pure arbs: **4–16 weeks** and **~$1,500–$4,000 profit per book** (longer if sticking to rounded stakes like `$50/$100` on NFL/NBA mainlines; shorter if hitting niche props/futures). Treat soft-book arb as a **depleting mine**, never a permanent moat.
4. **Hidden Settlement-Rule Bombs (The Asymmetric Heavy-Favorite Trap):**
   - **NFL Regular-Season Ties (~0.3% of games):** Kalshi settles ties at **`$0.50`**, while DraftKings/FanDuel **void/refund 100%**. Near 50/50, a tie is roughly neutral. On a **heavy favorite** (e.g., buying Kalshi YES at `$0.80` hedged with Sportsbook Underdog at `+450`), a tie settles Kalshi at `$0.50` (**−30¢ loss**) while the sportsbook merely refunds your stake (**$0 gain**)! That single edge case destroys ~20–30 arbs' worth of profit.
   - **Cancellations / Rainouts (especially MLB):** Polymarket US settles at **Last Fair Market Price (LFMP)** upon announcement, whereas sportsbooks **void/refund**. Never match rainout-prone MLB games across Polymarket US and sportsbooks without pricing in LFMP divergence!

### Where Individuals Can Actually Win (Genuine Retail Pockets of Edge)

1. **Sharp-Book Consensus `+EV` on Slow-Moving Exchange Quotes (Best Scalable Edge):**
   - Pinnacle and Circa are the sharpest sports pricing oracles in the world (`1.8%–2.5%` vig). Retail traders on Kalshi and Polymarket US routinely push prices 2¢–5¢ away from devigged Pinnacle/Circa fair value — especially on **opening lines, overnight NBA/NHL/MLB slates, and non-marquee games**.
   - By posting **maker limit orders** (0.00¢ fee on non-NFL series; 0.44¢ max on NFL) at `fair_prob - required_edge` and auto-canceling if Pinnacle/Circa moves, an individual avoids the 3.49¢ taker-taker wall, avoids leg risk, and harvests positive CLV on exchanges that **never limit winners**.
2. **Manual Soft-Sportsbook ↔ Exchange Arbitrage (HFT-Proof Moat):**
   - Because GeoComply and mobile app execution block institutional automation, soft books remain slow and fragmented. An individual running a `$0/mo`–`$30/mo` scanner with Discord/Telegram alerts can manually place the soft-book leg FIRST, then hedge on Kalshi/PM US at half the fee floor (`0.00¢–1.75¢`) — compounding a small bankroll rapidly while accounts remain healthy.
3. **Thin Entertainment / Awards Markets (Kalshi-as-Oracle → Polymarket US + Late-Stage Convergence):**
   - Polymarket US Culture (`~$8K/day` volume, `$1.8M` OI) is **100× thinner** than Kalshi Entertainment (`~$859K/day`, `$44M` OI) and largely ignored by sports HFTs.
   - Using Kalshi's deeper orderbook as a fair-value oracle to post maker orders on Polymarket US — or trading cross-exchange dislocations **within 14–21 days of the ceremony** (when annualized ROC easily exceeds 30%–100% APR) or via **early-exit convergence** — offers real retail alpha in smaller clips (`$50–$500`).

---

## 4. Recommended Go-Forward Strategy & Validation Gates (For Stage 3 Architect)

### Exact Phase 1 Scope ($0/mo — Build This)
1. **Primary Module — Sharp-Consensus `+EV` Engine (Sports):**
   - Stream Kalshi + Polymarket US orderbooks via native WebSockets/REST (`$0/mo`).
   - Ingest Pinnacle/Circa odds via **The Odds API Free (500 cr/mo)** targeted on peak pre-game windows (e.g., 1–3 hours pre-tipoff/kickoff) + **SharpAPI Free (17,280 req/day, 60s delay)** for DraftKings/FanDuel scanning (`$0/mo`).
   - Compute **Shin / Power devigged fair probabilities** from Pinnacle/Circa; flag `+EV` exchange opportunities where `net_edge ≥ 1.5%` (maker) or `≥ 2.5%` (taker) after exact fee formulas (using Kalshi `$0.0001` direct-member rounding and Polymarket US post-Dec 31 $\Theta = 0.0695$).
2. **Secondary Module — Manual Sportsbook ↔ Exchange Arb Alerts:**
   - Flag verified 2-way moneyline arbs (`net_spread ≥ 1.0%`, `settlement_compatibility = VERIFIED_COMPATIBLE`) with rounded stake sizing (`$25/$50/$100`) and a strict **"Book First → Exchange Hedge Second"** workflow.
   - Explicitly flag/block heavy-favorite NFL tie asymmetry (`p > 0.70` or `< 0.30` on regular-season NFL) and MLB rainout LFMP mismatches.
3. **Tertiary Module — Entertainment / Awards Dislocation & Convergence Scanner:**
   - Kalshi ↔ Polymarket US only (`$0/mo`, native APIs; skip sportsbook odds APIs for awards).
   - Enforce **Annualized ROC ≥ 30% APR** gate for hold-to-expiry signals, OR tag as `CONVERGENCE_SWING` (requiring ≥2.5¢ gross dislocation + human approval).
4. **Paper-Trading & CLV Validator (Mandatory Before Live Dollars):**
   - Log every signal with **quote persistence** (check if the price is still executable 5s, 15s, and 30s later!) and **Closing Line Value (CLV)** against Pinnacle/Circa closing no-vig fair value.
   - *Why CLV matters:* On 50/50 bets with a +2.5% true edge, raw win/loss P&L has a 5% standard error over 100 bets (~31% chance of being down despite real edge!) and needs **~1,600 bets** for $z \ge 2.0$ significance. **CLV measures edge directly with 10× lower variance**, giving statistical clarity in **100–200 signals (2–4 weeks)**.

### Explicitly Out of Scope (Do NOT Build in Stage 3)
- ❌ **Pure Kalshi ↔ Polymarket US Taker-Taker HFT Arb Engine** (dead post-Dec 31 at 3.49¢ fee floor).
- ❌ **Automated Sportsbook Bet-Placement / Browser Clicking** (GeoComply ban + ToS violation).
- ❌ **Long-Dated Hold-to-Expiry Futures Arb** (<30% APR lockup trap).
- ❌ **Paid Odds APIs ($30–$249/mo) or Paid VPS** during Phase 1 validation.

---

### Hard Quantitative Validation Thresholds (Kill / Scale Gates)

Run the `$0/mo` Phase 1 paper trader for **2–4 weeks** (minimum **100 qualified signals**). Only advance when **ALL** gates in a stage are met:

| Gate Transition | Required Signal Volume | Required Edge / CLV Proof | Execution & Risk Hygiene | Action if Failed |
| :--- | :--- | :--- | :--- | :--- |
| **Gate 1: Paper ($0) → Micro-Live ($500–$1K, $0/mo fixed)** | ≥ **20 qualified signals/week** (≥100 total over 2–4 wks) | • **+EV:** Mean **CLV ≥ +1.5%** vs. Pinnacle/Circa closing no-vig line ($p < 0.05$)<br>• **Arb:** Simulated net ROI **≥ +1.2%** after post-Dec 31 fees & 0.5¢ slippage haircut | • ≥60% of signals survive **5s** (exchange) / **20s** (manual book)<br>• **0** side-inversion bugs or unflagged settlement mismatches | **STOP / PIVOT.** Do not risk real capital or pay for APIs. |
| **Gate 2: Micro-Live ($500–$1K) → Mid Retail ($5K, $30–$45/mo)** | ≥ **100 real-money fills** over 4–8 weeks | • Realized **CLV ≥ +1.5%** and realized net ROI **≥ +1.0%** after actual exchange fees & partial-fill unwinds<br>• Actual maker fill rate ≥ 25% without toxic-fill drag exceeding 0.5¢/trade | • Zero unhandled leg-risk blowups (stopgap circuit breaker tested)<br>• Monthly projected gross profit ≥ **3× fixed cost** (≥$120/mo) | Stay on `$0/mo` hobbyist tier or wind down. |
| **Gate 3: Mid Retail ($5K) → Scaled ($25K+, $150/mo)** | ≥ **500 real-money fills** over 3–6 months | • Realized net ROI **≥ +1.2%** on **$15K+/mo** volume with **≥75% of profit from exchange `+EV`/maker** (not decaying soft-book arbs) | • Orderbook depth check confirms 3×–5× larger clip sizes don't move market >0.3¢<br>• Net monthly profit clears **$250+/mo** (fixed cost + T-bill hurdle) | Cap bankroll at $5K–$10K; do not upgrade to $119+/mo API tier. |

---

### Answers to Stage 1's 5 Open Questions
1. **Pure Arb vs. Single-Leg `+EV`?** Single-leg `+EV` (using devigged Pinnacle/Circa → maker orders on Kalshi/PM US) is **5×–10× more scalable** and is the only path to Tier 3 ($25K+).
2. **Maker-Taker Viability?** Only viable on wide-spread, fast-turnover markets with **≥1.5¢–2.0¢ net spread** and **≥30% APR**; fails on 77-day Oscars lockups and liquid NFL mainlines due to adverse selection + Polymarket's 5s stopgap.
3. **Capital Lockup Threshold?** Hard gate of **≥30% annualized ROC** for any hold-to-expiry futures/awards trade (requires ≥6.3% net spread at 77 days, dropping to ≥1.15% in the final 14 days).
4. **Sportsbook Data ROI?** **Strictly `$0/mo` in Phase 1** (Tier 1 $500 bankroll cannot cover `$30/mo`). Upgrade to `$30/mo` The Odds API 20K *only* after passing Gate 2 into a `$5,000+` bankroll.
5. **Minimum Viable Bankroll Split?** **40% Kalshi / 30% Polymarket US / 30% Sportsbooks** for Tiers 1–2, shifting to **50% Kalshi / 40% Polymarket US / 10% Sportsbooks** at Tier 3 (`$25K+`) as soft-book limits cap sportsbook deployment. Fund exclusively via **ACH** to avoid Polymarket US's 2% card fee.
