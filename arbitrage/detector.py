"""Signal detection engines for cross-platform arbitrage & sharp-consensus +EV.

Engines:
1. Sharp-Consensus +EV (`detect_ev_signals`): maker-preferred, 0.25x fractional Kelly sizing.
2. Manual Book-First -> Exchange-Second Arb (`detect_book_exchange_arbs`): >=1.2% net ROI after
   post-Dec 31 exchange fees + 0.5c slippage haircut, with natural rounded sportsbook stakes.
3. APR-Gated Entertainment Dislocations (`detect_entertainment_dislocations`): Kalshi <-> PM US
   gated at >=30% APR for hold-to-expiry or tagged `ENTERTAINMENT_CONVERGENCE` for human review.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

from arbitrage.config import ArbConfig
from arbitrage.fees import decimal_to_american, venue_fee_per_contract, venue_fee_usd
from arbitrage.schemas import (
    EXCHANGE_VENUES,
    SOFT_BOOK_VENUES,
    ArbSignal,
    CanonicalEvent,
    EntertainmentDislocationSignal,
    EvSignal,
    ExecutionRole,
    MarketCategory,
    MatchedMarketPair,
    SettlementRuleCompat,
    SignalStrategy,
    Venue,
    VenueQuote,
)

NATURAL_BOOK_STAKES: tuple[float, ...] = (25.0, 50.0, 100.0, 150.0, 200.0)


def _new_signal_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _event_from_quote(q: VenueQuote) -> CanonicalEvent:
    now = datetime.now(UTC)
    start_dt = q.start_time_utc or now
    settle_dt = q.settlement_time_utc or (start_dt + timedelta(hours=4))
    return CanonicalEvent(
        event_key=q.event_key,
        category=q.category,
        league=q.league,
        start_time_utc=start_dt,
        settlement_time_utc=settle_dt,
        home_entity_id=q.home_entity_id,
        away_entity_id=q.away_entity_id,
        outcome_entity_id=q.outcome_entity_id,
        display_name=q.display_name or q.event_key,
        is_regular_season=q.is_regular_season,
    )


def _compute_kelly_contracts(
    *,
    p_fair: float,
    exec_price: float,
    fee_per_contract: float,
    venue_bankroll_usd: float,
    kelly_fraction: float,
    max_trade_usd: float,
    available_size: float,
) -> tuple[int, float]:
    """Compute 0.25x fractional Kelly contracts and stake USD."""
    unit_cost = exec_price + fee_per_contract
    if unit_cost <= 0.0 or unit_cost >= 1.0 or p_fair <= unit_cost:
        return 0, 0.0
    full_kelly = (p_fair - unit_cost) / (1.0 - unit_cost)
    if full_kelly <= 0.0:
        return 0, 0.0
    target_stake = min(
        kelly_fraction * full_kelly * venue_bankroll_usd,
        max_trade_usd,
        available_size * unit_cost,
    )
    contracts = math.floor(target_stake / unit_cost)
    if contracts <= 0:
        return 0, 0.0
    actual_stake = round(contracts * unit_cost, 4)
    return contracts, actual_stake


# ---------------------------------------------------------------------------
# Engine 1: Sharp-Consensus +EV
# ---------------------------------------------------------------------------


def detect_ev_signals(
    exchange_quotes: Sequence[VenueQuote],
    sharp_consensus: Mapping[tuple[str, str], tuple[float, tuple[Venue, ...]]],
    *,
    config: ArbConfig | None = None,
    devig_method: Literal["power", "multiplicative"] = "power",
) -> list[EvSignal]:
    """Evaluate exchange quotes against devigged Pinnacle/Circa sharp consensus."""
    cfg = config or ArbConfig()
    signals: list[EvSignal] = []

    for q in exchange_quotes:
        if q.venue not in EXCHANGE_VENUES or q.is_three_way:
            continue
        consensus = sharp_consensus.get((q.event_key, q.outcome_entity_id))
        if consensus is None:
            continue
        p_fair_yes, sharp_sources = consensus
        if not (0.01 < p_fair_yes < 0.99):
            continue

        tick = q.min_tick_size
        candidates: list[
            tuple[Literal["BUY_YES", "BUY_NO"], ExecutionRole, float, float, float]
        ] = []

        # BUY_YES candidates (maker preferred, taker fallback)
        if q.yes_bid is not None and q.yes_bid_size >= cfg.min_contracts:
            if q.yes_ask is not None and (q.yes_ask - q.yes_bid) >= (2.0 * tick - 1e-9):
                p_maker_yes = round(min(q.yes_bid + tick, q.yes_ask - tick), 4)
            else:
                p_maker_yes = q.yes_bid
            candidates.append(
                ("BUY_YES", ExecutionRole.MAKER, p_maker_yes, p_fair_yes, q.yes_bid_size)
            )

        if q.yes_ask is not None and q.yes_ask_size >= cfg.min_contracts:
            candidates.append(
                ("BUY_YES", ExecutionRole.TAKER, q.yes_ask, p_fair_yes, q.yes_ask_size)
            )

        # BUY_NO candidates (symmetric against 1 - p_fair_yes)
        p_fair_no = 1.0 - p_fair_yes
        if q.yes_ask is not None and q.yes_ask_size >= cfg.min_contracts:
            no_bid = round(1.0 - q.yes_ask, 4)
            no_ask = round(1.0 - q.yes_bid, 4) if q.yes_bid is not None else None
            if no_ask is not None and (no_ask - no_bid) >= (2.0 * tick - 1e-9):
                p_maker_no = round(min(no_bid + tick, no_ask - tick), 4)
            else:
                p_maker_no = no_bid
            candidates.append(
                ("BUY_NO", ExecutionRole.MAKER, p_maker_no, p_fair_no, q.yes_ask_size)
            )

        if q.no_ask is not None and q.no_ask_size >= cfg.min_contracts:
            candidates.append(("BUY_NO", ExecutionRole.TAKER, q.no_ask, p_fair_no, q.no_ask_size))

        best_sig: EvSignal | None = None
        venue_bankroll = cfg.venue_bankroll_usd(q.venue.value)

        for target_side, role, p_exec, p_fair_side, avail_size in candidates:
            if not (cfg.min_executable_price <= p_exec <= cfg.max_executable_price):
                continue
            fee = venue_fee_per_contract(
                venue=q.venue,
                role=role,
                price=p_exec,
                series_ticker=q.series_ticker,
                fee_multiplier=q.fee_multiplier,
                is_maker_fee_series=q.is_maker_fee_series,
                direct_member=cfg.kalshi_direct_member,
                polymarket_taker_rate=cfg.polymarket_us_taker_rate,
            )
            gross_edge = p_fair_side - p_exec
            net_edge = gross_edge - fee
            min_edge = cfg.min_ev_maker if role == ExecutionRole.MAKER else cfg.min_ev_taker
            if net_edge < min_edge - 1e-12:
                continue

            contracts, stake_usd = _compute_kelly_contracts(
                p_fair=p_fair_side,
                exec_price=p_exec,
                fee_per_contract=fee,
                venue_bankroll_usd=venue_bankroll,
                kelly_fraction=cfg.kelly_fraction,
                max_trade_usd=cfg.max_stake_per_trade_usd,
                available_size=avail_size,
            )
            if contracts < cfg.min_contracts:
                continue

            sig = EvSignal(
                signal_id=_new_signal_id("ev"),
                event=_event_from_quote(q),
                quote=q,
                target_side=target_side,
                execution_role=role,
                target_price=round(p_exec, 4),
                sharp_fair_prob=round(p_fair_side, 6),
                sharp_sources=sharp_sources,
                devig_method=devig_method,
                gross_edge=round(gross_edge, 6),
                fee_per_contract=round(fee, 6),
                net_edge=round(net_edge, 6),
                kelly_fraction=cfg.kelly_fraction,
                recommended_contracts=contracts,
                recommended_stake_usd=stake_usd,
                available_size=avail_size,
            )
            if best_sig is None or (
                sig.net_edge > best_sig.net_edge + 1e-9
                or (
                    abs(sig.net_edge - best_sig.net_edge) <= 1e-9
                    and sig.execution_role == ExecutionRole.MAKER
                )
            ):
                best_sig = sig

        if best_sig is not None:
            signals.append(best_sig)

    # Deduplicate mirror-side bets backing the exact same outcome on the same venue & event
    # (e.g., Kalshi BUF BUY_YES vs MIA BUY_NO, or Polymarket US LONG BUY_YES vs SHORT BUY_NO).
    deduped: dict[tuple[Venue, str, str], EvSignal] = {}
    for sig in signals:
        ev = sig.event
        if sig.target_side == "BUY_YES":
            backed_entity = ev.outcome_entity_id
        elif ev.home_entity_id and ev.away_entity_id:
            if ev.outcome_entity_id == ev.home_entity_id:
                backed_entity = ev.away_entity_id
            elif ev.outcome_entity_id == ev.away_entity_id:
                backed_entity = ev.home_entity_id
            else:
                backed_entity = f"not:{ev.outcome_entity_id}"
        else:
            backed_entity = f"not:{ev.outcome_entity_id}"

        key = (sig.quote.venue, ev.event_key, backed_entity)
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = sig
            continue
        better_edge = sig.net_edge > existing.net_edge + 1e-9
        tied = abs(sig.net_edge - existing.net_edge) <= 1e-9
        better_role = (
            sig.execution_role == ExecutionRole.MAKER
            and existing.execution_role != ExecutionRole.MAKER
        )
        same_role = sig.execution_role == existing.execution_role
        better_side = sig.target_side == "BUY_YES" and existing.target_side != "BUY_YES"
        if better_edge or (tied and (better_role or (same_role and better_side))):
            deduped[key] = sig

    result = list(deduped.values())
    result.sort(key=lambda s: s.net_edge, reverse=True)
    return result


# ---------------------------------------------------------------------------
# Engine 2: Manual Soft Sportsbook -> Exchange Arbitrage
# ---------------------------------------------------------------------------


def _pair_allowed_for_book_arb(pair: MatchedMarketPair, cfg: ArbConfig) -> bool:
    if pair.settlement_compat == SettlementRuleCompat.BLOCKED:
        return False
    if not pair.side_orientation_verified:
        return False
    if pair.settlement_compat == SettlementRuleCompat.VERIFIED_COMPATIBLE:
        return True
    if "NFL_TIE_HEAVY_FAV_ASYMMETRY" in pair.warning_codes:
        return False
    if "NFL_TIE_MINOR_ASYMMETRY" in pair.warning_codes:
        return cfg.allow_nfl_minor_tie_arb
    if "MLB_PM_LFMP_VS_BOOK_VOID" in pair.warning_codes:
        return cfg.allow_mlb_pm_rainout_arb
    return False


def detect_book_exchange_arbs(
    matched_pairs: Sequence[MatchedMarketPair],
    *,
    config: ArbConfig | None = None,
) -> list[ArbSignal]:
    """Detect Book-First -> Exchange-Second arbs clearing >=1.2% net ROI after fees+slippage."""
    cfg = config or ArbConfig()
    signals: list[ArbSignal] = []

    for pair in matched_pairs:
        if not _pair_allowed_for_book_arb(pair, cfg):
            continue

        # Identify which leg is the soft sportsbook and which is the exchange
        if pair.leg_a.venue in SOFT_BOOK_VENUES and pair.leg_b.venue in EXCHANGE_VENUES:
            book_q, exch_q = pair.leg_a, pair.leg_b
        elif pair.leg_b.venue in SOFT_BOOK_VENUES and pair.leg_a.venue in EXCHANGE_VENUES:
            book_q, exch_q = pair.leg_b, pair.leg_a
        else:
            continue

        if book_q.decimal_odds is None or book_q.decimal_odds <= 1.0:
            continue

        # Determine exact opposing hedge leg on the exchange
        if book_q.outcome_entity_id == exch_q.outcome_entity_id:
            # Book backs Team A -> Exchange buys Team A NO at (1 - yes_bid)
            exch_side: Literal["BUY_YES", "BUY_NO"] = "BUY_NO"
            exch_price = exch_q.no_ask
            exch_avail = exch_q.no_ask_size
        else:
            # Book backs Team A -> Exchange buys opposing Team B YES at yes_ask
            exch_side = "BUY_YES"
            exch_price = exch_q.yes_ask
            exch_avail = exch_q.yes_ask_size

        if exch_price is None or not (
            cfg.min_executable_price <= exch_price <= cfg.max_executable_price
        ):
            continue
        if exch_avail < cfg.min_contracts:
            continue

        # Select largest natural rounded sportsbook stake fitting budget & exchange depth
        valid_stakes = [s for s in NATURAL_BOOK_STAKES if s <= cfg.max_book_stake_usd]
        if not valid_stakes:
            valid_stakes = [cfg.max_book_stake_usd]

        best_arb: ArbSignal | None = None
        for stake_book in reversed(valid_stakes):
            contracts = int(round(stake_book * book_q.decimal_odds))
            if contracts < cfg.min_contracts or contracts > exch_avail:
                continue

            exch_fee = venue_fee_usd(
                venue=exch_q.venue,
                role=ExecutionRole.TAKER,
                contracts=contracts,
                price=exch_price,
                series_ticker=exch_q.series_ticker,
                fee_multiplier=exch_q.fee_multiplier,
                direct_member=cfg.kalshi_direct_member,
                polymarket_taker_rate=cfg.polymarket_us_taker_rate,
            )
            slippage = cfg.arb_slippage_per_contract * contracts
            total_outlay = stake_book + (contracts * exch_price) + exch_fee + slippage
            guaranteed_payout = min(stake_book * book_q.decimal_odds, float(contracts))
            net_profit = guaranteed_payout - total_outlay
            net_roi = net_profit / total_outlay if total_outlay > 0.0 else -1.0

            if net_roi < cfg.min_arb_net_roi - 1e-12:
                continue

            amer = (
                book_q.american_odds
                if book_q.american_odds is not None
                else decimal_to_american(book_q.decimal_odds)
            )
            best_arb = ArbSignal(
                signal_id=_new_signal_id("arb"),
                pair=pair,
                book_venue=book_q.venue,
                book_outcome_name=book_q.outcome_entity_id,
                book_american_odds=amer,
                book_decimal_odds=round(book_q.decimal_odds, 4),
                book_stake_usd=stake_book,
                exchange_venue=exch_q.venue,
                exchange_market_id=exch_q.venue_market_id,
                exchange_side=exch_side,
                exchange_limit_price=round(exch_price, 4),
                exchange_contracts=contracts,
                exchange_fee_usd=round(exch_fee, 4),
                slippage_haircut_usd=round(slippage, 4),
                total_outlay_usd=round(total_outlay, 4),
                guaranteed_payout_usd=round(guaranteed_payout, 4),
                net_profit_usd=round(net_profit, 4),
                net_roi=round(net_roi, 6),
            )
            break

        if best_arb is not None:
            signals.append(best_arb)

    signals.sort(key=lambda s: s.net_roi, reverse=True)
    return signals


# ---------------------------------------------------------------------------
# Engine 3: APR-Gated Entertainment Dislocations (Kalshi <-> Polymarket US)
# ---------------------------------------------------------------------------


def detect_entertainment_dislocations(
    matched_pairs: Sequence[MatchedMarketPair],
    *,
    config: ArbConfig | None = None,
    now_utc: datetime | None = None,
) -> list[EntertainmentDislocationSignal]:
    """Detect Kalshi <-> Polymarket US entertainment dislocations gated at >=30% APR."""
    cfg = config or ArbConfig()
    now = now_utc or datetime.now(UTC)
    signals: list[EntertainmentDislocationSignal] = []

    for pair in matched_pairs:
        if pair.event.category != MarketCategory.ENTERTAINMENT:
            continue
        if (
            pair.settlement_compat == SettlementRuleCompat.BLOCKED
            or not pair.side_orientation_verified
        ):
            continue
        if {pair.leg_a.venue, pair.leg_b.venue} != EXCHANGE_VENUES:
            continue

        lockup_days = max(
            1.0,
            (pair.event.settlement_time_utc - now).total_seconds() / 86_400.0,
        )

        # Evaluate both cross-venue directions: (YES on A, NO on B) and (YES on B, NO on A)
        directions = (
            (pair.leg_a, pair.leg_b),
            (pair.leg_b, pair.leg_a),
        )
        best_ent: EntertainmentDislocationSignal | None = None

        for yes_leg, no_leg in directions:
            yes_ask = yes_leg.yes_ask
            no_ask = no_leg.no_ask
            if yes_ask is None or no_ask is None:
                continue
            if not (cfg.min_executable_price <= yes_ask <= cfg.max_executable_price):
                continue
            if not (cfg.min_executable_price <= no_ask <= cfg.max_executable_price):
                continue

            gross_dislocation = 1.0 - (yes_ask + no_ask)
            if gross_dislocation <= 0.0:
                continue

            # Evaluate best executable fee structure: maker on 0%-maker venue + taker on other
            fee_yes_maker = venue_fee_per_contract(
                yes_leg.venue,
                ExecutionRole.MAKER,
                yes_ask,
                series_ticker=yes_leg.series_ticker,
                fee_multiplier=yes_leg.fee_multiplier,
                is_maker_fee_series=yes_leg.is_maker_fee_series,
                direct_member=cfg.kalshi_direct_member,
                polymarket_taker_rate=cfg.polymarket_us_taker_rate,
            )
            fee_no_taker = venue_fee_per_contract(
                no_leg.venue,
                ExecutionRole.TAKER,
                no_ask,
                series_ticker=no_leg.series_ticker,
                fee_multiplier=no_leg.fee_multiplier,
                direct_member=cfg.kalshi_direct_member,
                polymarket_taker_rate=cfg.polymarket_us_taker_rate,
            )
            fee_yes_taker = venue_fee_per_contract(
                yes_leg.venue,
                ExecutionRole.TAKER,
                yes_ask,
                series_ticker=yes_leg.series_ticker,
                fee_multiplier=yes_leg.fee_multiplier,
                direct_member=cfg.kalshi_direct_member,
                polymarket_taker_rate=cfg.polymarket_us_taker_rate,
            )
            fee_no_maker = venue_fee_per_contract(
                no_leg.venue,
                ExecutionRole.MAKER,
                no_ask,
                series_ticker=no_leg.series_ticker,
                fee_multiplier=no_leg.fee_multiplier,
                is_maker_fee_series=no_leg.is_maker_fee_series,
                direct_member=cfg.kalshi_direct_member,
                polymarket_taker_rate=cfg.polymarket_us_taker_rate,
            )
            est_fees = min(fee_yes_maker + fee_no_taker, fee_yes_taker + fee_no_maker)
            outlay_per_unit = yes_ask + no_ask + est_fees
            net_spread = 1.0 - outlay_per_unit
            net_return = net_spread / outlay_per_unit if outlay_per_unit > 0.0 else -1.0
            apr = net_return * (365.0 / lockup_days)

            yes_depth_usd = yes_leg.yes_ask_size * yes_ask
            no_depth_usd = no_leg.no_ask_size * no_ask
            avail_contracts = int(math.floor(min(yes_leg.yes_ask_size, no_leg.no_ask_size)))
            if avail_contracts < cfg.min_contracts:
                continue

            max_by_trade = int(math.floor(cfg.max_stake_per_trade_usd / max(outlay_per_unit, 0.01)))
            rec_contracts = max(
                cfg.min_contracts, min(avail_contracts, max(max_by_trade, cfg.min_contracts))
            )

            strategy: (
                Literal[
                    SignalStrategy.ENTERTAINMENT_APR_ARB,
                    SignalStrategy.ENTERTAINMENT_CONVERGENCE,
                ]
                | None
            ) = None

            if (
                apr >= cfg.min_entertainment_apr - 1e-12
                and net_spread >= cfg.min_entertainment_net_spread - 1e-12
            ):
                strategy = SignalStrategy.ENTERTAINMENT_APR_ARB
            elif (
                gross_dislocation >= cfg.min_entertainment_convergence_gross - 1e-12
                and yes_depth_usd >= cfg.min_entertainment_depth_usd
                and no_depth_usd >= cfg.min_entertainment_depth_usd
            ):
                strategy = SignalStrategy.ENTERTAINMENT_CONVERGENCE

            if strategy is None:
                continue

            sig = EntertainmentDislocationSignal(
                signal_id=_new_signal_id("ent"),
                pair=pair,
                strategy=strategy,
                buy_yes_venue=yes_leg.venue,
                buy_yes_price=round(yes_ask, 4),
                buy_no_venue=no_leg.venue,
                buy_no_price=round(no_ask, 4),
                gross_dislocation=round(gross_dislocation, 6),
                estimated_fees=round(est_fees, 6),
                net_return=round(net_return, 6),
                lockup_days=round(lockup_days, 2),
                annualized_roc_apr=round(apr, 6),
                requires_human_approval=True,
                recommended_contracts=rec_contracts,
            )
            if best_ent is None or sig.annualized_roc_apr > best_ent.annualized_roc_apr:
                best_ent = sig

        if best_ent is not None:
            signals.append(best_ent)

    signals.sort(key=lambda s: s.annualized_roc_apr, reverse=True)
    return signals
