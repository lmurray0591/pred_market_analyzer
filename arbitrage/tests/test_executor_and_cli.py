"""Unit tests for ArbExecutor dry-run/live guardrails, circuit breakers, manual alerts, and CLI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from arbitrage.cli import build_parser, main
from arbitrage.config import ArbConfig
from arbitrage.detector import detect_book_exchange_arbs
from arbitrage.executor import ArbExecutor, format_manual_arb_alert
from arbitrage.matcher import match_quotes
from arbitrage.schemas import (
    CanonicalEvent,
    EvSignal,
    ExecutionRole,
    League,
    MarketCategory,
    Venue,
    VenueQuote,
)
from src.schemas import LIVE_TRADING_CONFIRMATION_PHRASE


def _sample_ev_signal(venue: Venue = Venue.POLYMARKET_US, stake: float = 15.0) -> EvSignal:
    now = datetime(2026, 12, 27, 21, 0, tzinfo=UTC)
    ev = CanonicalEvent(
        event_key="nba:2026-12-27:BOS@LAL",
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        start_time_utc=now,
        settlement_time_utc=now + timedelta(hours=3),
        home_entity_id="LAL",
        away_entity_id="BOS",
        outcome_entity_id="BOS",
        display_name="BOS @ LAL",
    )
    q = VenueQuote(
        venue=venue,
        event_key=ev.event_key,
        outcome_entity_id="BOS",
        venue_market_id="aec-nba-bos-lal-2026-12-27",
        venue_side_label="LONG",
        yes_bid=0.50,
        yes_ask=0.52,
        yes_bid_size=200.0,
        yes_ask_size=200.0,
    )
    return EvSignal(
        signal_id="ev-exec-001",
        event=ev,
        quote=q,
        target_side="BUY_YES",
        execution_role=ExecutionRole.MAKER,
        target_price=0.51,
        sharp_fair_prob=0.55,
        sharp_sources=(Venue.PINNACLE,),
        devig_method="power",
        gross_edge=0.04,
        fee_per_contract=0.0,
        net_edge=0.04,
        kelly_fraction=0.25,
        recommended_contracts=25,
        recommended_stake_usd=stake,
        available_size=200.0,
    )


@pytest.mark.asyncio
async def test_executor_dry_run_default_and_live_phrase_guard(tmp_config: ArbConfig) -> None:
    # Rejects live mode without exact confirmation phrase
    with pytest.raises(PermissionError, match=LIVE_TRADING_CONFIRMATION_PHRASE):
        ArbExecutor(config=tmp_config, dry_run=False, confirm_live_trading="WRONG_PHRASE")

    # Dry-run default simulates without submitting live order
    ex = ArbExecutor(config=tmp_config, dry_run=True)
    sig = _sample_ev_signal()
    rcpt = await ex.execute_ev_signal(sig)
    assert rcpt.dry_run is True
    assert rcpt.status == "DRY_RUN_SIMULATED"


@pytest.mark.asyncio
async def test_executor_kill_switch_and_stopgap_circuit_breaker(tmp_config: ArbConfig) -> None:
    ex = ArbExecutor(config=tmp_config, dry_run=True)
    sig = _sample_ev_signal(venue=Venue.POLYMARKET_US)

    # Trip Polymarket 5s stopgap breaker
    ex.trip_polymarket_stopgap()
    assert ex.polymarket_circuit_open is True
    rcpt_cb = await ex.execute_ev_signal(sig)
    assert rcpt_cb.status == "CIRCUIT_BREAKER_OPEN"

    # Trip daily loss kill switch on Kalshi
    ex_k = ArbExecutor(config=tmp_config, dry_run=True)
    ex_k.record_realized_pnl(-55.0)
    assert ex_k.kill_switch_tripped is True
    rcpt_ks = await ex_k.execute_ev_signal(_sample_ev_signal(venue=Venue.KALSHI))
    assert rcpt_ks.status == "REJECTED_GUARDRAIL"
    assert "kill switch" in rcpt_ks.message.lower()


@pytest.mark.asyncio
async def test_manual_arb_alert_formatter(tmp_config: ArbConfig, base_utc: datetime) -> None:
    q_dk = VenueQuote(
        venue=Venue.DRAFTKINGS,
        event_key="nba:2026-12-27:BOS@LAL",
        outcome_entity_id="BOS",
        venue_market_id="dk-nba-bos",
        venue_side_label="ML_AWAY",
        yes_ask=0.4444,
        yes_ask_size=1000.0,
        american_odds=125,
        decimal_odds=2.25,
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        away_entity_id="BOS",
        home_entity_id="LAL",
        display_name="BOS @ LAL",
        start_time_utc=base_utc,
        settlement_time_utc=base_utc + timedelta(hours=3),
    )
    q_k = VenueQuote(
        venue=Venue.KALSHI,
        event_key="nba:2026-12-27:BOS@LAL",
        outcome_entity_id="BOS",
        venue_market_id="KXNBAGAME-26DEC27BOSLAL-BOS",
        venue_side_label="YES",
        yes_bid=0.54,
        yes_ask=0.55,
        yes_bid_size=500.0,
        yes_ask_size=500.0,
        series_ticker="KXNBAGAME",
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        away_entity_id="BOS",
        home_entity_id="LAL",
        display_name="BOS @ LAL",
        start_time_utc=base_utc,
        settlement_time_utc=base_utc + timedelta(hours=3),
    )
    arbs = detect_book_exchange_arbs(
        match_quotes([q_dk], [q_k], hedge_mode=True), config=tmp_config
    )
    assert len(arbs) == 1
    alert_text = format_manual_arb_alert(arbs[0])
    assert "STEP 1 (BOOK FIRST - MANUAL):" in alert_text
    assert "STEP 2 (EXCHANGE HEDGE SECOND" in alert_text
    assert "Draftkings" in alert_text
    assert "KXNBAGAME-26DEC27BOSLAL-BOS" in alert_text

    ex = ArbExecutor(config=tmp_config, dry_run=True)
    text, rcpt = await ex.emit_manual_arb_alert(arbs[0])
    assert text == alert_text
    assert rcpt.status == "MANUAL_ALERT_EMITTED"


def test_cli_parser_and_report_subcommand(
    tmp_config: ArbConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    ns = parser.parse_args(["scan", "--leagues", "nfl,oscars", "--json"])
    assert ns.command == "scan"
    assert ns.as_json is True

    rc = main(["report", "--db-path", str(tmp_config.db_path), "--days", "30", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"gate1_status": "INSUFFICIENT_DATA"' in out
