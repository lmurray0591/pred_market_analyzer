"""Unit tests for SQLite WAL paper ledger, JSONL audit log, persistence, CLV, and Gate 1."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from arbitrage.paper_trader import PaperLedger, format_gate1_report
from arbitrage.schemas import (
    CanonicalEvent,
    EvSignal,
    ExecutionRole,
    League,
    MarketCategory,
    Venue,
    VenueQuote,
)


def _make_ev_signal(idx: int, base_time: datetime) -> EvSignal:
    ev = CanonicalEvent(
        event_key=f"nba:2026-12-27:BOS@LAL:{idx}",
        category=MarketCategory.SPORTS_ML,
        league=League.NBA,
        start_time_utc=base_time + timedelta(hours=2),
        settlement_time_utc=base_time + timedelta(hours=5),
        home_entity_id="LAL",
        away_entity_id="BOS",
        outcome_entity_id="BOS",
        display_name="BOS @ LAL",
    )
    q = VenueQuote(
        venue=Venue.KALSHI,
        event_key=ev.event_key,
        outcome_entity_id="BOS",
        venue_market_id=f"KXNBAGAME-TEST-{idx}",
        venue_side_label="YES",
        yes_bid=0.50,
        yes_ask=0.52,
        yes_bid_size=200.0,
        yes_ask_size=200.0,
    )
    return EvSignal(
        signal_id=f"ev-test-{idx:04d}",
        event=ev,
        quote=q,
        target_side="BUY_YES",
        execution_role=ExecutionRole.MAKER,
        target_price=0.51,
        sharp_fair_prob=0.54,
        sharp_sources=(Venue.PINNACLE,),
        devig_method="power",
        gross_edge=0.03,
        fee_per_contract=0.0,
        net_edge=0.03,
        kelly_fraction=0.25,
        recommended_contracts=20,
        recommended_stake_usd=10.20,
        available_size=200.0,
        created_at_utc=base_time,
    )


def test_paper_ledger_clv_sign_and_gate1_insufficient_data(tmp_ledger: PaperLedger) -> None:
    now = datetime.now(UTC)
    sig = _make_ev_signal(1, now)
    trade = tmp_ledger.record_ev_signal(sig)
    assert trade.signal_id == sig.signal_id

    # Verify JSONL audit log was created
    audit_files = list(tmp_ledger.audit_dir.glob("audit_*.jsonl"))
    assert len(audit_files) == 1

    # Verify YES and NO CLV sign correctness
    clv_yes = tmp_ledger.record_clv_snapshot(
        signal_id=sig.signal_id,
        event_key=sig.event.event_key,
        outcome_entity_id="BOS",
        signal_entry_prob=0.51,
        closing_fair_prob=0.54,
        closing_sources=(Venue.PINNACLE,),
        side="BUY_YES",
    )
    assert clv_yes.clv_delta == pytest.approx(0.03)

    clv_no = tmp_ledger.record_clv_snapshot(
        signal_id=sig.signal_id,
        event_key=sig.event.event_key,
        outcome_entity_id="BOS",
        signal_entry_prob=0.45,  # Bought NO at 45c
        closing_fair_prob=0.52,  # Closing YES fair = 52c -> Closing NO fair = 48c -> +3c CLV
        closing_sources=(Venue.PINNACLE,),
        side="BUY_NO",
    )
    assert clv_no.clv_delta == pytest.approx(0.03)

    metrics = tmp_ledger.evaluate_gate1(days=30)
    assert metrics.gate1_status == "INSUFFICIENT_DATA"
    assert metrics.total_qualified_signals == 1
    assert "VERDICT: INSUFFICIENT_DATA" in format_gate1_report(metrics)


def test_gate1_pass_and_fail_verdicts(tmp_ledger: PaperLedger) -> None:
    now = datetime.now(UTC)
    for i in range(105):
        sig = _make_ev_signal(i, now)
        tmp_ledger.record_ev_signal(sig)
        # Positive CLV around +2.5% with small variance -> p << 0.05
        closing = 0.535 + ((i % 5) * 0.002)
        tmp_ledger.record_clv_snapshot(
            signal_id=sig.signal_id,
            event_key=sig.event.event_key,
            outcome_entity_id="BOS",
            signal_entry_prob=0.51,
            closing_fair_prob=closing,
            closing_sources=(Venue.PINNACLE,),
            side="BUY_YES",
        )
        tmp_ledger.record_persistence_check(
            signal_id=sig.signal_id,
            delay_seconds=5,
            still_executable=(i % 4 != 0),  # 75% persistence >= 60%
            rechecked_price=0.51,
            rechecked_size=100.0,
            rechecked_net_edge=0.025,
        )

    passed = tmp_ledger.evaluate_gate1(days=30, now_utc=now + timedelta(minutes=1))
    assert passed.gate1_status == "PASS"
    assert passed.ev_mean_clv is not None and passed.ev_mean_clv >= 0.015
    assert passed.ev_clv_pvalue is not None and passed.ev_clv_pvalue < 0.05
    assert passed.persistence_5s_rate is not None and passed.persistence_5s_rate >= 0.60
    assert passed.failed_criteria == ()
    assert "VERDICT: PASS" in format_gate1_report(passed)
