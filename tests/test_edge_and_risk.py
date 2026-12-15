"""Unit tests for executable bid/ask edge calculation, exchange fees, risk limits, and adapter payloads."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from src.execution.adapter import KalshiAdapter, PolymarketAdapter
from src.execution.edge import EdgeCalculator, FlatFeeModel, KalshiFeeModel, PolymarketFeeModel
from src.execution.risk import RiskManager
from src.schemas import (
    EdgeSignal,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderFill,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    RiskLimits,
)


def test_edge_calculator_uses_executable_ask_and_bid_never_midpoint() -> None:
    """Midpoint illusion test: 12% edge vs midpoint must NOT trigger when ask edge is < 10%."""
    calc = EdgeCalculator(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(min_net_edge=0.10, max_spread=0.20),
    )
    # Wide book: bid=0.40, ask=0.52 -> midpoint=0.46.
    # Model prob = 0.58 => mid edge = +0.12, BUT executable ask net edge = 0.58 - 0.52 - 0.01 = +0.05!
    snap = OrderbookSnapshot(
        market_id="KXTEMP-LAX-72",
        event_id="KXTEMP-LAX-08",
        threshold=72.0,
        bids=[OrderbookLevel(price=0.40, size=100)],
        asks=[OrderbookLevel(price=0.52, size=100)],
    )
    assert snap.midpoint == pytest.approx(0.46)
    assert calc.evaluate_rung(snap, model_prob=0.58) is None

    # Now model prob = 0.63 => executable ask net edge = 0.63 - 0.52 - 0.01 = +0.10 -> triggers BUY_YES!
    sig_long = calc.evaluate_rung(snap, model_prob=0.63)
    assert sig_long is not None
    assert sig_long.side == OrderSide.BUY_YES
    assert sig_long.executable_price == pytest.approx(0.52)
    assert sig_long.net_edge == pytest.approx(0.10)

    # Short side: model prob = 0.28 vs best bid 0.40 => net edge = 0.40 - 0.28 - 0.01 = +0.11 -> triggers SELL_YES!
    sig_short = calc.evaluate_rung(snap, model_prob=0.28)
    assert sig_short is not None
    assert sig_short.side == OrderSide.SELL_YES
    assert sig_short.executable_price == pytest.approx(0.40)
    assert sig_short.net_edge == pytest.approx(0.11)
    assert sig_short.contract_cost_usd == pytest.approx(0.60)  # NO cost = 1 - 0.40


def test_edge_calculator_rejects_crossed_book_and_wide_spread() -> None:
    calc = EdgeCalculator(
        fee_model=KalshiFeeModel(),
        risk_limits=RiskLimits(min_net_edge=0.10, max_spread=0.15),
    )
    crossed = OrderbookSnapshot(
        market_id="M1",
        event_id="E1",
        threshold=72.0,
        bids=[OrderbookLevel(price=0.55, size=50)],
        asks=[OrderbookLevel(price=0.50, size=50)],
    )
    assert calc.evaluate_rung(crossed, model_prob=0.90) is None

    too_wide = OrderbookSnapshot(
        market_id="M1",
        event_id="E1",
        threshold=72.0,
        bids=[OrderbookLevel(price=0.30, size=50)],
        asks=[OrderbookLevel(price=0.60, size=50)],
    )
    assert calc.evaluate_rung(too_wide, model_prob=0.95) is None


def test_kalshi_and_polymarket_fee_models() -> None:
    kalshi = KalshiFeeModel(taker_multiplier=0.07, round_up_to_cent=True)
    # Peaks at 0.50: 0.07 * 0.25 = 0.0175/contract -> for 100 contracts = $1.75
    assert kalshi.fee_per_contract(0.50, OrderSide.BUY_YES) == pytest.approx(0.0175)
    assert kalshi.fee_per_contract(0.50, OrderSide.SELL_YES) == pytest.approx(0.0175)
    assert kalshi.total_fee_usd(0.50, 100, OrderSide.BUY_YES) == pytest.approx(1.75)
    # Symmetric at p=0.20 and p=0.80
    assert kalshi.fee_per_contract(0.20, OrderSide.BUY_YES) == pytest.approx(
        kalshi.fee_per_contract(0.80, OrderSide.SELL_YES)
    )
    # Penny ceiling on 1 contract at 0.50: ceil(1.75 cents) = $0.02
    assert kalshi.total_fee_usd(0.50, 1, OrderSide.BUY_YES) == pytest.approx(0.02)

    poly = PolymarketFeeModel(taker_fee_bps=50.0)  # 0.5%
    assert poly.fee_per_contract(0.40, OrderSide.BUY_YES) == pytest.approx(0.002)
    assert poly.fee_per_contract(0.40, OrderSide.SELL_YES) == pytest.approx(0.003)


def test_risk_manager_caps_window_and_daily_kill_switch() -> None:
    open_time = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    limits = RiskLimits(
        max_lots_per_trade=50,
        max_lots_per_rung=75,
        max_lots_per_event=150,
        max_notional_per_event_usd=200.0,
        daily_max_loss_usd=100.0,
        min_net_edge=0.10,
        snipe_window_seconds=900.0,
        max_quote_age_seconds=5.0,
    )
    rm = RiskManager(limits=limits)

    sig = EdgeSignal(
        event_id="EV1",
        market_id="M1",
        threshold=72.0,
        side=OrderSide.BUY_YES,
        model_prob=0.70,
        executable_price=0.50,
        fee_per_contract=0.0175,
        gross_edge=0.20,
        net_edge=0.1825,
        available_size=100,
        timestamp=open_time + timedelta(seconds=2),
    )

    # First trade capped to max_lots_per_trade=50
    res1 = rm.check_and_size(sig, market_open_time=open_time, now=open_time + timedelta(seconds=2))
    assert res1.approved and res1.approved_quantity == 50

    rm.record_fill(
        OrderFill(
            order_id="o1",
            client_order_id="c1",
            event_id="EV1",
            market_id="M1",
            threshold=72.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.DRY_RUN_FILLED,
            filled_quantity=50,
            average_price=0.50,
            fee_usd=0.88,
        )
    )
    # Second trade on same rung capped by remaining_rung = 75 - 50 = 25
    res2 = rm.check_and_size(sig, market_open_time=open_time, now=open_time + timedelta(seconds=3))
    assert res2.approved and res2.approved_quantity == 25

    # Stale quote rejected
    res_stale = rm.check_and_size(sig, market_open_time=open_time, now=open_time + timedelta(seconds=10))
    assert not res_stale.approved and "Stale" in (res_stale.reason or "")

    # Outside opening snipe window rejected
    late_sig = sig.model_copy(update={"timestamp": open_time + timedelta(seconds=905)})
    res_late = rm.check_and_size(
        late_sig, market_open_time=open_time, now=open_time + timedelta(seconds=905)
    )
    assert not res_late.approved and "snipe window" in (res_late.reason or "")

    # Trip daily max-loss kill switch
    tripped = rm.record_realized_pnl(-105.0, trade_date=date(2026, 8, 9))
    assert tripped and rm.kill_switch_triggered
    res_killed = rm.check_and_size(sig, market_open_time=open_time, now=open_time + timedelta(seconds=3))
    assert not res_killed.approved and "Daily max loss" in (res_killed.reason or "")

    # Next calendar day automatically resets daily loss & kill switch
    next_day_open = open_time + timedelta(days=1)
    next_day_sig = sig.model_copy(update={"event_id": "EV2", "timestamp": next_day_open + timedelta(seconds=1)})
    res_next = rm.check_and_size(
        next_day_sig, market_open_time=next_day_open, now=next_day_open + timedelta(seconds=1)
    )
    assert res_next.approved and not rm.kill_switch_triggered


@pytest.mark.asyncio
async def test_kalshi_and_polymarket_stub_payloads_and_dry_run_default() -> None:
    kalshi = KalshiAdapter()
    assert kalshi.dry_run is True

    buy_order = OrderRequest(
        client_order_id="cid-1",
        event_id="KXTEMP-LAX-08",
        market_id="KXTEMP-LAX-08-T72",
        threshold=72.0,
        side=OrderSide.BUY_YES,
        limit_price=0.44,
        quantity=25,
        order_type=OrderType.IOC,
        expected_net_edge=0.14,
        model_prob=0.60,
    )
    payload_yes = KalshiAdapter.build_kalshi_order_payload(buy_order)
    assert payload_yes["side"] == "bid"
    assert payload_yes["price"] == "0.4400"
    assert payload_yes["count"] == "25.00"
    assert payload_yes["time_in_force"] == "immediate_or_cancel"

    short_order = buy_order.model_copy(update={"side": OrderSide.SELL_YES, "limit_price": 0.56})
    payload_no = KalshiAdapter.build_kalshi_order_payload(short_order)
    assert payload_no["side"] == "ask"
    assert payload_no["price"] == "0.5600"

    # Kalshi NO bids map to YES asks at (100 - p_no) / 100
    snap = KalshiAdapter.parse_kalshi_orderbook_message(
        {"market_ticker": "KXTEMP-LAX-08-T72", "yes": [[42, 50], [44, 100]], "no": [[52, 80]]},
        event_id="KXTEMP-LAX-08",
        threshold=72.0,
    )
    assert snap.best_bid == pytest.approx(0.44)
    assert snap.best_ask == pytest.approx(0.48)  # 100 - 52 = 48c

    dry_fill = await kalshi.submit_order(buy_order)
    assert dry_fill.is_dry_run is True
    assert dry_fill.status == OrderStatus.DRY_RUN_FILLED

    poly = PolymarketAdapter()
    assert poly.dry_run is True
    clob_args = PolymarketAdapter.build_clob_order_args(buy_order)
    assert clob_args["side"] == "BUY"
    assert clob_args["price"] == pytest.approx(0.44)
    poly_snap = PolymarketAdapter.parse_clob_book_message(
        {
            "asset_id": "0xTOKEN72",
            "bids": [{"price": "0.43", "size": "120.5"}],
            "asks": [{"price": "0.46", "size": "95.0"}],
        },
        event_id="EV-POLY",
        threshold=72.0,
    )
    assert poly_snap.best_bid == pytest.approx(0.43)
    assert poly_snap.best_ask == pytest.approx(0.46)
    poly_fill = await poly.submit_order(buy_order)
    assert poly_fill.is_dry_run is True


def test_credentials_redact_secrets_in_repr() -> None:
    from pydantic import SecretStr

    from src.execution.adapter import KalshiCredentials, PolymarketCredentials

    k_creds = KalshiCredentials(
        api_key_id="kid-123",
        private_key_pem=SecretStr("SUPER_SECRET_PEM_MATERIAL"),
    )
    assert k_creds.is_configured is True
    assert "SUPER_SECRET_PEM_MATERIAL" not in repr(k_creds)
    assert "SUPER_SECRET_PEM_MATERIAL" not in str(k_creds)

    p_creds = PolymarketCredentials(
        api_key="pk-123",
        api_secret=SecretStr("POLY_SECRET_XYZ"),
        api_passphrase=SecretStr("POLY_PASS_XYZ"),
        private_key=SecretStr("0xPRIVATEKEYHEX"),
    )
    assert p_creds.is_configured is True
    for raw in ("POLY_SECRET_XYZ", "POLY_PASS_XYZ", "0xPRIVATEKEYHEX"):
        assert raw not in repr(p_creds)
        assert raw not in str(p_creds)

