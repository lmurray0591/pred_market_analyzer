"""Unit tests for OnlineSelfReviewEngine, symmetric fast-change guard, and fill-cap risk rules."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.data.features import (
    BaselineForecast,
    DisagreementFeatureBuilder,
    FeatureSnapshot,
    LiveSensorReading,
)
from src.execution.risk import RiskManager
from src.execution.self_review import (
    OnlineSelfReviewEngine,
    classify_weather_regime,
    is_fast_change_blocked,
)
from src.schemas import EdgeSignal, OrderFill, OrderSide, OrderStatus, RiskLimits


def test_symmetric_fast_change_guard() -> None:
    assert classify_weather_regime(2.0) == "warming_fast"
    assert classify_weather_regime(-2.0) == "cooling_fast"
    assert classify_weather_regime(0.5) == "steady"

    assert is_fast_change_blocked("warming_fast", OrderSide.SELL_YES)
    assert not is_fast_change_blocked("warming_fast", OrderSide.BUY_YES)
    assert is_fast_change_blocked("cooling_fast", OrderSide.BUY_YES)
    assert not is_fast_change_blocked("cooling_fast", OrderSide.SELL_YES)
    assert not is_fast_change_blocked("steady", OrderSide.BUY_YES)
    assert not is_fast_change_blocked("steady", OrderSide.SELL_YES)


def test_self_review_auto_pauses_losing_slice_and_spares_small_slice(tmp_path: Path) -> None:
    log_path = tmp_path / "live_trades.jsonl"
    rows = []
    # 6 losing trades on KORD sell_yes steady -> should auto-pause
    for i in range(6):
        rows.append(
            {
                "event_id": f"EV-KORD-{i}",
                "station_id": "KORD",
                "side": "sell_yes",
                "regime": "steady",
                "settled_result": "yes",
                "won": False,
                "realized_pnl_usd": -2.0,
            }
        )
    # Only 2 losing trades on KNYC buy_yes steady -> should NOT pause (below min_trades_to_pause)
    for i in range(2):
        rows.append(
            {
                "event_id": f"EV-KNYC-{i}",
                "station_id": "KNYC",
                "side": "buy_yes",
                "regime": "steady",
                "settled_result": "no",
                "won": False,
                "realized_pnl_usd": -1.5,
            }
        )
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    engine = OnlineSelfReviewEngine(min_trades_to_pause=5, max_slice_loss_usd=6.0)
    engine.refresh(log_path)

    kord_blocked = engine.blocked_sides_for("KORD", "steady")
    assert OrderSide.SELL_YES in kord_blocked
    assert OrderSide.BUY_YES not in kord_blocked

    knyc_blocked = engine.blocked_sides_for("KNYC", "steady")
    assert OrderSide.BUY_YES not in knyc_blocked


def test_max_fills_per_rung_prevents_stacking() -> None:
    rm = RiskManager(
        limits=RiskLimits(max_lots_per_trade=8, max_lots_per_rung=20, max_fills_per_rung=1)
    )
    now = datetime.now(UTC)
    sig = EdgeSignal(
        event_id="EV-1",
        market_id="MKT-1",
        threshold=70.0,
        side=OrderSide.BUY_YES,
        model_prob=0.70,
        executable_price=0.50,
        fee_per_contract=0.01,
        gross_edge=0.20,
        net_edge=0.19,
        available_size=10,
        timestamp=now,
    )
    res1 = rm.check_and_size(sig, now=now)
    assert res1.approved

    rm.record_fill(
        OrderFill(
            order_id="o1",
            client_order_id="c1",
            event_id="EV-1",
            market_id="MKT-1",
            threshold=70.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.DRY_RUN_FILLED,
            filled_quantity=4,
            average_price=0.50,
            fee_usd=0.04,
            is_dry_run=True,
        )
    )
    res2 = rm.check_and_size(sig, now=now)
    assert not res2.approved
    assert res2.reason is not None and "fill cap" in res2.reason.lower()


def test_data_age_features_present() -> None:
    now = datetime(2026, 12, 10, 15, 30, tzinfo=UTC)
    snap = FeatureSnapshot(
        event_id="EV-AGE",
        station_id="KNYC",
        target_time=now + timedelta(minutes=30),
        baseline=BaselineForecast(
            issued_at=now,
            current_value_forecast=45.0,
            target_value_forecast=48.0,
        ),
        live=LiveSensorReading(
            station_id="KNYC",
            observed_at=now - timedelta(minutes=25),
            actual_value=45.5,
            recent_values=[43.0, 44.0],
        ),
    )
    builder = DisagreementFeatureBuilder()
    feat = builder.to_feature_dict(snap)
    assert feat["obs_age_minutes"] == 25.0
    assert feat["minutes_to_settlement"] == 30.0
