"""Unit tests for OnlineSelfReviewEngine, symmetric fast-change guard, fill caps, and archive."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.data.archive import append_live_forecast_archive, load_settled_archive_samples
from src.data.features import BaselineForecast, FeatureSnapshot, LiveSensorReading
from src.execution.risk import RiskManager
from src.execution.self_review import (
    OnlineSelfReviewEngine,
    classify_weather_regime,
    is_fast_change_blocked,
)
from src.schemas import (
    EdgeSignal,
    ForecastDistribution,
    OrderFill,
    OrderSide,
    OrderStatus,
    RiskLimits,
)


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


def test_self_review_auto_pauses_losing_slice_and_isolates_legacy_rows(tmp_path: Path) -> None:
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
    # 6 legacy pre-regime losing trades on KNYC sell_yes -> bucketed under 'legacy', NOT 'steady'
    for i in range(6):
        rows.append(
            {
                "event_id": f"EV-KNYC-OLD-{i}",
                "station_id": "KNYC",
                "side": "sell_yes",
                "settled_result": "yes",
                "won": False,
                "realized_pnl_usd": -2.0,
            }
        )
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    engine = OnlineSelfReviewEngine(min_trades_to_pause=5, max_slice_loss_usd=6.0)
    engine.refresh(log_path)

    kord_blocked = engine.blocked_sides_for("KORD", "steady")
    assert OrderSide.SELL_YES in kord_blocked
    assert OrderSide.BUY_YES not in kord_blocked

    # Legacy losses must NOT poison the new 'steady' slice for KNYC
    knyc_blocked = engine.blocked_sides_for("KNYC", "steady")
    assert OrderSide.SELL_YES not in knyc_blocked


def test_self_review_deduplicates_archive_rows_for_bias(tmp_path: Path) -> None:
    log_path = tmp_path / "live_trades.jsonl"
    arch_path = tmp_path / "live_feature_archive.jsonl"
    log_path.write_text(
        json.dumps(
            {
                "event_id": "EV-1",
                "station_id": "KNYC",
                "side": "sell_yes",
                "regime": "steady",
                "settled_result": "yes",
                "won": False,
                "expiration_value": 52.0,
                "realized_pnl_usd": -2.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Write 10 duplicate archive snapshots for the same EV-1 with +2.0°F error
    arch_row = {
        "event_id": "EV-1",
        "station_id": "KNYC",
        "nbm_mean": 50.0,
        "feature_snapshot": {
            "baseline": {"current_value_forecast": 49.5, "target_value_forecast": 50.0},
            "live": {"actual_value": 49.5, "recent_values": [49.0]},
        },
    }
    arch_path.write_text(
        "\n".join(json.dumps(arch_row) for _ in range(10)) + "\n", encoding="utf-8"
    )

    engine = OnlineSelfReviewEngine(bias_prior_n=4.0)
    engine.refresh(log_path, arch_path)
    # 1 deduplicated event with err=+2.0 and prior_n=4 -> 2.0 / (1 + 4) = +0.40°F
    assert engine.bias_shift_f("KNYC", "steady") == 0.4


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
    assert rm.check_and_size(sig, now=now).approved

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


def test_load_settled_archive_samples_joins_outcomes(tmp_path: Path) -> None:
    arch_path = tmp_path / "live_feature_archive.jsonl"
    target = datetime(2026, 12, 10, 16, 0, tzinfo=UTC)
    snap = FeatureSnapshot(
        event_id="KXTEMPNYCHS-26DEC1016",
        station_id="KNYC",
        target_time=target,
        baseline=BaselineForecast(
            issued_at=target - timedelta(minutes=30),
            current_value_forecast=45.0,
            target_value_forecast=47.0,
        ),
        live=LiveSensorReading(
            station_id="KNYC",
            observed_at=target - timedelta(minutes=40),
            actual_value=45.5,
            recent_values=[44.0, 44.5],
        ),
    )
    dist = ForecastDistribution(
        event_id=snap.event_id,
        source="test",
        reference_value=45.5,
        deltas=[-1.0, 0.0, 1.0],
        survival_probs=[0.8, 0.5, 0.2],
        pmf_probs=[0.2, 0.3, 0.3, 0.2],
    )
    append_live_forecast_archive(
        arch_path,
        event_id=snap.event_id,
        station_id="KNYC",
        snapshot=snap,
        nbm_mean=47.0,
        nbm_std=1.2,
        distribution=dist,
    )
    snaps, deltas, nbms = load_settled_archive_samples(
        arch_path, station_id="KNYC", settled_by_hour={target: 48.0}
    )
    assert len(snaps) == 1
    assert deltas == [2.5]
    assert nbms == [47.0]
