"""Unit tests for fractional-Kelly sizing and point-in-time live forecast archiving."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from src.data.archive import append_live_forecast_archive
from src.data.features import BaselineForecast, FeatureSnapshot, LiveSensorReading
from src.execution.risk import RiskManager
from src.models.base import survival_to_pmf
from src.schemas import EdgeSignal, ForecastDistribution, OrderSide, RiskLimits


def test_fractional_kelly_scales_lots_by_edge_and_bankroll() -> None:
    now = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)
    limits = RiskLimits(
        max_lots_per_trade=20,
        max_lots_per_rung=20,
        max_lots_per_event=40,
        max_notional_per_event_usd=100.0,
        min_net_edge=0.10,
        kelly_fraction=0.25,
        bankroll_usd=50.0,
    )
    rm = RiskManager(limits=limits)

    thin_sig = EdgeSignal(
        event_id="EV1",
        market_id="M1",
        threshold=50.0,
        side=OrderSide.BUY_YES,
        model_prob=0.64,
        executable_price=0.50,
        fee_per_contract=0.02,
        gross_edge=0.14,
        net_edge=0.12,
        available_size=20,
        timestamp=now,
    )
    # unit_risk=0.52; full_kelly = 0.12/0.48 = 0.25; quarter-kelly = 0.0625 * $50 = $3.125 -> 6 lots
    res_thin = rm.check_and_size(thin_sig, market_open_time=now - timedelta(seconds=10), now=now)
    assert res_thin.approved and res_thin.approved_quantity == 6

    strong_sig = thin_sig.model_copy(
        update={"market_id": "M2", "model_prob": 0.80, "gross_edge": 0.30, "net_edge": 0.28}
    )
    # full_kelly = 0.28/0.48 = 0.5833; quarter-kelly = $7.29 -> 14 lots
    res_strong = rm.check_and_size(
        strong_sig, market_open_time=now - timedelta(seconds=10), now=now
    )
    assert res_strong.approved and res_strong.approved_quantity == 14


def test_append_live_forecast_archive_writes_jsonl(tmp_path: Path) -> None:
    archive_path = tmp_path / "live_feature_archive.jsonl"
    now = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)
    snap = FeatureSnapshot(
        event_id="EV-ARCH",
        station_id="KLAX",
        target_time=now + timedelta(hours=1),
        baseline=BaselineForecast(
            current_value_forecast=68.0,
            target_value_forecast=69.5,
            forecast_std=1.0,
        ),
        live=LiveSensorReading(station_id="KLAX", observed_at=now, actual_value=68.4),
    )
    surv = np.array([0.85, 0.45])
    dist = ForecastDistribution(
        event_id="EV-ARCH",
        source="ensemble",
        reference_value=68.4,
        deltas=[0.6, 1.6],
        survival_probs=surv.tolist(),
        pmf_probs=survival_to_pmf(surv).tolist(),
    )
    append_live_forecast_archive(
        archive_path,
        event_id="EV-ARCH",
        station_id="KLAX",
        snapshot=snap,
        nbm_mean=69.2,
        nbm_std=1.4,
        distribution=dist,
    )

    lines = archive_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["event_id"] == "EV-ARCH"
    assert row["station_id"] == "KLAX"
    assert row["nbm_mean"] == 69.2
    assert row["distribution"]["reference_value"] == 68.4
