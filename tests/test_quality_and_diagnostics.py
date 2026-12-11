"""Unit tests for data-quality gates, JSONL shadow logger, recency weighting, and PIT/ECE."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.data.features import BaselineForecast, FeatureSnapshot, LiveSensorReading
from src.data.feeds import SyntheticWeatherGenerator
from src.data.historical import HistoricalDatasetBuilder
from src.data.live_feeds import resolve_station
from src.data.quality import ShadowAuditLogger, validate_feature_snapshot
from src.execution.edge import EdgeCalculator, FlatFeeModel
from src.models.benchmark_feed import GaussianBenchmarkAdapter
from src.models.ensemble import randomized_pit_diagnostics, reliability_curve
from src.models.persistence import compute_recency_weights, train_station_bundle
from src.schemas import OrderbookLevel, OrderbookSnapshot, RiskLimits


def test_data_quality_gate_catches_stale_metar_jumps_and_causality_violations() -> None:
    now = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    good_snap = FeatureSnapshot(
        event_id="EV-OK",
        station_id="KLAX",
        target_time=now + timedelta(hours=1),
        baseline=BaselineForecast(
            issued_at=now - timedelta(minutes=10),
            current_value_forecast=71.0,
            target_value_forecast=73.0,
        ),
        live=LiveSensorReading(
            station_id="KLAX",
            observed_at=now - timedelta(minutes=7),
            actual_value=71.5,
            recent_values=[69.0, 70.2],
        ),
    )
    res_ok = validate_feature_snapshot(good_snap, now=now)
    assert res_ok.passed is True
    assert res_ok.issues == []

    # Stale METAR (90 min old), implausible 25°F jump, extreme disagreement, and future issued_at
    bad_snap = FeatureSnapshot(
        event_id="EV-BAD",
        station_id="KLAX",
        target_time=now + timedelta(hours=1),
        baseline=BaselineForecast(
            issued_at=now + timedelta(hours=2),
            current_value_forecast=70.0,
            target_value_forecast=72.0,
        ),
        live=LiveSensorReading(
            station_id="KLAX",
            observed_at=now - timedelta(minutes=90),
            actual_value=95.0,
            recent_values=[69.0, 70.0],
        ),
    )
    res_bad = validate_feature_snapshot(bad_snap, now=now)
    assert res_bad.passed is False
    joined = " | ".join(res_bad.issues)
    assert "Stale METAR" in joined
    assert "Implausible temperature jump" in joined
    assert "Extreme live-vs-HRRR" in joined
    assert "issued_at" in joined


def test_shadow_audit_logger_writes_structured_jsonl(tmp_path: Path) -> None:
    now = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    snap = FeatureSnapshot(
        event_id="KXTEMPLAXHS-26AUG0916",
        station_id="KLAX",
        target_time=now + timedelta(hours=1),
        baseline=BaselineForecast(
            issued_at=now - timedelta(minutes=5),
            current_value_forecast=71.0,
            target_value_forecast=73.0,
        ),
        live=LiveSensorReading(
            station_id="KLAX",
            observed_at=now - timedelta(minutes=5),
            actual_value=71.5,
            recent_values=[70.5],
        ),
    )
    dist = GaussianBenchmarkAdapter(mean=73.0, std=1.0).to_distribution(
        event_id=snap.event_id,
        reference_value=71.5,
        deltas=[0.5, 1.5, 2.5],
    )
    books = [
        OrderbookSnapshot(
            market_id=f"{snap.event_id}-T73",
            event_id=snap.event_id,
            threshold=73.0,
            timestamp=now,
            bids=[OrderbookLevel(price=0.36, size=40)],
            asks=[OrderbookLevel(price=0.40, size=50)],
        )
    ]
    calc = EdgeCalculator(fee_model=FlatFeeModel(0.01), risk_limits=RiskLimits(min_net_edge=0.10))
    signals = calc.evaluate_event({"T73": books[0]}, dist)
    quality = validate_feature_snapshot(snap, now=now)

    log_file = tmp_path / "shadow.jsonl"
    logger = ShadowAuditLogger(log_file)
    logger.log_event_snapshot(
        snapshot=snap,
        distribution=dist,
        orderbooks=books,
        signals=signals,
        mode_label="LIVE NOAA",
        quality_result=quality,
    )

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["event_id"] == snap.event_id
    assert parsed["data_quality"]["passed"] is True
    assert len(parsed["rungs"]) == 1
    assert parsed["rungs"][0]["best_ask"] == pytest.approx(0.40)
    assert parsed["rungs"][0]["signal_side"] == "buy_yes"


def test_recency_weights_and_pit_reliability_diagnostics() -> None:
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=365)
    weights = compute_recency_weights([t0, t1], half_life_days=365.0)
    assert np.mean(weights) == pytest.approx(1.0)
    # 1 year newer sample should have exactly 2x the weight of 1 year older sample
    assert weights[1] / weights[0] == pytest.approx(2.0, abs=1e-6)

    # Reliability ECE & randomized PIT on a well-calibrated synthetic discrete distribution
    rng = np.random.default_rng(77)
    deltas = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    pmf = np.array([0.05, 0.15, 0.25, 0.25, 0.20, 0.10])
    support = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
    y = rng.choice(support, size=3000, p=pmf)
    pmf_mat = np.tile(pmf, (len(y), 1))
    surv_mat = np.cumsum(pmf_mat[:, ::-1], axis=1)[:, ::-1][:, 1:]

    rel = reliability_curve(surv_mat, deltas, y, n_bins=10)
    assert float(rel["ece"]) < 0.02

    pit = randomized_pit_diagnostics(pmf_mat, deltas, y, n_bins=10, seed=42)
    assert pit["status"] == "well_calibrated"
    assert abs(float(pit["pit_mean"]) - 0.5) < 0.03

    # Shifted/biased outcomes trigger 'biased' PIT status
    pit_biased = randomized_pit_diagnostics(pmf_mat, deltas, y + 2.0, n_bins=10, seed=42)
    assert pit_biased["status"] == "biased"

    # End-to-end train_station_bundle populates recency + PIT + ECE + BSS diagnostics
    ds = SyntheticWeatherGenerator(station_id="KLAX", seed=21).generate(n_events=120)
    bundle = train_station_bundle(
        station_id="KLAX",
        snapshots=ds.snapshots,
        realized_deltas=ds.realized_deltas,
        benchmark_means=ds.benchmark_means,
        benchmark_stds=ds.benchmark_stds,
        xgb_params={"n_estimators": 15, "max_depth": 3},
        mlp_epochs=10,
        mlp_patience=3,
        calibration_splits=3,
        walk_forward_splits=2,
        recency_half_life_days=365.0,
    )
    assert "oof_ece" in bundle.metadata
    assert "oof_pit" in bundle.metadata
    assert "oof_bss_vs_nbm" in bundle.metadata
    assert "oof_regime_metrics" in bundle.metadata


def test_historical_align_enforces_strict_settlement_window_and_causality() -> None:
    station = resolve_station("KLAX")
    h1 = datetime(2026, 8, 9, 14, 0, tzinfo=UTC)
    h2 = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    h3 = datetime(2026, 8, 9, 16, 0, tzinfo=UTC)

    obs = {
        h1: LiveSensorReading(
            station_id="KLAX", observed_at=h1 - timedelta(minutes=7), actual_value=70.0
        ),
        # Off-hour SPECI 25 minutes away from h2 -> violates 15-min strict settlement window!
        h2: LiveSensorReading(
            station_id="KLAX", observed_at=h2 - timedelta(minutes=25), actual_value=71.0
        ),
        h3: LiveSensorReading(
            station_id="KLAX", observed_at=h3 - timedelta(minutes=7), actual_value=72.0
        ),
    }
    cov = {"cloud_cover": 0.2, "dewpoint": 60.0, "wind_speed": 8.0, "wind_u": 5.0, "wind_v": 0.0}
    hrrr = {h1: (70.0, cov), h2: (71.0, cov), h3: (72.0, cov)}
    nbm = {h1: 70.0, h2: 71.0, h3: 72.0}

    builder = HistoricalDatasetBuilder(strict_settlement_window_minutes=15.0)
    ds = builder.align(station, obs, hrrr, nbm)
    # h2 settlement is rejected; h3 (using h2 as live obs) still precedes h3 and h3 is within 7m
    assert [s.target_time for s in ds.snapshots] == [h3]
