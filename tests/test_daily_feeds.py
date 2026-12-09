"""Unit tests for daily high/low temperature feeds, lock-in math, and bucket probabilities."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from src.data.daily_feeds import (
    ObservedDayExtremes,
    build_daily_forecast_distribution,
    build_daily_forecast_snapshot,
    compute_bucket_probability,
    is_daily_series,
    lst_day_utc_bounds,
    parse_daily_event_date,
    resolve_daily_station,
)
from src.schemas import MarketRung


def _sample_daily_rungs(event_id: str = "KXHIGHNY-26DEC10") -> list[MarketRung]:
    return [
        MarketRung(
            market_id=f"{event_id}-T49",
            event_id=event_id,
            threshold=49.0,
            strike_type="less",
            cap_threshold=49.0,
        ),
        MarketRung(
            market_id=f"{event_id}-B49.5",
            event_id=event_id,
            threshold=49.0,
            strike_type="between",
            cap_threshold=50.0,
        ),
        MarketRung(
            market_id=f"{event_id}-B51.5",
            event_id=event_id,
            threshold=51.0,
            strike_type="between",
            cap_threshold=52.0,
        ),
        MarketRung(
            market_id=f"{event_id}-B53.5",
            event_id=event_id,
            threshold=53.0,
            strike_type="between",
            cap_threshold=54.0,
        ),
        MarketRung(
            market_id=f"{event_id}-B55.5",
            event_id=event_id,
            threshold=55.0,
            strike_type="between",
            cap_threshold=56.0,
        ),
        MarketRung(
            market_id=f"{event_id}-T56",
            event_id=event_id,
            threshold=56.0,
            strike_type="greater",
            cap_threshold=None,
        ),
    ]


def test_daily_station_registry_and_detection() -> None:
    assert is_daily_series("KXHIGHNY")
    assert is_daily_series("kxhighchi")
    assert is_daily_series("KXLOWTNYC")
    assert not is_daily_series("KXTEMPLAXHS")
    assert not is_daily_series("KLAX")

    ny = resolve_daily_station("KXHIGHNY")
    assert ny.station_id == "KNYC"
    assert ny.metric == "high"
    assert ny.std_utc_offset_hours == -5

    chi = resolve_daily_station("KXHIGHCHI")
    assert chi.station_id == "KMDW"

    low_ny = resolve_daily_station("KXLOWTNYC")
    assert low_ny.station_id == "KNYC"
    assert low_ny.metric == "low"


def test_parse_daily_event_date_and_lst_bounds() -> None:
    d = parse_daily_event_date("KXHIGHNY-26DEC10")
    assert d == date(2026, 12, 10)
    assert parse_daily_event_date("INVALID") is None

    start_utc, end_utc = lst_day_utc_bounds(date(2026, 12, 10), -5)
    assert start_utc == datetime(2026, 12, 10, 5, 0, tzinfo=UTC)
    assert end_utc == datetime(2026, 12, 11, 5, 0, tzinfo=UTC)


def test_bucket_probabilities_sum_to_one() -> None:
    rungs = _sample_daily_rungs()
    probs = [
        compute_bucket_probability(
            rung=r,
            metric="high",
            observed_extreme_f=None,
            remaining_mean_f=52.0,
            remaining_sigma_f=2.0,
        )
        for r in rungs
    ]
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    # 51-52° should be the highest-probability bucket when mean is 52.0°F
    assert probs[2] > probs[0]
    assert probs[2] > probs[5]


def test_observed_high_lock_in_zeroes_lower_buckets() -> None:
    rungs = _sample_daily_rungs()
    # Station already hit 55.2°F today -> final high MUST be >= 55°F
    probs = [
        compute_bucket_probability(
            rung=r,
            metric="high",
            observed_extreme_f=55.2,
            remaining_mean_f=54.0,
            remaining_sigma_f=1.0,
        )
        for r in rungs
    ]
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    # <49, 49-50, 51-52, 53-54 are all strictly below 55.2°F -> probability 0.0
    assert probs[0] == 0.0
    assert probs[1] == 0.0
    assert probs[2] == 0.0
    assert probs[3] == 0.0
    # 55-56° and >56° absorb all 100% probability mass
    assert probs[4] + probs[5] == pytest.approx(1.0, abs=1e-6)


def test_observed_low_lock_in_zeroes_higher_buckets() -> None:
    rungs = _sample_daily_rungs("KXLOWTNYC-26DEC10")
    # Station already dropped to 48.0°F -> final low MUST be <= 48°F (<49°)
    probs = [
        compute_bucket_probability(
            rung=r,
            metric="low",
            observed_extreme_f=48.0,
            remaining_mean_f=50.0,
            remaining_sigma_f=1.0,
        )
        for r in rungs
    ]
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    assert probs[0] == pytest.approx(1.0, abs=1e-6)
    assert all(p == 0.0 for p in probs[1:])


def test_build_daily_forecast_distribution_populates_market_probs() -> None:
    station = resolve_daily_station("KXHIGHNY")
    rungs = _sample_daily_rungs()
    obs = ObservedDayExtremes(
        station_id="KNYC",
        target_date=date(2026, 12, 10),
        observed_max_f=50.0,
        observed_min_f=42.0,
        n_obs=10,
        latest_obs_utc=datetime(2026, 12, 10, 16, 0, tzinfo=UTC),
    )
    snap = build_daily_forecast_snapshot(
        station=station,
        target_date=date(2026, 12, 10),
        observed=obs,
        model_extremes_f={"best_match": 53.0, "gfs_seamless": 52.0, "ecmwf_ifs025": 54.0},
        hours_remaining=10.0,
    )
    dist = build_daily_forecast_distribution("KXHIGHNY-26DEC10", rungs, snap)
    assert len(dist.market_probs) == len(rungs)
    assert sum(dist.market_probs.values()) == pytest.approx(1.0, abs=1e-6)
    assert dist.market_probs["KXHIGHNY-26DEC10-T49"] == 0.0
