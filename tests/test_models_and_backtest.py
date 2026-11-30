"""Unit tests for feature engineering, METAR parsing, Ladder XGB/MLP models, and event-driven backtester."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from src.backtest.engine import (
    EventDrivenBacktester,
    HistoricalEventReplay,
    build_synthetic_opening_books,
)
from src.data.features import BaselineForecast, DisagreementFeatureBuilder, FeatureSnapshot, LiveSensorReading
from src.data.feeds import METARParser, SyntheticWeatherGenerator
from src.execution.edge import FlatFeeModel, KalshiFeeModel
from src.models.base import DEFAULT_DELTAS, survival_to_pmf
from src.models.benchmark_feed import GaussianBenchmarkAdapter
from src.models.ensemble import LogOddsEnsemble
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.schemas import (
    ForecastDistribution,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderSide,
    RiskLimits,
)


def test_metar_parser_extracts_high_precision_temp_cloud_and_wind() -> None:
    raw = "KLAX 091453Z 24012KT 10SM FEW015 21/16 A2992 RMK AO2 T02110161"
    reading = METARParser.parse_reading(raw, station_id="KLAX")
    # 21.1 C = 69.98 F; 16.1 C = 60.98 F
    assert reading.actual_value == pytest.approx(69.98, abs=0.02)
    assert reading.covariates["dewpoint"] == pytest.approx(60.98, abs=0.02)
    assert reading.covariates["wind_speed"] == pytest.approx(12.0)
    assert reading.covariates["cloud_cover"] == pytest.approx(0.25)


def test_disagreement_feature_builder_computes_live_minus_baseline() -> None:
    snap = FeatureSnapshot(
        event_id="EV1",
        station_id="KLAX",
        target_time=datetime(2026, 8, 9, 14, 0, tzinfo=UTC),
        baseline=BaselineForecast(
            current_value_forecast=69.5,
            target_value_forecast=71.0,
            forecast_std=1.1,
            covariates={"cloud_cover": 0.80, "dewpoint": 60.0, "wind_speed": 10.0, "solar_flux": 0.2},
        ),
        live=LiveSensorReading(
            station_id="KLAX",
            actual_value=71.0,
            recent_values=[68.0, 69.5],
            covariates={"cloud_cover": 0.10, "dewpoint": 59.0, "wind_speed": 8.0, "solar_flux": 0.9},
        ),
    )
    builder = DisagreementFeatureBuilder()
    feat = builder.to_feature_dict(snap)

    assert feat["disagreement_value"] == pytest.approx(1.5)  # 71.0 - 69.5
    assert feat["expected_delta_from_live"] == pytest.approx(0.0)  # 71.0 - 71.0
    assert feat["disagreement_cloud_cover"] == pytest.approx(-0.70)  # much sunnier than HRRR thinks!
    assert feat["lag_1_change"] == pytest.approx(1.5)
    assert feat["is_daytime"] == 1.0


def test_ladder_xgb_and_mlp_handle_extreme_tails_and_output_monotone_cdfs() -> None:
    gen = SyntheticWeatherGenerator(station_id="KLAX", seed=99)
    ds = gen.generate(n_events=180)
    builder = DisagreementFeatureBuilder()
    X = builder.transform_batch(ds.snapshots)
    y = ds.realized_deltas

    X_train, y_train = X[:120], y[:120]
    X_test = X[120:]

    # Include an extreme unreachable rung (+9) to test constant-class Laplace fallback
    deltas = (*DEFAULT_DELTAS, 9.0)
    xgb = LadderXGBModel(deltas=deltas, xgb_params={"n_estimators": 25, "max_depth": 3}).fit(
        X_train, y_train
    )
    mlp = LadderMLPModel(deltas=deltas, epochs=20, batch_size=32).fit(X_train, y_train)

    s_xgb = xgb.predict_survival(X_test)
    s_mlp = mlp.predict_survival(X_test)

    assert s_xgb.shape == (60, len(deltas))
    assert s_mlp.shape == (60, len(deltas))
    assert np.all((s_xgb >= 0.0) & (s_xgb <= 1.0))
    assert np.all((s_mlp >= 0.0) & (s_mlp <= 1.0))
    # Strict non-increasing monotonicity across every sample
    assert np.all(np.diff(s_xgb, axis=1) <= 1e-12)
    assert np.all(np.diff(s_mlp, axis=1) <= 1e-12)
    # Extreme tail rung +9 should have near-zero probability
    assert float(np.mean(s_xgb[:, -1])) < 0.05


def test_event_driven_backtester_exact_pnl_and_kill_switch() -> None:
    day1 = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    surv = np.array([0.90, 0.15])
    pmf = survival_to_pmf(surv)
    dist1 = ForecastDistribution(
        event_id="EV1",
        source="log_odds_ensemble",
        reference_value=70.0,
        deltas=[1.0, 2.0],
        survival_probs=surv.tolist(),
        pmf_probs=pmf.tolist(),
    )

    # Event 1:
    # - T71: model 0.90 vs ask 0.60 (depth 20) -> BUY_YES 20 @ 0.60, fee $0.01/ct ($0.20)
    #   Realized value = 71.0 => settled_yes=True => gross = (1.0 - 0.60)*20 = +$8.00, net = +$7.80
    # - T72: model 0.15 vs bid 0.50 (depth 10) -> SELL_YES 10 @ 0.50, fee $0.01/ct ($0.10)
    #   Realized value = 71.0 => settled_yes=False => gross = (0.50 - 0.0)*10 = +$5.00, net = +$4.90
    ev1 = HistoricalEventReplay(
        event_id="EV1",
        open_time=day1,
        settlement_time=day1 + timedelta(hours=1),
        realized_value=71.0,
        forecast=dist1,
        orderbook_snapshots=[
            OrderbookSnapshot(
                market_id="EV1-T71",
                event_id="EV1",
                threshold=71.0,
                timestamp=day1 + timedelta(seconds=1),
                bids=[OrderbookLevel(price=0.56, size=20)],
                asks=[OrderbookLevel(price=0.60, size=20)],
            ),
            OrderbookSnapshot(
                market_id="EV1-T72",
                event_id="EV1",
                threshold=72.0,
                timestamp=day1 + timedelta(seconds=1),
                bids=[OrderbookLevel(price=0.50, size=10)],
                asks=[OrderbookLevel(price=0.54, size=10)],
            ),
        ],
    )

    bt = EventDrivenBacktester(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(max_lots_per_trade=50, max_lots_per_rung=50, min_net_edge=0.10),
    )
    report = bt.run([ev1])

    assert report.total_trades == 2
    assert report.total_contracts == 30
    assert report.gross_pnl_usd == pytest.approx(13.0, abs=1e-6)
    assert report.total_fees_usd == pytest.approx(0.30, abs=1e-6)
    assert report.net_pnl_usd == pytest.approx(12.70, abs=1e-6)
    assert report.win_rate == pytest.approx(1.0)

    sides = {t.market_id: t.side for t in report.trades}
    assert sides["EV1-T71"] == OrderSide.BUY_YES
    assert sides["EV1-T72"] == OrderSide.SELL_YES


def test_event_driven_backtester_enforces_daily_max_loss_kill_switch() -> None:
    day1_h1 = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    day1_h2 = datetime(2026, 8, 9, 16, 0, tzinfo=UTC)
    day2_h1 = datetime(2026, 8, 10, 15, 0, tzinfo=UTC)

    surv = np.array([0.90])
    pmf = survival_to_pmf(surv)

    def _make_event(event_id: str, open_t: datetime, realized: float) -> HistoricalEventReplay:
        return HistoricalEventReplay(
            event_id=event_id,
            open_time=open_t,
            settlement_time=open_t + timedelta(hours=1),
            realized_value=realized,
            forecast=ForecastDistribution(
                event_id=event_id,
                source="log_odds_ensemble",
                reference_value=70.0,
                deltas=[1.0],
                survival_probs=surv.tolist(),
                pmf_probs=pmf.tolist(),
            ),
            orderbook_snapshots=[
                OrderbookSnapshot(
                    market_id=f"{event_id}-T71",
                    event_id=event_id,
                    threshold=71.0,
                    timestamp=open_t + timedelta(seconds=1),
                    bids=[OrderbookLevel(price=0.56, size=100)],
                    asks=[OrderbookLevel(price=0.60, size=100)],
                )
            ],
        )

    # Event 1 loses: buys 100 @ 0.60 + $1 fee = -$61 loss -> breaches daily_max_loss_usd=50!
    ev1 = _make_event("EV-D1-H1", day1_h1, realized=70.0)
    # Event 2 same day: MUST be skipped due to tripped kill switch!
    ev2 = _make_event("EV-D1-H2", day1_h2, realized=72.0)
    # Event 3 next day: kill switch resets and trade executes & wins!
    ev3 = _make_event("EV-D2-H1", day2_h1, realized=72.0)

    bt = EventDrivenBacktester(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(
            max_lots_per_trade=100,
            max_lots_per_rung=100,
            daily_max_loss_usd=50.0,
            min_net_edge=0.10,
        ),
    )
    report = bt.run([ev1, ev2, ev3])

    traded_events = [t.event_id for t in report.trades]
    assert traded_events == ["EV-D1-H1", "EV-D2-H1"]
    assert report.kill_switch_days == 1


def test_event_driven_backtester_end_to_end_synthetic_oos() -> None:
    gen = SyntheticWeatherGenerator(station_id="KLAX", seed=42)
    ds = gen.generate(n_events=240)
    builder = DisagreementFeatureBuilder()
    X = builder.transform_batch(ds.snapshots)
    y = ds.realized_deltas
    refs = [s.live.actual_value for s in ds.snapshots]

    split = 140
    xgb = LadderXGBModel(deltas=DEFAULT_DELTAS, xgb_params={"n_estimators": 40, "max_depth": 3}).fit(
        X[:split], y[:split]
    )
    mlp = LadderMLPModel(deltas=DEFAULT_DELTAS, epochs=25, batch_size=32).fit(X[:split], y[:split])
    ensemble = LogOddsEnsemble()

    replays: list[HistoricalEventReplay] = []
    for i, snap in enumerate(ds.snapshots[split:]):
        idx = split + i
        open_time = snap.target_time - timedelta(hours=1)
        d_l = xgb.predict_distribution(X[idx], event_id=snap.event_id, reference_value=refs[idx])
        d_n = mlp.predict_distribution(X[idx], event_id=snap.event_id, reference_value=refs[idx])
        d_b = GaussianBenchmarkAdapter(
            mean=float(ds.benchmark_means[idx]),
            std=float(ds.benchmark_stds[idx]),
        ).to_distribution(event_id=snap.event_id, reference_value=refs[idx], deltas=DEFAULT_DELTAS)
        blended = ensemble.blend_distributions({"ladder": d_l, "nn": d_n, "benchmark": d_b})
        books = build_synthetic_opening_books(
            event_id=snap.event_id,
            open_time=open_time,
            reference_value=refs[idx],
            deltas=list(DEFAULT_DELTAS),
            mm_mean=snap.baseline.target_value_forecast,
            mm_std=1.0,
            half_spread=0.02,
            lot_depth=50,
        )
        replays.append(
            HistoricalEventReplay(
                event_id=snap.event_id,
                open_time=open_time,
                settlement_time=snap.target_time,
                realized_value=float(ds.realized_values[idx]),
                forecast=blended,
                orderbook_snapshots=books,
            )
        )

    bt = EventDrivenBacktester(
        fee_model=KalshiFeeModel(),
        risk_limits=RiskLimits(
            max_lots_per_trade=50,
            max_lots_per_rung=50,
            daily_max_loss_usd=1000.0,
            min_net_edge=0.10,
        ),
    )
    report = bt.run(replays)

    assert report.total_events == 100
    assert report.total_trades > 0
    assert report.model_brier_score is not None and report.market_brier_score is not None
    # Disagreement-aware log-odds ensemble should beat the naive baseline MM on Brier score
    assert report.model_brier_score < report.market_brier_score
    assert report.net_pnl_usd > 0.0
    assert report.daily_sharpe > 0.0
