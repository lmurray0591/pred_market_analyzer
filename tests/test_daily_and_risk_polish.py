"""Unit tests for daily 2°F brackets, NWS CLI daily pipeline, L2 sweeping, and PMF risk limits."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np
import pytest

from src.backtest.engine import EventDrivenBacktester, HistoricalEventReplay
from src.execution.adapter import KalshiAdapter
from src.execution.edge import EdgeCalculator, FlatFeeModel
from src.execution.risk import RiskManager
from src.models.benchmark_feed import GaussianBenchmarkAdapter
from src.models.daily import (
    DEFAULT_DAILY_DELTAS,
    DailyFeatureSnapshot,
    DailyTargetType,
    DailyWeatherForecastPipeline,
    NWSCLIBiasAdjuster,
    apply_intraday_extreme_truncation,
)
from src.schemas import (
    ContractType,
    EdgeSignal,
    MarketRung,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderFill,
    OrderSide,
    OrderStatus,
    RiskLimits,
)


def test_bracket_contracts_partition_probabilities_and_edge_evaluation() -> None:
    # MarketRung validation for BETWEEN
    with pytest.raises(ValueError, match="upper_threshold"):
        MarketRung(
            market_id="M1",
            event_id="EV1",
            threshold=74.0,
            contract_type=ContractType.BETWEEN,
        )
    with pytest.raises(ValueError, match="upper_threshold"):
        MarketRung(
            market_id="M1",
            event_id="EV1",
            threshold=76.0,
            contract_type=ContractType.BETWEEN,
            upper_threshold=74.0,
        )

    bracket = MarketRung(
        market_id="KXHIGHNY-B74.5",
        event_id="KXHIGHNY-26AUG09",
        threshold=74.0,
        contract_type=ContractType.BETWEEN,
        upper_threshold=75.0,
    )
    assert bracket.resolves_yes(74.0)
    assert bracket.resolves_yes(75.0)
    assert not bracket.resolves_yes(73.0)
    assert not bracket.resolves_yes(76.0)

    # Forecast distribution centered on 75.0°F with integer deltas -6..+6 (69..81)
    dist = GaussianBenchmarkAdapter(mean=75.0, std=2.0).to_distribution(
        event_id="KXHIGHNY-26AUG09",
        reference_value=75.0,
        deltas=list(DEFAULT_DAILY_DELTAS),
    )

    # Complete partition of 2°F brackets + tails must sum to 1.0
    p_low = dist.prob_at_or_below(71.0)
    p_72_73 = dist.prob_between(72.0, 73.0)
    p_74_75 = dist.prob_between(74.0, 75.0)
    p_76_77 = dist.prob_between(76.0, 77.0)
    p_high = dist.prob_at_or_above_interp(78.0)
    assert p_low + p_72_73 + p_74_75 + p_76_77 + p_high == pytest.approx(1.0, abs=1e-9)
    assert p_74_75 > 0.30

    # Evaluate 2°F bracket books with EdgeCalculator
    now = datetime(2026, 8, 9, 14, 0, tzinfo=UTC)
    snap_74_75 = OrderbookSnapshot(
        market_id="KXHIGHNY-B74.5",
        event_id="KXHIGHNY-26AUG09",
        threshold=74.0,
        contract_type=ContractType.BETWEEN,
        upper_threshold=75.0,
        timestamp=now,
        bids=[OrderbookLevel(price=0.16, size=50)],
        asks=[OrderbookLevel(price=0.20, size=50)],
    )
    calc = EdgeCalculator(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(min_net_edge=0.10),
    )
    signals = calc.evaluate_event({"B74.5": snap_74_75}, dist)
    assert len(signals) == 1
    assert signals[0].side == OrderSide.BUY_YES
    assert signals[0].contract_type == ContractType.BETWEEN
    assert signals[0].upper_threshold == 75.0
    assert signals[0].model_prob == pytest.approx(p_74_75)

    # EventDrivenBacktester settles BETWEEN contracts accurately
    ev = HistoricalEventReplay(
        event_id="KXHIGHNY-26AUG09",
        open_time=now - timedelta(seconds=1),
        settlement_time=now + timedelta(hours=8),
        realized_value=75.0,
        forecast=dist,
        orderbook_snapshots=[snap_74_75],
    )
    report = EventDrivenBacktester(
        fee_model=FlatFeeModel(0.01),
        risk_limits=RiskLimits(max_lots_per_trade=20, min_net_edge=0.10),
    ).run([ev])
    assert report.total_trades == 1
    assert report.trades[0].settled_yes is True
    assert report.net_pnl_usd == pytest.approx((1.0 - 0.20 - 0.01) * 20, abs=1e-6)


@pytest.mark.asyncio
async def test_kalshi_adapter_include_brackets_parses_between_and_less() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "markets": [
                    {
                        "ticker": "KXHIGHNY-26AUG09-T71",
                        "event_ticker": "KXHIGHNY-26AUG09",
                        "strike_type": "less",
                        "cap_strike": 71,
                    },
                    {
                        "ticker": "KXHIGHNY-26AUG09-B72.5",
                        "event_ticker": "KXHIGHNY-26AUG09",
                        "strike_type": "between",
                        "floor_strike": 72,
                        "cap_strike": 73,
                    },
                    {
                        "ticker": "KXHIGHNY-26AUG09-T74",
                        "event_ticker": "KXHIGHNY-26AUG09",
                        "strike_type": "greater",
                        "floor_strike": 73.99,
                    },
                ]
            },
        )

    async with httpx.AsyncClient(
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = KalshiAdapter(dry_run=True, http_client=client)
        rungs = await adapter.fetch_event_rungs("KXHIGHNY-26AUG09", include_brackets=True)

    assert len(rungs) == 3
    by_id = {r.market_id: r for r in rungs}
    assert by_id["KXHIGHNY-26AUG09-T71"].contract_type == ContractType.AT_OR_BELOW
    assert by_id["KXHIGHNY-26AUG09-B72.5"].contract_type == ContractType.BETWEEN
    assert by_id["KXHIGHNY-26AUG09-B72.5"].threshold == 72.0
    assert by_id["KXHIGHNY-26AUG09-B72.5"].upper_threshold == 73.0
    assert by_id["KXHIGHNY-26AUG09-T74"].contract_type == ContractType.AT_OR_ABOVE
    assert by_id["KXHIGHNY-26AUG09-T74"].threshold == 74.0


def test_daily_pipeline_cli_bias_and_intraday_extreme_truncation() -> None:
    # 1. NWSCLIBiasAdjuster recovers empirical CLI vs hourly METAR peak bias
    adjuster = NWSCLIBiasAdjuster()
    metar_max = np.array([78.0, 81.0, 74.0, 85.0])
    cli_high = metar_max + np.array([0.8, 1.0, 0.6, 0.8])
    fitted_bias = adjuster.fit(cli_high, metar_max, target_type=DailyTargetType.DAILY_HIGH)
    assert fitted_bias == pytest.approx(0.8)

    # 2. Intraday truncation zeroes impossible outcomes below T_max_so_far (or above T_min_so_far)
    base_dist = GaussianBenchmarkAdapter(mean=78.0, std=2.0).to_distribution(
        event_id="KXHIGHNY-TEST",
        reference_value=78.0,
        deltas=list(DEFAULT_DAILY_DELTAS),
    )
    trunc_high = apply_intraday_extreme_truncation(
        base_dist, observed_extreme=79.0, target_type=DailyTargetType.DAILY_HIGH
    )
    assert trunc_high.prob_at_or_above(79.0) == pytest.approx(1.0, abs=1e-9)
    assert trunc_high.prob_at_or_below(78.0) == pytest.approx(0.0, abs=1e-9)

    trunc_low = apply_intraday_extreme_truncation(
        base_dist, observed_extreme=77.0, target_type=DailyTargetType.DAILY_LOW
    )
    assert trunc_low.prob_at_or_below(77.0) == pytest.approx(1.0, abs=1e-9)
    assert trunc_low.prob_at_or_above(78.0) == pytest.approx(0.0, abs=1e-9)

    # 3. End-to-end DailyWeatherForecastPipeline fit & predict
    rng = np.random.default_rng(101)
    n = 90
    snaps: list[DailyFeatureSnapshot] = []
    realized_cli = np.zeros(n, dtype=np.float64)
    start_d = date(2026, 5, 1)
    for i in range(n):
        td = start_d + timedelta(days=i)
        nbm_hi = float(round(75.0 + 6.0 * np.sin(i / 15.0) + rng.normal(0, 2.0), 1))
        hrrr_hi = float(round(nbm_hi + rng.normal(0, 1.2), 1))
        base_hi = 0.5 * (nbm_hi + hrrr_hi)
        obs_max = float(round(base_hi - rng.uniform(1.0, 5.0), 1))
        # Realized CLI includes systematic +0.8°F peak bias
        cli_val = float(max(obs_max, round(base_hi + 0.8 + rng.normal(0, 1.6))))
        realized_cli[i] = cli_val
        snaps.append(
            DailyFeatureSnapshot(
                event_id=f"KXHIGHNY-{td.isoformat()}",
                station_id="KNYC",
                trade_date=td,
                as_of=datetime(td.year, td.month, td.day, 17, 0, tzinfo=UTC),
                target_type=DailyTargetType.DAILY_HIGH,
                baseline_daily_forecast=base_hi,
                hrrr_daily_forecast=hrrr_hi,
                nbm_daily_forecast=nbm_hi,
                nbm_daily_std=2.0,
                current_temp=obs_max - 0.5,
                observed_extreme_so_far=obs_max,
                hours_remaining_in_day=9.0,
                cli_peak_bias_f=0.8,
            )
        )

    pipeline = DailyWeatherForecastPipeline(
        xgb_params={"n_estimators": 20, "max_depth": 3},
        mlp_epochs=15,
        mlp_patience=4,
        cli_bias_adjuster=adjuster,
    ).fit(snaps, realized_cli)

    test_snap = snaps[-1].model_copy(
        update={
            "baseline_daily_forecast": 80.0,
            "nbm_daily_forecast": 80.0,
            "observed_extreme_so_far": 81.0,
        }
    )
    pred_dist = pipeline.predict_distribution(test_snap, apply_truncation=True)
    assert pred_dist.reference_value == pytest.approx(80.0)
    assert pred_dist.prob_at_or_above(81.0) == pytest.approx(1.0, abs=1e-9)
    assert pred_dist.prob_between(81.0, 82.0) > 0.0


def test_l2_orderbook_depth_sweeping_walks_profitable_levels_only() -> None:
    snap = OrderbookSnapshot(
        market_id="EV1-T72",
        event_id="EV1",
        threshold=72.0,
        bids=[
            OrderbookLevel(price=0.38, size=25),
            OrderbookLevel(price=0.35, size=40),
            OrderbookLevel(price=0.20, size=50),
        ],
        asks=[
            OrderbookLevel(price=0.40, size=20),
            OrderbookLevel(price=0.45, size=30),
            OrderbookLevel(price=0.65, size=50),
        ],
    )
    fee = FlatFeeModel(0.01)

    # Top-of-book only (default)
    calc_top = EdgeCalculator(
        fee_model=fee,
        risk_limits=RiskLimits(min_net_edge=0.10, sweep_l2_depth=False),
    )
    sig_top = calc_top.evaluate_rung(snap, model_prob=0.70)
    assert sig_top is not None
    assert sig_top.available_size == 20
    assert sig_top.levels_swept == 1
    assert sig_top.executable_price == pytest.approx(0.40)
    assert sig_top.effective_limit_price == pytest.approx(0.40)

    # L2 sweep walks 0.40 (edge 0.29) + 0.45 (edge 0.24), stops before 0.65 (edge 0.04 < 0.10)
    calc_sweep = EdgeCalculator(
        fee_model=fee,
        risk_limits=RiskLimits(min_net_edge=0.10, sweep_l2_depth=True),
    )
    sig_sweep = calc_sweep.evaluate_rung(snap, model_prob=0.70)
    assert sig_sweep is not None
    assert sig_sweep.side == OrderSide.BUY_YES
    assert sig_sweep.available_size == 50
    assert sig_sweep.levels_swept == 2
    # VWAP = (20*0.40 + 30*0.45) / 50 = 21.5 / 50 = 0.43
    assert sig_sweep.executable_price == pytest.approx(0.43)
    assert sig_sweep.effective_limit_price == pytest.approx(0.45)
    assert sig_sweep.net_edge == pytest.approx(0.70 - 0.43 - 0.01)

    # SELL_YES sweep walks bids 0.38 (edge 0.17) + 0.35 (edge 0.14), stops before 0.20 (edge -0.01)
    sig_short_sweep = calc_sweep.evaluate_rung(snap, model_prob=0.20)
    assert sig_short_sweep is not None
    assert sig_short_sweep.side == OrderSide.SELL_YES
    assert sig_short_sweep.available_size == 65
    assert sig_short_sweep.levels_swept == 2
    assert sig_short_sweep.effective_limit_price == pytest.approx(0.35)


def test_correlated_pmf_risk_limits_cap_stacked_rungs_and_recognize_hedges() -> None:
    open_t = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    dist = GaussianBenchmarkAdapter(mean=73.0, std=1.2).to_distribution(
        event_id="EV-CORR",
        reference_value=72.0,
        deltas=[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
    )

    rm = RiskManager(
        limits=RiskLimits(
            max_lots_per_trade=100,
            max_lots_per_rung=100,
            max_lots_per_event=500,
            max_notional_per_event_usd=500.0,
            max_event_worst_case_loss_usd=80.0,
            min_net_edge=0.10,
        )
    )

    # Trade 1: BUY_YES 100 on >=72 @ 0.50 (+$0.00 fee) -> worst-case loss at Y<72 is $50
    fill_72 = OrderFill(
        order_id="f1",
        client_order_id="c1",
        event_id="EV-CORR",
        market_id="EV-CORR-T72",
        threshold=72.0,
        side=OrderSide.BUY_YES,
        status=OrderStatus.FILLED,
        filled_quantity=100,
        average_price=0.50,
        fee_usd=0.0,
    )
    rm.record_fill(fill_72)
    assert rm.event_worst_case_loss_usd("EV-CORR", dist) == pytest.approx(50.0)

    # Trade 2 (same direction): BUY_YES on >=73 @ 0.40 -> loses simultaneously when Y<72!
    # Remaining worst-case loss headroom is $80 - $50 = $30 -> max 75 contracts @ $0.40
    sig_73 = EdgeSignal(
        event_id="EV-CORR",
        market_id="EV-CORR-T73",
        threshold=73.0,
        side=OrderSide.BUY_YES,
        model_prob=0.65,
        executable_price=0.40,
        fee_per_contract=0.0,
        gross_edge=0.25,
        net_edge=0.25,
        available_size=100,
        timestamp=open_t + timedelta(seconds=1),
    )
    res_73 = rm.check_and_size(
        sig_73,
        market_open_time=open_t,
        now=open_t + timedelta(seconds=1),
        distribution=dist,
    )
    assert res_73.approved
    assert res_73.approved_quantity == 75

    # Record those 75 contracts -> worst-case loss hits $80 cap
    rm.record_fill(
        OrderFill(
            order_id="f2",
            client_order_id="c2",
            event_id="EV-CORR",
            market_id="EV-CORR-T73",
            threshold=73.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.FILLED,
            filled_quantity=75,
            average_price=0.40,
            fee_usd=0.0,
        )
    )
    assert rm.event_worst_case_loss_usd("EV-CORR", dist) == pytest.approx(80.0)

    # Trade 3 (stacked BUY_YES on >=74): MUST be rejected because Y<72 already loses $80!
    sig_74_long = EdgeSignal(
        event_id="EV-CORR",
        market_id="EV-CORR-T74",
        threshold=74.0,
        side=OrderSide.BUY_YES,
        model_prob=0.50,
        executable_price=0.30,
        fee_per_contract=0.0,
        gross_edge=0.20,
        net_edge=0.20,
        available_size=100,
        timestamp=open_t + timedelta(seconds=2),
    )
    res_74_long = rm.check_and_size(
        sig_74_long,
        market_open_time=open_t,
        now=open_t + timedelta(seconds=2),
        distribution=dist,
    )
    assert not res_74_long.approved
    assert "correlated PMF" in (res_74_long.reason or "")

    # Trade 4 (hedging SELL_YES on >=74 @ 0.40): at Y<72 it PAYS +$0.40, while at Y>=74 our longs
    # already pay +$95! So selling >=74 is approved because it hedges the downside tail.
    sig_74_short = EdgeSignal(
        event_id="EV-CORR",
        market_id="EV-CORR-T74",
        threshold=74.0,
        side=OrderSide.SELL_YES,
        model_prob=0.20,
        executable_price=0.40,
        fee_per_contract=0.0,
        gross_edge=0.20,
        net_edge=0.20,
        available_size=50,
        timestamp=open_t + timedelta(seconds=2),
    )
    res_74_short = rm.check_and_size(
        sig_74_short,
        market_open_time=open_t,
        now=open_t + timedelta(seconds=2),
        distribution=dist,
    )
    assert res_74_short.approved
    assert res_74_short.approved_quantity == 50


def test_weighted_daily_consensus_deduplicates_gfs_and_downweights_noisy_models() -> None:
    from src.data.daily_feeds import (
        compute_weighted_daily_consensus,
        fit_model_weights_and_biases,
    )

    klax_stats = {
        "ncep_hrrr_conus": {"n": 1082.0, "bias_f": 0.467, "std_f": 1.097, "rmse_f": 1.192},
        "ncep_nbm_conus": {"n": 796.0, "bias_f": 3.530, "std_f": 2.168, "rmse_f": 4.143},
        "ecmwf_ifs025": {"n": 746.0, "bias_f": -5.278, "std_f": 5.365, "rmse_f": 7.526},
        "gfs_seamless": {"n": 1082.0, "bias_f": 0.467, "std_f": 1.097, "rmse_f": 1.192},
    }
    biases, weights = fit_model_weights_and_biases(klax_stats)
    assert "gfs_seamless" not in weights
    assert set(weights.keys()) == {"ncep_hrrr_conus", "ncep_nbm_conus", "ecmwf_ifs025"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert weights["ncep_hrrr_conus"] > 0.70
    assert weights["ecmwf_ifs025"] < 0.05

    # If every model hits its exact historical bias, weighted consensus recovers the true CLI high (70.0)
    mean_f, spread_f = compute_weighted_daily_consensus(
        {
            "ncep_hrrr_conus": 70.0 - 0.467,
            "ncep_nbm_conus": 70.0 - 3.530,
            "ecmwf_ifs025": 70.0 + 5.278,
            "gfs_seamless": 99.0,  # ignored because gfs_seamless is deduplicated
        },
        model_biases_f=biases,
        model_weights=weights,
    )
    assert mean_f == pytest.approx(70.0, abs=0.02)
    assert spread_f == pytest.approx(0.0, abs=0.02)

