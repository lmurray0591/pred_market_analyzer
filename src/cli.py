"""Command-line interface with --dry-run enabled by default and explicit live safety gating."""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from src.backtest.engine import (
    EventDrivenBacktester,
    HistoricalEventReplay,
    build_synthetic_opening_books,
)
from src.data.archive import append_live_forecast_archive, load_settled_archive_samples
from src.data.daily_feeds import (
    build_daily_forecast_distribution,
    build_daily_forecast_snapshot,
    fetch_daily_hourly_forecast,
    fetch_observed_day_extremes,
    is_daily_series,
    parse_daily_event_date,
    resolve_daily_station,
)
from src.data.features import DisagreementFeatureBuilder
from src.data.feeds import SyntheticWeatherGenerator
from src.data.live_feeds import (
    PublicNOAAWeatherFeed,
    fetch_historical_training_samples,
    fetch_settled_kalshi_hourly_values,
    resolve_station,
)
from src.execution.adapter import KalshiAdapter, KalshiCredentials, PaperExchangeAdapter
from src.execution.edge import EdgeCalculator, KalshiFeeModel
from src.execution.risk import RiskManager
from src.execution.self_review import OnlineSelfReviewEngine, classify_weather_regime
from src.execution.sniper import OpeningQuoteSniper
from src.execution.trade_log import append_trade_fills, reconcile_settled_trades, summarize_trade_log
from src.models.base import DEFAULT_DELTAS
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMStationBulletinParser
from src.models.ensemble import DEFAULT_ENSEMBLE_WEIGHTS, LogOddsEnsemble, evaluate_calibration
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.schemas import (
    LIVE_TRADING_CONFIRMATION_PHRASE,
    ExchangeName,
    ExecutionStyle,
    ForecastDistribution,
    MarketRung,
    OrderbookSnapshot,
    RiskLimits,
    SniperConfig,
    TradingMode,
)

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pred-market-sniper",
        description=(
            "Distributional threshold-ladder forecasting & opening-quote sniper "
            "(defaults strictly to --dry-run paper trading)."
        ),
    )
    parser.add_argument(
        "command",
        choices=["backtest", "snipe-demo", "live-dry-run", "live-snipe", "live-daemon"],
        default="backtest",
        nargs="?",
        help="Execution workflow to run (default: backtest).",
    )
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Run in paper-trading / dry-run mode (enabled by default).",
    )
    parser.add_argument(
        "--live",
        dest="dry_run",
        action="store_false",
        help=(
            "Attempt LIVE trading mode (requires explicit credentials and "
            f"--confirm-live-trading='{LIVE_TRADING_CONFIRMATION_PHRASE}')."
        ),
    )
    parser.add_argument(
        "--confirm-live-trading",
        default="",
        help="Explicit live-trading confirmation phrase.",
    )
    parser.add_argument(
        "--min-net-edge",
        type=float,
        default=0.10,
        help="Minimum required net edge after taker fees (default: 0.10 = 10%%).",
    )
    parser.add_argument(
        "--max-net-edge",
        type=float,
        default=None,
        help="Maximum allowed net edge sanity cap (defaults to 0.45 for live-snipe, 1.0 otherwise).",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=None,
        help="Minimum executable YES price (defaults to 0.35 for live-snipe, 0.02 otherwise).",
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Maximum executable YES price (defaults to 0.65 for live-snipe, 0.98 otherwise).",
    )
    parser.add_argument(
        "--market-prior-weight",
        type=float,
        default=None,
        help="Logit-space market midpoint shrinkage weight (defaults to 0.20 for live-snipe, 0.0 otherwise).",
    )
    parser.add_argument(
        "--max-lots",
        type=int,
        default=100,
        help="Maximum contracts per trade/rung (default: 100).",
    )
    parser.add_argument(
        "--max-notional-per-event",
        type=float,
        default=500.0,
        help="Maximum USD notional risked per event (default: 500.0).",
    )
    parser.add_argument(
        "--daily-max-loss",
        type=float,
        default=500.0,
        help="Daily max-loss kill switch in USD (default: 500.0).",
    )
    parser.add_argument(
        "--events",
        type=int,
        default=360,
        help="Number of synthetic hourly events for demo backtest (default: 360).",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=60,
        help="Days of historical NOAA/METAR data to fit models for live-snipe (default: 60).",
    )
    parser.add_argument(
        "--series",
        default="KXTEMPLAXHS",
        help=(
            "Kalshi hourly temperature series or ICAO station for live-dry-run "
            "(e.g., KXTEMPLAXHS/KLAX, KXTEMPNYCHS/KNYC, KXTEMPCHIHS/KORD, KXTEMPMIAH/KMIA)."
        ),
    )
    parser.add_argument(
        "--event-id",
        default="",
        help="Optional explicit Kalshi event ticker for live-dry-run (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--polls",
        type=int,
        default=2,
        help="Number of live public Kalshi orderbook poll cycles for live-dry-run (default: 2).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between live Kalshi orderbook poll cycles (default: 2.0).",
    )
    parser.add_argument(
        "--snipe-window",
        type=float,
        default=3600.0,
        help="Snipe window in seconds from market open for live-dry-run (default: 3600s).",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        default=False,
        help="In live-dry-run, forecast purely from live NOAA NBM + HRRR without demo XGB/MLP.",
    )
    parser.add_argument(
        "--execution-style",
        choices=["taker", "maker", "hybrid"],
        default=None,
        help="Execution mode: taker (IOC cross), maker (passive GTC limit), or hybrid (default: maker for live-daemon, taker otherwise).",
    )
    parser.add_argument(
        "--maker-ttl",
        type=float,
        default=0.0,
        help="Auto-cancel unfilled resting maker quotes after N seconds (0 keeps resting).",
    )
    parser.add_argument(
        "--cancel-resting",
        action="store_true",
        default=False,
        help="Cancel pre-existing resting orders on the target event before quoting.",
    )
    parser.add_argument(
        "--kelly-fraction",
        type=float,
        default=None,
        help="Fractional-Kelly sizing multiplier (defaults to 0.25 for live-snipe, 0.0 otherwise).",
    )
    parser.add_argument(
        "--series-list",
        default="KXTEMPLAXHS,KXTEMPNYCHS,KXTEMPCHIHS,KXTEMPMIAH",
        help="Comma-separated Kalshi series list for live-daemon.",
    )
    parser.add_argument(
        "--cycle-seconds",
        type=float,
        default=240.0,
        help="Seconds between multi-city daemon scan & quote-refresh cycles (default: 240s).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=0,
        help="Optional cycle limit for live-daemon (0 runs continuously 24/7).",
    )
    parser.add_argument(
        "--overnight-only",
        action="store_true",
        default=False,
        help="Restrict hourly live-daemon scans to the steady overnight window (02:00-12:00 UTC).",
    )
    parser.add_argument(
        "--open-snipe-only",
        action="store_true",
        default=False,
        help="Restrict hourly live-daemon scans to the first 90 seconds after :00 market open.",
    )
    return parser


def run_synthetic_backtest(
    n_events: int,
    risk_limits: RiskLimits,
) -> None:
    """Train Ladder XGB + PyTorch MLP + NBM Benchmark -> LogOddsEnsemble and run OOS backtest."""
    gen = SyntheticWeatherGenerator(station_id="KLAX", seed=42)
    dataset = gen.generate(n_events=n_events)

    builder = DisagreementFeatureBuilder()
    X = builder.transform_batch(dataset.snapshots)
    y = dataset.realized_deltas
    refs = np.array([s.live.actual_value for s in dataset.snapshots], dtype=np.float64)

    split = int(0.6 * n_events)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    test_snaps = dataset.snapshots[split:]

    ladder = LadderXGBModel(deltas=DEFAULT_DELTAS, xgb_params={"n_estimators": 60, "max_depth": 3})
    ladder.fit(X_train, y_train)

    nn_model = LadderMLPModel(deltas=DEFAULT_DELTAS, epochs=40, batch_size=32)
    nn_model.fit(X_train, y_train)

    surv_ladder = ladder.predict_survival(X_test)
    surv_nn = nn_model.predict_survival(X_test)
    surv_nbm = NBMStationBulletinParser.batch_survival_from_normal(
        means=dataset.benchmark_means[split:],
        stds=dataset.benchmark_stds[split:],
        reference_values=refs[split:],
        deltas=DEFAULT_DELTAS,
    )

    ensemble = LogOddsEnsemble(weights=DEFAULT_ENSEMBLE_WEIGHTS)
    surv_blend, _ = ensemble.blend_survival_arrays(
        {"ladder": surv_ladder, "nn": surv_nn, "benchmark": surv_nbm}
    )

    cal_ladder = evaluate_calibration(surv_ladder, DEFAULT_DELTAS, y_test)
    cal_nn = evaluate_calibration(surv_nn, DEFAULT_DELTAS, y_test)
    cal_nbm = evaluate_calibration(surv_nbm, DEFAULT_DELTAS, y_test)
    cal_blend = evaluate_calibration(surv_blend, DEFAULT_DELTAS, y_test)

    replays: list[HistoricalEventReplay] = []
    for i, snap in enumerate(test_snaps):
        open_time = snap.target_time - timedelta(hours=1)
        dist_l = ladder.predict_distribution(
            X_test[i], event_id=snap.event_id, reference_value=snap.live.actual_value
        )
        dist_n = nn_model.predict_distribution(
            X_test[i], event_id=snap.event_id, reference_value=snap.live.actual_value
        )
        dist_b = GaussianBenchmarkAdapter(
            mean=float(dataset.benchmark_means[split + i]),
            std=float(dataset.benchmark_stds[split + i]),
        ).to_distribution(
            event_id=snap.event_id,
            reference_value=snap.live.actual_value,
            deltas=DEFAULT_DELTAS,
        )
        blended_dist = ensemble.blend_distributions(
            {"ladder": dist_l, "nn": dist_n, "benchmark": dist_b}
        )
        books = build_synthetic_opening_books(
            event_id=snap.event_id,
            open_time=open_time,
            reference_value=snap.live.actual_value,
            deltas=list(DEFAULT_DELTAS),
            mm_mean=snap.baseline.target_value_forecast,
            mm_std=1.0,
            half_spread=0.02,
            lot_depth=risk_limits.max_lots_per_trade,
        )
        replays.append(
            HistoricalEventReplay(
                event_id=snap.event_id,
                open_time=open_time,
                settlement_time=snap.target_time,
                realized_value=float(dataset.realized_values[split + i]),
                forecast=blended_dist,
                orderbook_snapshots=books,
            )
        )

    backtester = EventDrivenBacktester(fee_model=KalshiFeeModel(), risk_limits=risk_limits)
    report = backtester.run(replays)

    print("=== Probabilistic Calibration (Out-of-Sample) ===")
    print(f"Ladder XGB : Brier={cal_ladder.brier_score:.4f} | CRPS={cal_ladder.crps:.4f}")
    print(f"PyTorch NN : Brier={cal_nn.brier_score:.4f} | CRPS={cal_nn.crps:.4f}")
    print(f"NBM Bench  : Brier={cal_nbm.brier_score:.4f} | CRPS={cal_nbm.crps:.4f}")
    print(f"Log-Odds   : Brier={cal_blend.brier_score:.4f} | CRPS={cal_blend.crps:.4f}")
    print("\n=== Event-Driven Opening-Quote Sniper Backtest ===")
    print(f"Events: {report.total_events} | Trades: {report.total_trades} | Contracts: {report.total_contracts}")
    print(
        f"Gross P&L: ${report.gross_pnl_usd:,.2f} | Fees: ${report.total_fees_usd:,.2f} | "
        f"Net P&L: ${report.net_pnl_usd:,.2f}"
    )
    print(
        f"Win Rate: {report.win_rate:.1%} | Profitable Days: {report.profitable_day_rate:.1%} | "
        f"Daily Sharpe: {report.daily_sharpe:.2f} (Ann: {report.annualized_sharpe:.2f})"
    )
    print(
        f"Max Drawdown: ${report.max_drawdown_usd:,.2f} | "
        f"Edge-vs-Realized r={report.edge_realized_corr_pearson}"
    )


async def run_snipe_demo(config: SniperConfig) -> None:
    """Demonstrate the async pre-cached OpeningQuoteSniper loop in paper-trading mode."""
    event_id = "KXTEMP-KLAX-DEMO-08"
    open_time = datetime.now(UTC)
    ref_temp = 70.0
    deltas = list(DEFAULT_DELTAS)
    rungs = [
        MarketRung(
            market_id=f"{event_id}-T{int(ref_temp + k)}",
            event_id=event_id,
            exchange=ExchangeName.PAPER,
            threshold=ref_temp + k,
            delta_from_spot=k,
            open_time=open_time,
            close_time=open_time + timedelta(hours=1),
        )
        for k in deltas
    ]

    adapter = PaperExchangeAdapter(fee_model=KalshiFeeModel(), rungs=rungs)
    sniper = OpeningQuoteSniper(
        adapter=adapter,
        config=config,
        clock=lambda: open_time + timedelta(seconds=1.0),
    )

    dist = GaussianBenchmarkAdapter(
        mean=72.2, std=0.85, source_name="log_odds_ensemble"
    ).to_distribution(
        event_id=event_id,
        reference_value=ref_temp,
        deltas=deltas,
    )
    sniper.precache_forecast(event_id=event_id, rungs=rungs, open_time=open_time, distribution=dist)

    books = build_synthetic_opening_books(
        event_id=event_id,
        open_time=open_time,
        reference_value=ref_temp,
        deltas=deltas,
        mm_mean=71.2,
        mm_std=0.95,
        half_spread=0.02,
        lot_depth=100,
    )

    async def _feed_quotes() -> None:
        for snap in books:
            await adapter.publish_snapshot(snap)
        await adapter.close_stream()

    summary, _ = await asyncio.gather(sniper.run_event(event_id), _feed_quotes())
    print(f"=== Opening-Quote Sniper Demo ({'DRY-RUN' if config.is_dry_run else 'LIVE'}) ===")
    print(
        f"Event: {summary.event_id} | Quotes processed: {summary.updates_processed} | "
        f"Fills: {len(summary.fills)}"
    )
    for fill in summary.fills:
        print(
            f"  {fill.market_id} | {fill.side.value:8s} | qty={fill.filled_quantity:3d} "
            f"@ {fill.average_price:.2f} | fee=${fill.fee_usd:.2f} | status={fill.status.value}"
        )


def _format_prob(val: float | None) -> str:
    return f"{val:6.3f}" if val is not None else "   -  "


async def run_live_dry_run(
    series_or_station: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    benchmark_only: bool,
    config: SniperConfig,
) -> None:
    """Run OpeningQuoteSniper in DRY-RUN against live public NOAA + Kalshi orderbook feeds."""
    if not config.is_dry_run:
        raise PermissionError("live-dry-run command is restricted to DRY-RUN paper trading mode")

    station = resolve_station(series_or_station)
    adapter = KalshiAdapter(
        dry_run=True,
        fee_model=KalshiFeeModel(),
        poll_interval_seconds=poll_interval,
        max_polls=max(1, polls),
    )

    await adapter.connect()
    try:
        event_id = explicit_event_id.strip().upper()
        if not event_id:
            open_events = await adapter.fetch_open_events_for_series(station.kalshi_hourly_series)
            if not open_events:
                raise RuntimeError(
                    f"No open Kalshi hourly ladder events found for series "
                    f"'{station.kalshi_hourly_series}'."
                )
            event_id = open_events[0]

        rungs = await adapter.fetch_event_rungs(event_id)
        if not rungs:
            raise RuntimeError(f"No open threshold rungs found for Kalshi event '{event_id}'.")

        open_time = rungs[0].open_time or datetime.now(UTC)
        target_time = rungs[0].close_time or (open_time + timedelta(hours=1))

        # Fetch live public NOAA METAR + HRRR + NBM concurrently
        weather_feed = PublicNOAAWeatherFeed()
        feature_snap, nbm_adapter = await weather_feed.fetch_snapshot_and_benchmark(
            station_id=station.station_id,
            event_id=event_id,
            target_time=target_time,
        )

        builder = DisagreementFeatureBuilder()
        feat_vec = builder.transform_one(feature_snap)
        feat_dict = builder.to_feature_dict(feature_snap)

        # Align model delta grid directly to the live Kalshi event's rung thresholds
        ref_val = float(round(feature_snap.live.actual_value))
        live_deltas = [round(r.threshold - ref_val, 4) for r in rungs]

        dist_nbm = nbm_adapter.to_distribution(
            event_id=event_id,
            reference_value=ref_val,
            deltas=live_deltas,
        )

        dist_ladder: ForecastDistribution | None = None
        dist_nn: ForecastDistribution | None = None

        if benchmark_only:
            # Pure live NOAA blend: HRRR disagreement-shifted normal + NOAA NBM
            hrrr_adj_mean = (
                feature_snap.baseline.target_value_forecast
                + 0.35 * feat_dict["disagreement_value"]
            )
            dist_hrrr = GaussianBenchmarkAdapter(
                mean=hrrr_adj_mean,
                std=1.0,
                source_name="noaa_hrrr_disagreement",
            ).to_distribution(event_id=event_id, reference_value=ref_val, deltas=live_deltas)
            ensemble = LogOddsEnsemble(weights={"hrrr": 0.60, "benchmark": 0.40})
            blended_dist = ensemble.blend_distributions(
                {"hrrr": dist_hrrr, "benchmark": dist_nbm}
            )
            mode_label = "LIVE NOAA (HRRR Disagreement + NBM Log-Odds)"
        else:
            # Demo-calibrated Ladder XGB + PyTorch MLP blended with LIVE NOAA NBM
            synth = SyntheticWeatherGenerator(station_id=station.station_id, seed=42).generate(
                n_events=220
            )
            X_train = builder.transform_batch(synth.snapshots)
            y_train = synth.realized_deltas

            ladder_model = LadderXGBModel(
                deltas=live_deltas, xgb_params={"n_estimators": 50, "max_depth": 3}
            ).fit(X_train, y_train)
            nn_model = LadderMLPModel(deltas=live_deltas, epochs=25, batch_size=32).fit(
                X_train, y_train
            )

            dist_ladder = ladder_model.predict_distribution(
                feat_vec, event_id=event_id, reference_value=ref_val
            )
            dist_nn = nn_model.predict_distribution(
                feat_vec, event_id=event_id, reference_value=ref_val
            )
            ensemble = LogOddsEnsemble(weights=DEFAULT_ENSEMBLE_WEIGHTS)
            blended_dist = ensemble.blend_distributions(
                {"ladder": dist_ladder, "nn": dist_nn, "benchmark": dist_nbm}
            )
            mode_label = "LIVE NOAA DATA + DEMO-FITTED XGB/MLP + LIVE NBM LOG-ODDS"

        print(f"=== Live Public Market & NOAA Feed Dry-Run ({mode_label}) ===")
        print(
            f"Station : {station.station_id} ({station.name}) | Series: {station.kalshi_hourly_series}"
        )
        print(
            f"Event   : {event_id} | Open: {open_time.isoformat()} | Close: {target_time.isoformat()}"
        )
        print(
            f"Live METAR : {feature_snap.live.actual_value:.2f}°F "
            f"(obs {feature_snap.live.observed_at.strftime('%H:%M UTC')}, "
            f"lags={feature_snap.live.recent_values[-3:]})"
        )
        print(
            f"NOAA HRRR  : current={feature_snap.baseline.current_value_forecast:.2f}°F | "
            f"target={feature_snap.baseline.target_value_forecast:.2f}°F | "
            f"disagreement={feat_dict['disagreement_value']:+.2f}°F "
            f"(cloud_diff={feat_dict['disagreement_cloud_cover']:+.2f})"
        )
        print(f"NOAA NBM   : mean={nbm_adapter.mean:.2f}°F | std={nbm_adapter.std:.2f}°F")

        # Snapshot initial orderbooks before starting the sniper loop for clean ladder display
        initial_snaps: list[OrderbookSnapshot] = await asyncio.gather(
            *(adapter.fetch_orderbook(r.market_id, r.event_id, r.threshold) for r in rungs)
        )
        edge_calc = EdgeCalculator(fee_model=adapter.fee_model, risk_limits=config.risk_limits)

        print(
            "\nRung   | Ticker                         |  Bid (Sz)  |  Ask (Sz)  | "
            "  XGB  |  MLP   |  NBM   | Blend  | Signal"
        )
        print("-" * 108)
        for rung, snap in zip(rungs, initial_snaps, strict=True):
            p_blend = blended_dist.prob_at_or_above(rung.threshold)
            p_xgb = dist_ladder.prob_at_or_above(rung.threshold) if dist_ladder else None
            p_nn = dist_nn.prob_at_or_above(rung.threshold) if dist_nn else None
            p_nbm = dist_nbm.prob_at_or_above(rung.threshold)

            bid_str = (
                f"{snap.best_bid:4.2f}({snap.best_bid_size:4d})"
                if snap.best_bid is not None
                else "    -     "
            )
            ask_str = (
                f"{snap.best_ask:4.2f}({snap.best_ask_size:4d})"
                if snap.best_ask is not None
                else "    -     "
            )
            sig = edge_calc.evaluate_rung(snap, p_blend) if p_blend is not None else None
            sig_str = (
                f"{sig.side.value.upper()} +{sig.net_edge:.1%} @ {sig.executable_price:.2f}"
                if sig is not None
                else "-"
            )
            print(
                f">={rung.threshold:4.0f}° | {rung.market_id:<30s} | {bid_str} | {ask_str} | "
                f"{_format_prob(p_xgb)} | {_format_prob(p_nn)} | {_format_prob(p_nbm)} | "
                f"{_format_prob(p_blend)} | {sig_str}"
            )
    finally:
        await adapter.disconnect()

    # Now stream live public Kalshi quotes through the real OpeningQuoteSniper in DRY-RUN mode
    sniper = OpeningQuoteSniper(adapter=adapter, config=config)
    sniper.precache_forecast(
        event_id=event_id,
        rungs=rungs,
        open_time=open_time,
        distribution=blended_dist,
    )
    summary = await sniper.run_event(event_id)

    print(
        f"\n=== Sniper Session Summary (DRY-RUN) ===\n"
        f"Quotes processed: {summary.updates_processed} | "
        f"Simulated fills: {len(summary.fills)} | "
        f"Cross-rung arbs detected: {len(summary.final_cdf.arbitrage_violations)}"
    )
    for fill in summary.fills:
        print(
            f"  [PAPER] {fill.market_id} | {fill.side.value:8s} | qty={fill.filled_quantity:3d} "
            f"@ {fill.average_price:.2f} | fee=${fill.fee_usd:.2f}"
        )


async def run_daily_snipe(
    series_ticker: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    credentials: KalshiCredentials,
    config: SniperConfig,
    cancel_resting: bool = False,
    shared_risk_manager: RiskManager | None = None,
) -> None:
    """Run OpeningQuoteSniper against Kalshi Daily High/Low temperature bucket markets."""
    config.validate_live_authorization(has_credentials=credentials.is_configured)
    station = resolve_daily_station(series_ticker)
    adapter = KalshiAdapter(
        credentials=credentials,
        dry_run=config.is_dry_run,
        fee_model=KalshiFeeModel(),
        poll_interval_seconds=poll_interval,
        max_polls=max(1, polls),
    )

    await adapter.connect()
    try:
        if explicit_event_id:
            event_ids = [explicit_event_id]
        else:
            event_ids = await adapter.fetch_open_events_for_series(
                station.series_ticker, include_buckets=True
            )
            if not event_ids:
                logger.info("No open daily events found for %s.", station.series_ticker)
                return

        balance_usd: float | None = None
        if credentials.is_configured:
            try:
                balance_usd = float(await adapter.fetch_balance())
            except Exception as exc:
                logger.warning("Balance fetch skipped for %s: %s", station.series_ticker, exc)

        for event_id in event_ids:
            rungs = await adapter.fetch_event_rungs(event_id, include_buckets=True)
            if not rungs:
                continue

            target_date = parse_daily_event_date(event_id) or datetime.now(UTC).date()
            observed = await fetch_observed_day_extremes(station, target_date)
            model_extremes, hours_rem = await fetch_daily_hourly_forecast(station, target_date)
            snap = build_daily_forecast_snapshot(
                station=station,
                target_date=target_date,
                observed=observed,
                model_extremes_f=model_extremes,
                hours_remaining=hours_rem,
            )
            dist = build_daily_forecast_distribution(
                event_id=event_id,
                rungs=rungs,
                snapshot=snap,
            )

            obs_ext = (
                observed.observed_max_f
                if station.metric == "high"
                else observed.observed_min_f
            )
            obs_str = f"{obs_ext:.1f}°F ({observed.n_obs} obs)" if obs_ext is not None else "n/a"
            rem_str = (
                f"{snap.remaining_mean_f:.1f}°F"
                if snap.remaining_mean_f is not None
                else "n/a"
            )
            mode_label = "DRY-RUN" if config.is_dry_run else "LIVE"
            print(
                f"\n=== Daily {station.metric.upper()} Snipe [{mode_label}]: "
                f"{event_id} ({station.city_name} / {station.station_id}) ==="
            )
            print(
                f"Target: {target_date.isoformat()} | Obs {station.metric}: {obs_str} | "
                f"Rem forecast: {rem_str} (σ={snap.remaining_sigma_f:.2f}°F, "
                f"{hours_rem:.1f}h left) | Expected: {snap.expected_final_f:.1f}°F"
            )

            edge_calc = EdgeCalculator(
                fee_model=adapter.fee_model,
                risk_limits=config.risk_limits,
            )
            print("Bucket    | Market Ticker                  |   Bid |   Ask | Model | Signal")
            print("-" * 82)
            for rung in rungs:
                book = await adapter.fetch_orderbook(rung.market_id, event_id, rung.threshold)
                p_mod = dist.market_probs.get(rung.market_id, 0.0)
                if rung.strike_type == "less":
                    lbl = f"<{rung.threshold:4.0f}°   "
                elif rung.strike_type == "between":
                    cap = rung.cap_threshold if rung.cap_threshold is not None else rung.threshold + 1.0
                    lbl = f"{rung.threshold:2.0f}-{cap:2.0f}°   "
                else:
                    lbl = f">{rung.threshold:4.0f}°   "
                bid_s = f"{book.best_bid:5.2f}" if book.best_bid is not None else "    -"
                ask_s = f"{book.best_ask:5.2f}" if book.best_ask is not None else "    -"
                if config.execution_style == ExecutionStyle.MAKER:
                    sig = edge_calc.evaluate_maker_rung(book, p_mod)
                elif config.execution_style == ExecutionStyle.TAKER:
                    sig = edge_calc.evaluate_rung(book, p_mod)
                else:
                    sig = edge_calc.evaluate_rung(book, p_mod)
                    if sig is None:
                        sig = edge_calc.evaluate_maker_rung(book, p_mod)
                sig_s = (
                    f"{'MAKE ' if sig.is_maker else ''}{sig.side.value.upper()} "
                    f"+{sig.net_edge:.1%} @ {sig.executable_price:.2f}"
                    if sig is not None
                    else "-"
                )
                print(
                    f"{lbl} | {rung.market_id:<30s} | {bid_s} | {ask_s} | "
                    f"{p_mod:5.3f} | {sig_s}"
                )

            local_rm = RiskManager(limits=config.risk_limits)
            if shared_risk_manager is not None and shared_risk_manager.kill_switch_triggered:
                local_rm.trigger_kill_switch(
                    shared_risk_manager.kill_switch_reason or "Portfolio kill switch active"
                )
            if balance_usd is not None:
                local_rm.set_bankroll(balance_usd)
            if not config.is_dry_run:
                if cancel_resting:
                    cancelled = await adapter.cancel_all(event_id=event_id)
                    if cancelled:
                        print(f"Cancelled {cancelled} pre-existing resting order(s) on {event_id}.")
                else:
                    resting_ord = await adapter.fetch_resting_orders(event_id=event_id)
                    if resting_ord:
                        local_rm.seed_existing_positions(event_id, resting_ord)
                existing_pos = await adapter.fetch_positions(event_id=event_id)
                if existing_pos:
                    local_rm.seed_existing_positions(event_id, existing_pos)

            # Daily markets stay open all day; use now as open_time so snipe_window doesn't block
            sniper = OpeningQuoteSniper(
                adapter=adapter,
                config=config,
                risk_manager=local_rm,
            )
            sniper.precache_forecast(
                event_id=event_id,
                rungs=rungs,
                open_time=datetime.now(UTC),
                distribution=dist,
            )
            summary = await sniper.run_event(event_id)
            if summary.fills:
                if not config.is_dry_run:
                    append_trade_fills(
                        Path("live_trades.jsonl"),
                        event_id=event_id,
                        station_id=station.station_id,
                        fills=summary.fills,
                        regime="daily",
                    )
                for fill in summary.fills:
                    tag = "PAPER" if fill.is_dry_run else "LIVE"
                    print(
                        f"  [{tag}] {fill.market_id} | {fill.side.value:8s} | "
                        f"filled={fill.filled_quantity:3d} rest={fill.resting_quantity:3d} "
                        f"@ {fill.average_price:.2f} | fee=${fill.fee_usd:.2f}"
                    )
    finally:
        await adapter.disconnect()


async def run_live_snipe(
    series_or_station: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    benchmark_only: bool,
    history_days: int,
    credentials: KalshiCredentials,
    config: SniperConfig,
    cancel_resting: bool = False,
    shared_risk_manager: RiskManager | None = None,
    self_review: OnlineSelfReviewEngine | None = None,
) -> None:
    """Run OpeningQuoteSniper against Kalshi (DRY-RUN by default, or LIVE with RSA signing)."""
    config.validate_live_authorization(has_credentials=credentials.is_configured)
    if is_daily_series(series_or_station):
        await run_daily_snipe(
            series_ticker=series_or_station,
            explicit_event_id=explicit_event_id,
            polls=polls,
            poll_interval=poll_interval,
            credentials=credentials,
            config=config,
            cancel_resting=cancel_resting,
            shared_risk_manager=shared_risk_manager,
        )
        return
    station = resolve_station(series_or_station)
    adapter = KalshiAdapter(
        credentials=credentials,
        dry_run=config.is_dry_run,
        fee_model=KalshiFeeModel(),
        poll_interval_seconds=poll_interval,
        max_polls=max(1, polls),
    )

    await adapter.connect()
    try:
        balance_usd: float | None = None
        if credentials.is_configured:
            try:
                balance_usd = await adapter.fetch_balance()
                print(f"Kalshi Account Cash Balance: ${balance_usd:,.2f}")
            except Exception as exc:
                logger.warning("Balance fetch skipped: %s", exc)

        event_id = explicit_event_id.strip().upper()
        if not event_id:
            open_events = await adapter.fetch_open_events_for_series(station.kalshi_hourly_series)
            if not open_events:
                raise RuntimeError(
                    f"No open Kalshi hourly ladder events found for series "
                    f"'{station.kalshi_hourly_series}'."
                )
            event_id = open_events[0]

        rungs = await adapter.fetch_event_rungs(event_id)
        if not rungs:
            raise RuntimeError(f"No open threshold rungs found for Kalshi event '{event_id}'.")

        open_time = rungs[0].open_time or datetime.now(UTC)
        target_time = rungs[0].close_time or (open_time + timedelta(hours=1))

        weather_feed = PublicNOAAWeatherFeed()
        feature_snap, nbm_adapter = await weather_feed.fetch_snapshot_and_benchmark(
            station_id=station.station_id,
            event_id=event_id,
            target_time=target_time,
        )

        builder = DisagreementFeatureBuilder()
        feat_vec = builder.transform_one(feature_snap)
        feat_dict = builder.to_feature_dict(feature_snap)
        regime = classify_weather_regime(
            hrrr_delta=feat_dict["baseline_implied_delta"],
            lag_1_change=feat_dict["lag_1_change"],
        )

        review = self_review
        if review is None:
            review = OnlineSelfReviewEngine()
            review.refresh(Path("live_trades.jsonl"), Path("live_feature_archive.jsonl"))
        raw_nbm_mean = nbm_adapter.mean
        bias_shift = review.bias_shift_f(station.station_id, regime)
        if abs(bias_shift) >= 0.05:
            nbm_adapter = GaussianBenchmarkAdapter(
                mean=round(raw_nbm_mean + bias_shift, 2),
                std=nbm_adapter.std,
                continuity_correction=nbm_adapter.continuity_correction,
                source_name=nbm_adapter.source_name,
            )

        ref_val = round(float(feature_snap.live.actual_value), 2)
        live_deltas = [round(r.threshold - ref_val, 4) for r in rungs]

        dist_nbm = nbm_adapter.to_distribution(
            event_id=event_id,
            reference_value=ref_val,
            deltas=live_deltas,
        )

        if benchmark_only:
            hrrr_adj_mean = (
                feature_snap.baseline.target_value_forecast
                + 0.35 * feat_dict["disagreement_value"]
                + bias_shift
            )
            dist_hrrr = GaussianBenchmarkAdapter(
                mean=hrrr_adj_mean,
                std=1.0,
                source_name="noaa_hrrr_disagreement",
            ).to_distribution(event_id=event_id, reference_value=ref_val, deltas=live_deltas)
            ensemble = LogOddsEnsemble(weights={"hrrr": 0.60, "benchmark": 0.40})
            blended_dist = ensemble.blend_distributions(
                {"hrrr": dist_hrrr, "benchmark": dist_nbm}
            )
            mode_label = "LIVE NOAA (HRRR + NBM)"
        else:
            hist_snaps, hist_deltas, hist_nbm_means = await fetch_historical_training_samples(
                station_id=station.station_id,
                days=history_days,
            )
            settled_map = await fetch_settled_kalshi_hourly_values(station.kalshi_hourly_series)
            arch_snaps, arch_deltas, arch_nbms = load_settled_archive_samples(
                Path("live_feature_archive.jsonl"),
                station_id=station.station_id,
                settled_by_hour=settled_map,
            )
            if arch_snaps:
                # Replace matching calendar hours with real point-in-time archived snapshots
                merged = {
                    s.target_time.replace(minute=0, second=0, microsecond=0): (s, d, n)
                    for s, d, n in zip(hist_snaps, hist_deltas, hist_nbm_means, strict=True)
                }
                for s, d, n in zip(arch_snaps, arch_deltas, arch_nbms, strict=True):
                    merged[s.target_time.replace(minute=0, second=0, microsecond=0)] = (s, d, n)
                ordered = [merged[k] for k in sorted(merged)]
                hist_snaps = [x[0] for x in ordered]
                hist_deltas = [x[1] for x in ordered]
                hist_nbm_means = [x[2] for x in ordered]
            if len(hist_snaps) < 80:
                raise RuntimeError(
                    f"Insufficient historical NOAA/METAR samples ({len(hist_snaps)}) for {station.station_id}"
                )
            X_hist = builder.transform_batch(hist_snaps)
            y_hist = np.asarray(hist_deltas, dtype=np.float64)
            refs_hist = np.array([s.live.actual_value for s in hist_snaps], dtype=np.float64)
            nbm_hist = np.asarray(hist_nbm_means, dtype=np.float64)

            split = int(0.80 * len(hist_snaps))
            ladder_model = LadderXGBModel(
                deltas=live_deltas, xgb_params={"n_estimators": 80, "max_depth": 3}
            ).fit(X_hist[:split], y_hist[:split])
            nn_model = LadderMLPModel(deltas=live_deltas, epochs=45, batch_size=32).fit(
                X_hist[:split], y_hist[:split]
            )

            val_surv_l = ladder_model.predict_survival(X_hist[split:])
            val_surv_n = nn_model.predict_survival(X_hist[split:])
            val_surv_b = NBMStationBulletinParser.batch_survival_from_normal(
                means=nbm_hist[split:],
                stds=np.full(len(hist_snaps) - split, 1.5, dtype=np.float64),
                reference_values=refs_hist[split:],
                deltas=live_deltas,
            )
            ensemble = LogOddsEnsemble.fit_weights(
                {"ladder": val_surv_l, "nn": val_surv_n, "benchmark": val_surv_b},
                deltas=live_deltas,
                realized_deltas=y_hist[split:],
                objective="crps",
            ).calibrate_temperature(
                {"ladder": val_surv_l, "nn": val_surv_n, "benchmark": val_surv_b},
                deltas=live_deltas,
                realized_deltas=y_hist[split:],
            )
            dist_ladder = ladder_model.predict_distribution(
                feat_vec, event_id=event_id, reference_value=ref_val
            )
            dist_nn = nn_model.predict_distribution(
                feat_vec, event_id=event_id, reference_value=ref_val
            )
            blended_dist = ensemble.blend_distributions(
                {"ladder": dist_ladder, "nn": dist_nn, "benchmark": dist_nbm}
            )
            mode_label = f"{history_days}D METRO-INDEX XGB+MLP+NBM"

        append_live_forecast_archive(
            Path("live_feature_archive.jsonl"),
            event_id=event_id,
            station_id=station.station_id,
            snapshot=feature_snap,
            nbm_mean=raw_nbm_mean,
            nbm_std=nbm_adapter.std,
            distribution=blended_dist,
        )

        blocked_sides = review.blocked_sides_for(station.station_id, regime)
        mode_tag = "DRY-RUN" if config.is_dry_run else "LIVE REAL MONEY"
        print(
            f"=== Kalshi Sniper ({mode_tag} | {config.execution_style.value.upper()} | {mode_label}) ==="
        )
        print(
            f"Event: {event_id} | Metro: {station.station_id} ({len(station.index_stations)} stns) "
            f"| Index={ref_val:.2f}°F | NBM={nbm_adapter.mean:.2f}°F | Regime={regime} "
            f"| Bias={bias_shift:+.2f}°F"
        )
        if blocked_sides:
            b_txt = "; ".join(f"{s.value}: {r}" for s, r in blocked_sides.items())
            print(f"Active Guardrails: {b_txt}")

        local_rm = RiskManager(limits=config.risk_limits)
        if shared_risk_manager is not None and shared_risk_manager.kill_switch_triggered:
            local_rm.trigger_kill_switch(
                shared_risk_manager.kill_switch_reason or "Portfolio kill switch active"
            )
        sniper = OpeningQuoteSniper(adapter=adapter, config=config, risk_manager=local_rm)
        if balance_usd is not None:
            sniper.risk_manager.set_bankroll(balance_usd)
        if not config.is_dry_run:
            if cancel_resting:
                cancelled = await adapter.cancel_all(event_id=event_id)
                if cancelled:
                    print(f"Cancelled {cancelled} pre-existing resting order(s) on {event_id}")
            else:
                resting_ord = await adapter.fetch_resting_orders(event_id=event_id)
                if resting_ord:
                    sniper.risk_manager.seed_existing_positions(event_id, resting_ord)
                    print(f"Existing Resting Orders ({event_id}): {resting_ord}")
            existing_pos = await adapter.fetch_positions(event_id=event_id)
            if existing_pos:
                sniper.risk_manager.seed_existing_positions(event_id, existing_pos)
                print(f"Existing Kalshi Positions ({event_id}): {existing_pos}")

        sniper.precache_forecast(
            event_id=event_id,
            rungs=rungs,
            open_time=open_time,
            distribution=blended_dist,
            blocked_sides=blocked_sides,
        )
        summary = await sniper.run_event(event_id)

        print(
            f"Quotes processed: {summary.updates_processed} | "
            f"Orders: {len(summary.fills)} | "
            f"Kill switch: {summary.kill_switch_triggered}"
        )
        for fill in summary.fills:
            tag = "PAPER" if fill.is_dry_run else "LIVE"
            rest_note = f" (resting={fill.resting_quantity})" if fill.resting_quantity > 0 else ""
            print(
                f"  [{tag}] {fill.market_id} | {fill.side.value:8s} | qty={fill.filled_quantity:3d}{rest_note} "
                f"@ {fill.average_price:.2f} | fee=${fill.fee_usd:.2f} | status={fill.status.value}"
            )
        if not config.is_dry_run and summary.fills:
            logged = append_trade_fills(
                Path("live_trades.jsonl"),
                event_id=event_id,
                station_id=station.station_id,
                fills=summary.fills,
                regime=regime,
            )
            if logged:
                print(f"Logged {logged} live fill(s) to live_trades.jsonl")
    finally:
        await adapter.disconnect()


async def run_live_daemon(
    series_list: list[str],
    polls: int,
    poll_interval: float,
    benchmark_only: bool,
    history_days: int,
    cycle_seconds: float,
    max_cycles: int,
    credentials: KalshiCredentials,
    config: SniperConfig,
    overnight_only: bool = False,
    open_snipe_only: bool = False,
) -> None:
    """Autonomous 24/7 multi-city sniper & dynamic maker-quote daemon for local Apple Silicon."""
    config.validate_live_authorization(has_credentials=credentials.is_configured)
    trade_log_path = Path("live_trades.jsonl")
    archive_path = Path("live_feature_archive.jsonl")
    shared_rm = RiskManager(limits=config.risk_limits)
    self_review = OnlineSelfReviewEngine()

    # In daemon mode, quotes stay resting across the cycle and are cancelled/replaced next cycle
    daemon_config = config.model_copy(update={"maker_ttl_seconds": 0.0})
    cycle = 0

    print(
        f"=== Starting Kalshi Autonomous Daemon ({'DRY-RUN' if config.is_dry_run else 'LIVE'}) ===\n"
        f"Series: {', '.join(series_list)} | Style: {daemon_config.execution_style.value.upper()} "
        f"| Cycle: {cycle_seconds:.0f}s | Daily Max Loss: ${config.risk_limits.daily_max_loss_usd:.2f}"
    )

    while max_cycles <= 0 or cycle < max_cycles:
        cycle += 1
        cycle_start = datetime.now(UTC)
        print(f"\n--- Daemon Cycle #{cycle} @ {cycle_start.isoformat()} ---")

        # 1. Reconcile any newly settled trades & enforce portfolio daily max-loss kill switch
        newly_settled = await reconcile_settled_trades(
            trade_log_path, base_url=credentials.base_url
        )
        for rec in newly_settled:
            pnl = float(rec.get("realized_pnl_usd", 0.0))
            shared_rm.record_realized_pnl(pnl)
            outcome_str = "WIN" if rec.get("won") else "LOSS"
            print(
                f"  [SETTLED {outcome_str}] {rec.get('market_id')} | "
                f"exp={rec.get('expiration_value')} | pnl=${pnl:+.2f}"
            )

        self_review.refresh(trade_log_path, archive_path)
        print(f"  {self_review.format_digest()}")

        if trade_log_path.exists():
            stats = summarize_trade_log(trade_log_path)
            if stats.settled_trades > 0:
                wr = 100.0 * stats.wins / stats.settled_trades
                print(
                    f"  Ledger: {stats.settled_trades} settled ({stats.wins}W/{stats.losses}L = {wr:.1f}%) "
                    f"| Net Realized P&L: ${stats.realized_pnl_usd:+.2f}"
                )

        if shared_rm.kill_switch_triggered:
            print(f"CRITICAL: {shared_rm.kill_switch_reason} — cancelling all resting orders.")
            if not daemon_config.is_dry_run:
                cleanup = KalshiAdapter(credentials=credentials, dry_run=False)
                await cleanup.connect()
                try:
                    await cleanup.cancel_all()
                finally:
                    await cleanup.disconnect()
            break

        # 2. Avoid quoting stale orders in the final 4 minutes before `:00` hourly close
        minute_of_hour = cycle_start.minute
        sec_of_hour = minute_of_hour * 60 + cycle_start.second
        in_blackout = minute_of_hour >= 56
        in_overnight = 2 <= cycle_start.hour < 12
        in_open_snipe = sec_of_hour <= 90

        for series in series_list:
            if not is_daily_series(series):
                if overnight_only and not in_overnight:
                    print(
                        f"  Skipping hourly {series} (outside 02:00-12:00 UTC overnight window)"
                    )
                    continue
                if open_snipe_only and not in_open_snipe:
                    print(f"  Skipping hourly {series} (outside :00:00-:01:30 open-snipe window)")
                    continue
            if in_blackout and not is_daily_series(series):
                if not daemon_config.is_dry_run:
                    cleanup = KalshiAdapter(credentials=credentials, dry_run=False)
                    await cleanup.connect()
                    try:
                        st = resolve_station(series)
                        evs = await cleanup.fetch_open_events_for_series(st.kalshi_hourly_series)
                        if evs:
                            c_num = await cleanup.cancel_all(event_id=evs[0])
                            if c_num:
                                print(f"  End-of-hour cleanup: cancelled {c_num} order(s) on {evs[0]}")
                    except Exception as exc:
                        logger.warning("Cleanup warning for %s: %s", series, exc)
                    finally:
                        await cleanup.disconnect()
                continue

            try:
                await run_live_snipe(
                    series_or_station=series,
                    explicit_event_id="",
                    polls=polls,
                    poll_interval=poll_interval,
                    benchmark_only=benchmark_only,
                    history_days=history_days,
                    credentials=credentials,
                    config=daemon_config,
                    cancel_resting=True,
                    shared_risk_manager=shared_rm,
                    self_review=self_review,
                )
            except Exception as exc:
                logger.warning("Daemon cycle error on %s: %s", series, exc)

        if max_cycles > 0 and cycle >= max_cycles:
            break

        now_utc = datetime.now(UTC)
        # Wake right after `:00:05` if the next top-of-hour market open is sooner than cycle_seconds
        next_hour = (now_utc + timedelta(hours=1)).replace(minute=0, second=5, microsecond=0)
        sec_to_next_hour = (next_hour - now_utc).total_seconds()
        elapsed = (now_utc - cycle_start).total_seconds()
        sleep_sec = max(15.0, min(cycle_seconds - elapsed, sec_to_next_hour))
        print(f"Sleeping {sleep_sec:.1f}s until next scan (or :00:05 top-of-hour open)...")
        await asyncio.sleep(sleep_sec)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = _build_parser().parse_args()

    mode = TradingMode.DRY_RUN if args.dry_run else TradingMode.LIVE
    is_kalshi_live_cmd = args.command in {"live-dry-run", "live-snipe", "live-daemon"}
    is_real_kalshi_exec = args.command in {"live-snipe", "live-daemon"}
    snipe_window = args.snipe_window if is_kalshi_live_cmd else 900.0
    max_event_lots = max(args.max_lots * 5, 500) if args.max_lots >= 100 else max(args.max_lots * 2, args.max_lots)
    min_exec_price = (
        args.min_price if args.min_price is not None else (0.30 if is_real_kalshi_exec else 0.02)
    )
    max_exec_price = (
        args.max_price if args.max_price is not None else (0.70 if is_real_kalshi_exec else 0.98)
    )
    max_edge_cap = (
        args.max_net_edge if args.max_net_edge is not None else (0.22 if is_real_kalshi_exec else 1.0)
    )
    mkt_prior_w = (
        args.market_prior_weight
        if args.market_prior_weight is not None
        else (0.45 if is_real_kalshi_exec else 0.0)
    )
    p_floor = 0.04 if is_real_kalshi_exec else 0.0
    p_ceil = 0.96 if is_real_kalshi_exec else 1.0
    kelly_frac = (
        args.kelly_fraction
        if args.kelly_fraction is not None
        else (0.25 if is_real_kalshi_exec else 0.0)
    )
    limits = RiskLimits(
        max_lots_per_trade=args.max_lots,
        max_lots_per_rung=args.max_lots,
        max_fills_per_rung=1 if is_real_kalshi_exec else 0,
        max_lots_per_event=max_event_lots,
        max_notional_per_event_usd=args.max_notional_per_event,
        daily_max_loss_usd=args.daily_max_loss,
        min_net_edge=args.min_net_edge,
        max_net_edge=max_edge_cap,
        min_executable_price=min_exec_price,
        max_executable_price=max_exec_price,
        market_prior_weight=mkt_prior_w,
        prob_floor=p_floor,
        prob_ceil=p_ceil,
        kelly_fraction=kelly_frac,
        snipe_window_seconds=snipe_window,
    )
    eff_style = (
        ExecutionStyle(args.execution_style)
        if args.execution_style is not None
        else (ExecutionStyle.MAKER if args.command == "live-daemon" else ExecutionStyle.TAKER)
    )
    config = SniperConfig(
        exchange=ExchangeName.KALSHI if is_kalshi_live_cmd else (
            ExchangeName.PAPER if mode == TradingMode.DRY_RUN else ExchangeName.KALSHI
        ),
        mode=mode,
        confirm_live_trading=(args.confirm_live_trading == LIVE_TRADING_CONFIRMATION_PHRASE),
        live_confirmation_phrase=args.confirm_live_trading,
        execution_style=eff_style,
        maker_ttl_seconds=args.maker_ttl,
        risk_limits=limits,
    )

    creds = KalshiCredentials.from_env() if is_real_kalshi_exec else KalshiCredentials()
    if mode == TradingMode.LIVE:
        config.validate_live_authorization(has_credentials=creds.is_configured)

    if args.command == "backtest":
        run_synthetic_backtest(n_events=args.events, risk_limits=limits)
    elif args.command == "snipe-demo":
        asyncio.run(run_snipe_demo(config))
    elif args.command == "live-dry-run":
        asyncio.run(
            run_live_dry_run(
                series_or_station=args.series,
                explicit_event_id=args.event_id,
                polls=args.polls,
                poll_interval=args.poll_interval,
                benchmark_only=args.benchmark_only,
                config=config,
            )
        )
    elif args.command == "live-daemon":
        series_items = [s.strip() for s in args.series_list.split(",") if s.strip()]
        asyncio.run(
            run_live_daemon(
                series_list=series_items,
                polls=max(1, args.polls),
                poll_interval=args.poll_interval,
                benchmark_only=args.benchmark_only,
                history_days=args.history_days,
                cycle_seconds=args.cycle_seconds,
                max_cycles=args.max_cycles,
                credentials=creds,
                config=config,
                overnight_only=args.overnight_only,
                open_snipe_only=args.open_snipe_only,
            )
        )
    else:
        asyncio.run(
            run_live_snipe(
                series_or_station=args.series,
                explicit_event_id=args.event_id,
                polls=args.polls,
                poll_interval=args.poll_interval,
                benchmark_only=args.benchmark_only,
                history_days=args.history_days,
                credentials=creds,
                config=config,
                cancel_resting=args.cancel_resting,
            )
        )


if __name__ == "__main__":
    main()
