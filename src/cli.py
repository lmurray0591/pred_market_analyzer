"""Command-line interface with --dry-run enabled by default and explicit live safety gating."""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from src.backtest.engine import (
    EventDrivenBacktester,
    HistoricalEventReplay,
    build_synthetic_opening_books,
)
from src.data.daily_feeds import OpenMeteoMultiModelDailyClient
from src.data.features import DisagreementFeatureBuilder
from src.data.feeds import SyntheticWeatherGenerator
from src.data.historical import HistoricalDatasetBuilder
from src.data.live_feeds import (
    AviationWeatherMETARClient,
    IEMFiveMinuteASOSClient,
    PublicNOAAWeatherFeed,
    resolve_station,
)
from src.data.quality import ShadowAuditLogger, validate_feature_snapshot
from src.data.shadow_eval import evaluate_shadow_log_file
from src.models.daily import (
    DEFAULT_DAILY_DELTAS,
    DailyTargetType,
    apply_intraday_extreme_truncation,
)
from src.execution.adapter import KalshiAdapter, KalshiCredentials, PaperExchangeAdapter
from src.execution.edge import EdgeCalculator, KalshiFeeModel
from src.execution.risk import RiskManager
from src.execution.sniper import OpeningQuoteSniper
from src.models.base import DEFAULT_DELTAS
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMStationBulletinParser
from src.models.ensemble import DEFAULT_ENSEMBLE_WEIGHTS, LogOddsEnsemble, evaluate_calibration
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.models.persistence import (
    load_station_bundle,
    save_station_bundle,
    train_station_bundle,
)
from src.schemas import (
    LIVE_TRADING_CONFIRMATION_PHRASE,
    ExchangeName,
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
        choices=[
            "backtest",
            "snipe-demo",
            "live-dry-run",
            "live-snipe",
            "daily-dry-run",
            "train-station",
            "train-daily",
            "evaluate-shadow",
        ],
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
            "Enable LIVE trading mode for live-snipe (requires KALSHI_API_KEY_ID, "
            "KALSHI_PRIVATE_KEY_PATH/PEM, and "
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
        "--max-lots",
        type=int,
        default=100,
        help="Maximum contracts per trade/rung (default: 100).",
    )
    parser.add_argument(
        "--max-notional-per-event",
        type=float,
        default=250.0,
        help="Maximum gross notional exposure per event in USD (default: 250.0).",
    )
    parser.add_argument(
        "--max-worst-case-loss",
        type=float,
        default=None,
        help="Optional correlated PMF worst-case loss cap per event in USD (e.g. 50.0).",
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
        default=None,
        help=(
            "Snipe window in seconds from market open "
            "(default: 180s for live-snipe, 3600s for live-dry-run/daily-dry-run, 900s otherwise)."
        ),
    )
    parser.add_argument(
        "--max-rungs-per-event",
        type=int,
        default=None,
        help="Maximum distinct rungs traded per event (default: 1 for live-snipe, unlimited otherwise).",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=None,
        help="Minimum executable YES price (default: 0.25 for live-snipe, 0.02 otherwise).",
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Maximum executable YES price (default: 0.75 for live-snipe, 0.98 otherwise).",
    )
    parser.add_argument(
        "--require-two-sided",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reject one-sided stub orderbooks (default: True for live-snipe, False otherwise).",
    )
    parser.add_argument(
        "--max-obs-age-minutes",
        type=float,
        default=None,
        help=(
            "Maximum weather observation age in minutes for data quality gate "
            "(default: 15.0 for live-snipe, 75.0 otherwise)."
        ),
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        default=False,
        help="In live-dry-run, forecast purely from live NOAA NBM + HRRR without demo XGB/MLP.",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory for saving/loading trained per-station model bundles (default: models).",
    )
    parser.add_argument(
        "--start-date",
        default="",
        help=(
            "Historical start date (YYYY-MM-DD) for train-station "
            "(default: 365 days ago; 2-3 years recommended)."
        ),
    )
    parser.add_argument(
        "--end-date",
        default="",
        help="Historical end date (YYYY-MM-DD) for train-station (default: yesterday).",
    )
    parser.add_argument(
        "--recency-half-life-days",
        type=float,
        default=365.0,
        help="Exponential recency decay half-life in days for train-station (default: 365.0).",
    )
    parser.add_argument(
        "--shadow-log",
        default="logs/shadow_audit.jsonl",
        help=(
            "JSONL path to log live forecasts, Kalshi L2 quotes, and signals "
            "(set empty string '' to disable)."
        ),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=False,
        help="Train station bundle on SyntheticWeatherGenerator instead of live IEM/Open-Meteo.",
    )
    return parser


def resolve_cli_runtime_settings(args: argparse.Namespace) -> tuple[RiskLimits, float]:
    """Resolve command-aware RiskLimits and max observation age (tight defaults for live-snipe)."""
    is_live_snipe = args.command == "live-snipe"
    if args.snipe_window is not None:
        snipe_window = float(args.snipe_window)
    elif is_live_snipe:
        snipe_window = 180.0
    elif args.command in ("live-dry-run", "daily-dry-run"):
        snipe_window = 3600.0
    else:
        snipe_window = 900.0

    max_rungs_per_event = (
        args.max_rungs_per_event
        if args.max_rungs_per_event is not None
        else (1 if is_live_snipe else None)
    )
    min_price = float(args.min_price) if args.min_price is not None else (0.25 if is_live_snipe else 0.02)
    max_price = float(args.max_price) if args.max_price is not None else (0.75 if is_live_snipe else 0.98)
    require_two_sided = (
        bool(args.require_two_sided) if args.require_two_sided is not None else is_live_snipe
    )
    max_obs_age_minutes = (
        float(args.max_obs_age_minutes)
        if args.max_obs_age_minutes is not None
        else (15.0 if is_live_snipe else 75.0)
    )

    limits = RiskLimits(
        max_lots_per_trade=args.max_lots,
        max_lots_per_rung=args.max_lots,
        max_lots_per_event=max(args.max_lots * 5, 500),
        max_notional_per_event_usd=args.max_notional_per_event,
        max_event_worst_case_loss_usd=args.max_worst_case_loss,
        daily_max_loss_usd=args.daily_max_loss,
        min_net_edge=args.min_net_edge,
        snipe_window_seconds=snipe_window,
        min_executable_price=min_price,
        max_executable_price=max_price,
        require_two_sided_book=require_two_sided,
        max_rungs_per_event=max_rungs_per_event,
    )
    return limits, max_obs_age_minutes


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


async def run_train_station(
    series_or_station: str,
    start_date_str: str,
    end_date_str: str,
    model_dir: str | Path,
    use_synthetic: bool = False,
    n_synthetic_events: int = 360,
    recency_half_life_days: float | None = 365.0,
) -> None:
    """Fetch historical (or synthetic) data, train a calibrated StationModelBundle, and save."""
    station = resolve_station(series_or_station)
    if use_synthetic:
        synth = SyntheticWeatherGenerator(station_id=station.station_id, seed=42).generate(
            n_events=n_synthetic_events
        )
        snapshots = synth.snapshots
        realized_deltas = synth.realized_deltas
        benchmark_means = synth.benchmark_means
        benchmark_stds = synth.benchmark_stds
        data_source = f"synthetic ({len(snapshots)} events)"
    else:
        today_utc = datetime.now(UTC).date()
        end_d = (
            date.fromisoformat(end_date_str) if end_date_str else (today_utc - timedelta(days=1))
        )
        start_d = (
            date.fromisoformat(start_date_str) if start_date_str else (end_d - timedelta(days=365))
        )
        hist_builder = HistoricalDatasetBuilder()
        dataset = await hist_builder.build(station.station_id, start_date=start_d, end_date=end_d)
        snapshots = dataset.snapshots
        realized_deltas = dataset.realized_deltas
        benchmark_means = dataset.benchmark_means
        benchmark_stds = dataset.benchmark_stds
        data_source = f"IEM ASOS + Open-Meteo archive ({start_d} to {end_d}, {len(snapshots)} hrs)"

    bundle = train_station_bundle(
        station_id=station.station_id,
        snapshots=snapshots,
        realized_deltas=realized_deltas,
        benchmark_means=benchmark_means,
        benchmark_stds=benchmark_stds,
        recency_half_life_days=recency_half_life_days,
    )
    saved_path = save_station_bundle(bundle, model_dir)
    pit = bundle.metadata.get("oof_pit", {})
    print(f"=== Trained Per-Station Model Bundle: {station.station_id} ===")
    print(f"Source      : {data_source}")
    print(f"Saved to    : {saved_path}")
    print(
        f"XGB Temp    : {bundle.ladder_model.temperature:.3f} | "
        f"Param SigmaScale: {bundle.metadata.get('parametric_sigma_scale')} | "
        f"MLP Epoch: {bundle.nn_model.best_epoch_}"
    )
    print(
        f"OOF Brier   : {bundle.metadata['oof_brier']:.4f} "
        f"(NBM={bundle.metadata['oof_nbm_brier']:.4f}, "
        f"BSS={bundle.metadata['oof_bss_vs_nbm']:+.3f}) | "
        f"CRPS: {bundle.metadata['oof_crps']:.4f} | "
        f"ECE: {bundle.metadata['oof_ece']:.4f}"
    )
    if isinstance(pit, dict) and pit:
        print(
            f"OOF PIT     : status={pit.get('status')} | mean={pit.get('pit_mean')} | "
            f"std={pit.get('pit_std')} (ideal={pit.get('ideal_std')}) | "
            f"L1={pit.get('uniformity_l1_error')}"
        )
    if bundle.metadata.get("oof_regime_metrics"):
        print(f"Regime OOF  : {bundle.metadata['oof_regime_metrics']}")
    print(f"Weights     : {bundle.ensemble.weights}")
    if bundle.ensemble.regime_weights:
        print(f"Regimes     : {bundle.ensemble.regime_weights}")


async def _run_kalshi_hourly_session(
    series_or_station: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    benchmark_only: bool,
    config: SniperConfig,
    model_dir: str | Path = "models",
    shadow_log_path: str | Path | None = "logs/shadow_audit.jsonl",
    credentials: KalshiCredentials | None = None,
    allow_live: bool = False,
    max_observation_age_minutes: float | None = None,
) -> None:
    """Run OpeningQuoteSniper on live NOAA + Kalshi hourly ladders (DRY-RUN or LIVE)."""
    is_live = not config.is_dry_run
    if is_live and not allow_live:
        raise PermissionError("live-dry-run command is restricted to DRY-RUN paper trading mode")

    creds = credentials or (KalshiCredentials.from_env() if is_live else KalshiCredentials())
    config.validate_live_authorization(has_credentials=creds.is_configured)

    station = resolve_station(series_or_station)
    if is_live:
        try:
            load_station_bundle(station.station_id, model_dir)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Refusing LIVE trading for {station.station_id} without a trained model bundle "
                f"in '{model_dir}/{station.station_id}'. Run "
                f"`pred-market-sniper train-station --series {station.station_id}` first."
            ) from exc

    adapter = KalshiAdapter(
        credentials=creds,
        dry_run=not is_live,
        fee_model=KalshiFeeModel(),
        poll_interval_seconds=poll_interval,
        max_polls=max(1, polls),
    )

    await adapter.connect()
    try:
        if is_live:
            balance_usd = await adapter.fetch_balance_usd()
            print(
                f"=== [LIVE MODE ENABLED] Kalshi Cash Balance: ${balance_usd:,.2f} | "
                f"Caps: max_lots={config.risk_limits.max_lots_per_trade}, "
                f"max_notional=${config.risk_limits.max_notional_per_event_usd:.2f}, "
                f"worst_case_cap={config.risk_limits.max_event_worst_case_loss_usd}, "
                f"min_edge={config.risk_limits.min_net_edge:.1%} ==="
            )

        event_id = explicit_event_id.strip().upper()
        rungs = []
        if not event_id:
            open_events = await adapter.fetch_open_events_for_series(station.kalshi_hourly_series)
            if not open_events:
                raise RuntimeError(
                    f"No open Kalshi hourly ladder events found for series "
                    f"'{station.kalshi_hourly_series}'."
                )
            now_utc = datetime.now(UTC)
            for candidate_event in open_events:
                candidate_rungs = await adapter.fetch_event_rungs(candidate_event)
                if not candidate_rungs:
                    continue
                close_t = candidate_rungs[0].close_time
                if close_t is not None and close_t <= now_utc + timedelta(seconds=30):
                    continue
                event_id = candidate_event
                rungs = candidate_rungs
                break
            if not event_id or not rungs:
                raise RuntimeError(
                    f"No active future threshold rungs found for Kalshi series "
                    f"'{station.kalshi_hourly_series}' (checked {open_events})."
                )
        else:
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

        # Pre-inference data quality gate (staleness, physical bounds, sensor jump sanity)
        quality = validate_feature_snapshot(
            feature_snap,
            max_observation_age_minutes=max_observation_age_minutes,
        )
        if not quality.passed:
            logger.error(
                "Data quality gate FAILED for %s (%s): %s",
                station.station_id,
                event_id,
                "; ".join(quality.issues),
            )
            raise RuntimeError(
                f"Refusing to trade on failed weather data quality gate: {quality.issues}"
            )

        builder = DisagreementFeatureBuilder()
        feat_dict = builder.to_feature_dict(feature_snap)

        # Preserve full T-group precision on live.actual_value; map exact deltas to Kalshi strikes
        ref_val = float(feature_snap.live.actual_value)
        live_deltas = [float(r.threshold - ref_val) for r in rungs]

        dist_nbm = nbm_adapter.to_distribution(
            event_id=event_id,
            reference_value=ref_val,
            deltas=live_deltas,
        )

        dist_ladder: ForecastDistribution | None = None
        dist_nn: ForecastDistribution | None = None

        trained_bundle = None
        if not benchmark_only:
            try:
                trained_bundle = load_station_bundle(station.station_id, model_dir)
            except FileNotFoundError:
                trained_bundle = None

        if trained_bundle is not None:
            blended_dist, dist_ladder, dist_nn, dist_nbm = trained_bundle.predict_for_snapshot(
                snapshot=feature_snap,
                target_deltas=live_deltas,
                benchmark_adapter=nbm_adapter,
                builder=builder,
            )
            regime = "day" if feat_dict.get("is_daytime", 0.0) >= 0.5 else "night"
            mode_label = (
                f"TRAINED {station.station_id} BUNDLE ({regime.upper()} REGIME) + LIVE NBM"
            )
        else:
            if not benchmark_only:
                logger.warning(
                    "No trained bundle found for %s in %s; using pure LIVE NOAA "
                    "(HRRR disagreement + NBM) instead of synthetic fallback. "
                    "Run `pred-market-sniper train-station --series %s` to train on real archives.",
                    station.station_id,
                    model_dir,
                    station.station_id,
                )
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

        print(f"=== Live Public Market & NOAA Feed Dry-Run ({mode_label}) ===")
        print(
            f"Station : {station.station_id} ({station.name}) | "
            f"Series: {station.kalshi_hourly_series}"
        )
        print(
            f"Event   : {event_id} | Open: {open_time.isoformat()} | "
            f"Close: {target_time.isoformat()}"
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
        initial_signals = []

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
            if sig is not None:
                initial_signals.append(sig)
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

        if shadow_log_path:
            ShadowAuditLogger(shadow_log_path).log_event_snapshot(
                snapshot=feature_snap,
                distribution=blended_dist,
                orderbooks=initial_snaps,
                signals=initial_signals,
                mode_label=mode_label,
                quality_result=quality,
            )

        # Stream live public Kalshi quotes through OpeningQuoteSniper reusing the warm HTTP/TLS pool
        risk_mgr = (
            RiskManager(limits=config.risk_limits, state_path="logs/risk_state_live.json")
            if is_live
            else RiskManager(limits=config.risk_limits)
        )
        sniper = OpeningQuoteSniper(adapter=adapter, config=config, risk_manager=risk_mgr)
        sniper.precache_forecast(
            event_id=event_id,
            rungs=rungs,
            open_time=open_time,
            distribution=blended_dist,
            observation_time=feature_snap.live.observed_at,
            live_temp_f=feature_snap.live.actual_value,
        )
        summary = await sniper.run_event(event_id, keep_connected=True)
    finally:
        await adapter.disconnect()

    mode_tag = "LIVE" if is_live else "DRY-RUN"
    fill_tag = "LIVE" if is_live else "PAPER"
    fill_label = "Live orders" if is_live else "Simulated fills"
    print(
        f"\n=== Sniper Session Summary ({mode_tag}) ===\n"
        f"Quotes processed: {summary.updates_processed} | "
        f"{fill_label}: {len(summary.fills)} | "
        f"Cross-rung arbs detected: {len(summary.final_cdf.arbitrage_violations)}"
    )
    for fill in summary.fills:
        print(
            f"  [{fill_tag}] {fill.market_id} | {fill.side.value:8s} | "
            f"status={fill.status.value:14s} | qty={fill.filled_quantity:3d} "
            f"@ {fill.average_price:.2f} | fee=${fill.fee_usd:.2f}"
        )


async def run_live_dry_run(
    series_or_station: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    benchmark_only: bool,
    config: SniperConfig,
    model_dir: str | Path = "models",
    shadow_log_path: str | Path | None = "logs/shadow_audit.jsonl",
    max_observation_age_minutes: float | None = None,
) -> None:
    """Run OpeningQuoteSniper strictly in DRY-RUN against live NOAA + Kalshi orderbook feeds."""
    await _run_kalshi_hourly_session(
        series_or_station=series_or_station,
        explicit_event_id=explicit_event_id,
        polls=polls,
        poll_interval=poll_interval,
        benchmark_only=benchmark_only,
        config=config,
        model_dir=model_dir,
        shadow_log_path=shadow_log_path,
        credentials=None,
        allow_live=False,
        max_observation_age_minutes=max_observation_age_minutes,
    )


async def run_live_snipe(
    series_or_station: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    benchmark_only: bool,
    config: SniperConfig,
    model_dir: str | Path = "models",
    shadow_log_path: str | Path | None = "logs/shadow_audit.jsonl",
    credentials: KalshiCredentials | None = None,
    max_observation_age_minutes: float | None = None,
) -> None:
    """Run OpeningQuoteSniper on live Kalshi hourly ladders (supports --live with RSA-PSS auth)."""
    await _run_kalshi_hourly_session(
        series_or_station=series_or_station,
        explicit_event_id=explicit_event_id,
        polls=polls,
        poll_interval=poll_interval,
        benchmark_only=benchmark_only,
        config=config,
        model_dir=model_dir,
        shadow_log_path=shadow_log_path,
        credentials=credentials,
        allow_live=True,
        max_observation_age_minutes=max_observation_age_minutes,
    )


async def run_evaluate_shadow(
    shadow_log_path: str | Path,
    contracts_per_signal: int = 1,
) -> None:
    """Score logged live shadow predictions against settled IEM ASOS METARs."""
    report = await evaluate_shadow_log_file(
        log_path=shadow_log_path,
        contracts_per_signal=contracts_per_signal,
    )
    print(f"=== Shadow Audit Evaluation ({shadow_log_path}) ===")
    print(
        f"Events  : {report.settled_events} settled / {report.total_logged_events} logged "
        f"({report.pending_events} pending)"
    )
    print(
        f"Signals : {report.signals_evaluated} triggered ({contracts_per_signal} ct/signal) | "
        f"Win Rate: {report.win_rate:.1%}"
    )
    print(
        f"P&L     : Gross ${report.gross_pnl_usd:+,.2f} | Fees ${report.total_fees_usd:,.2f} | "
        f"Net ${report.net_pnl_usd:+,.2f}"
    )
    if report.model_brier_score is not None and report.market_mid_brier_score is not None:
        bss_str = f"{report.bss_vs_market:+.3f}" if report.bss_vs_market is not None else "n/a"
        print(
            f"Brier   : Model={report.model_brier_score:.4f} | "
            f"Kalshi Mid={report.market_mid_brier_score:.4f} | BSS vs Market={bss_str}"
        )
    if report.disagreement_corr_pearson is not None:
        print(
            f"Disagree: Pearson r={report.disagreement_corr_pearson:+.4f} | "
            f"Spearman rho={report.disagreement_corr_spearman:+.4f}"
        )
    if report.per_station:
        print("\nPer-Station Breakdown:")
        for st_id, st in report.per_station.items():
            print(
                f"  {st_id}: events={st['events']} | signals={st['signals']} | "
                f"win={st['win_rate']:.1%} | net=${st['net_pnl_usd']:+,.2f} | "
                f"model_brier={st['model_brier']} vs mkt_brier={st['market_brier']}"
            )


async def run_daily_dry_run(
    series_or_station: str,
    explicit_event_id: str,
    polls: int,
    poll_interval: float,
    config: SniperConfig,
    shadow_log_path: str | Path | None = "logs/shadow_daily.jsonl",
    model_dir: str | Path = "models",
) -> None:
    """Run OpeningQuoteSniper in DRY-RUN on live Kalshi daily high bracket/threshold markets."""
    if not config.is_dry_run:
        raise PermissionError("daily-dry-run command is restricted to DRY-RUN paper trading mode")

    station = resolve_station(series_or_station)
    if station.daily_cli_station_id:
        station = resolve_station(station.daily_cli_station_id)
    daily_series = station.kalshi_daily_high_series or station.kalshi_hourly_series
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
            open_events = await adapter.fetch_open_events_for_series(
                daily_series, include_brackets=True
            )
            if not open_events:
                raise RuntimeError(
                    f"No open Kalshi daily ladder events found for series '{daily_series}'."
                )
            event_id = open_events[0]

        rungs = await adapter.fetch_event_rungs(event_id, include_brackets=True)
        if not rungs:
            raise RuntimeError(f"No open rungs/brackets found for Kalshi event '{event_id}'.")

        open_time = rungs[0].open_time or datetime.now(UTC)
        close_time = rungs[0].close_time or (open_time + timedelta(hours=12))
        import re as _re

        m_date = _re.search(r"-(\d{2})([A-Z]{3})(\d{2})$", event_id)
        if m_date:
            target_date = datetime.strptime(
                f"{m_date.group(1)}{m_date.group(2)}{m_date.group(3)}", "%y%b%d"
            ).date()
        else:
            target_date = (close_time - timedelta(hours=8)).date()

        try:
            metar = await AviationWeatherMETARClient().fetch_latest(station.station_id, hours=12)
        except Exception:
            metar = await IEMFiveMinuteASOSClient().fetch_latest(station.station_id)

        fcst = await OpenMeteoMultiModelDailyClient().fetch_daily_forecasts(
            station.station_id,
            target_date=target_date,
            target_type=DailyTargetType.DAILY_HIGH,
        )
        day_start_utc = close_time - timedelta(hours=24)
        today_vals: list[float] = []
        if metar.observed_at >= day_start_utc:
            today_vals.append(metar.actual_value)
        for lag_idx, lag_val in enumerate(metar.recent_values, start=1):
            if metar.observed_at - timedelta(hours=lag_idx) >= day_start_utc:
                today_vals.append(lag_val)
        obs_max_so_far = max(today_vals) if today_vals else metar.actual_value
        daily_snap = OpenMeteoMultiModelDailyClient.to_daily_snapshot(
            event_id=event_id,
            station=station,
            forecast=fcst,
            current_temp=metar.actual_value,
            observed_extreme_so_far=obs_max_so_far,
            hours_remaining_in_day=max(0.0, (close_time - datetime.now(UTC)).total_seconds() / 3600.0),
        )

        daily_model_dir = Path(model_dir) / f"{station.station_id}_daily"
        daily_pkl = daily_model_dir / "daily_pipeline.pkl"
        daily_meta_path = daily_model_dir / "metadata.json"
        if daily_pkl.exists():
            import pickle

            from src.data.daily_feeds import compute_weighted_daily_consensus

            with daily_pkl.open("rb") as f:
                daily_pipeline = pickle.load(f)
            emp_bias = daily_snap.cli_peak_bias_f
            emp_std = daily_snap.nbm_daily_std
            model_biases_f: dict[str, float] = {}
            model_weights: dict[str, float] = {}
            if daily_meta_path.exists():
                import json as _json

                meta = _json.loads(daily_meta_path.read_text(encoding="utf-8"))
                emp_bias = float(meta.get("empirical_cli_bias_f", emp_bias))
                emp_std = float(meta.get("empirical_residual_std_f", emp_std))
                raw_biases = meta.get("model_biases_f")
                raw_weights = meta.get("model_weights")
                if isinstance(raw_biases, dict):
                    model_biases_f = {str(k): float(v) for k, v in raw_biases.items()}
                if isinstance(raw_weights, dict):
                    model_weights = {str(k): float(v) for k, v in raw_weights.items()}

            updates: dict[str, float] = {
                "cli_peak_bias_f": abs(emp_bias),
                "nbm_daily_std": max(emp_std, daily_snap.nbm_daily_std),
            }
            if model_weights:
                w_mean, w_spread = compute_weighted_daily_consensus(
                    {
                        "ncep_hrrr_conus": fcst.hrrr_f,
                        "ncep_nbm_conus": fcst.nbm_f,
                        "ecmwf_ifs025": fcst.ecmwf_f,
                        "gfs_seamless": fcst.gfs_f,
                    },
                    model_biases_f=model_biases_f,
                    model_weights=model_weights,
                )
                updates["baseline_daily_forecast"] = w_mean
                updates["nbm_daily_std"] = max(emp_std, w_spread)

            daily_snap = daily_snap.model_copy(update=updates)
            blended_dist = daily_pipeline.predict_distribution(daily_snap, apply_truncation=True)
            adj_mean = daily_snap.baseline_daily_forecast + emp_bias
            model_tag = f"TRAINED DAILY ({daily_model_dir})"
        else:
            # CLI-bias-adjusted multi-model consensus normal + intraday T_max truncation
            ref_val = float(round(daily_snap.baseline_daily_forecast))
            adj_mean = daily_snap.baseline_daily_forecast + daily_snap.cli_peak_bias_f
            raw_dist = GaussianBenchmarkAdapter(
                mean=adj_mean,
                std=daily_snap.nbm_daily_std,
                continuity_correction=0.5,
                source_name="daily_multimodel_cli",
            ).to_distribution(
                event_id=event_id,
                reference_value=ref_val,
                deltas=list(DEFAULT_DAILY_DELTAS),
            )
            blended_dist = apply_intraday_extreme_truncation(
                raw_dist,
                observed_extreme=obs_max_so_far,
                target_type=DailyTargetType.DAILY_HIGH,
            )
            model_tag = "HRRR+NBM+ECMWF+GFS + CLI Bias + T_max Truncation"

        print(f"=== Live Daily High Dry-Run ({model_tag}) ===")
        print(f"Station : {station.station_id} ({station.name}) | Series: {daily_series}")
        print(f"Event   : {event_id} | Target Date: {target_date}")
        print(
            f"Live METAR : {metar.actual_value:.2f}°F | Obs Max So Far: {obs_max_so_far:.2f}°F"
        )
        print(
            f"Daily NWP  : HRRR={fcst.hrrr_f}°F | NBM={fcst.nbm_f}°F | "
            f"ECMWF={fcst.ecmwf_f}°F | GFS={fcst.gfs_f}°F | "
            f"Consensus+CLI={adj_mean:.2f}°F (std={daily_snap.nbm_daily_std:.2f}°F)"
        )

        initial_snaps: list[OrderbookSnapshot] = await asyncio.gather(
            *(adapter.fetch_orderbook(r.market_id, r.event_id, r.threshold) for r in rungs)
        )
        edge_calc = EdgeCalculator(fee_model=adapter.fee_model, risk_limits=config.risk_limits)
        daily_books: list[OrderbookSnapshot] = []
        raw_signals = []
        rung_rows: list[tuple[str, str, str, str, float | None, str]] = []

        for rung, snap in zip(rungs, initial_snaps, strict=True):
            snap_c = snap.model_copy(
                update={
                    "contract_type": rung.contract_type,
                    "upper_threshold": rung.upper_threshold,
                }
            )
            daily_books.append(snap_c)
            p_mod = blended_dist.prob_for_contract(
                contract_type=rung.contract_type,
                threshold=rung.threshold,
                upper_threshold=rung.upper_threshold,
            )
            if rung.contract_type.value == "between":
                lbl = f"{rung.threshold:3.0f}-{rung.upper_threshold:3.0f}°"
            elif rung.contract_type.value == "at_or_below":
                lbl = f"<={rung.threshold:4.0f}°"
            else:
                lbl = f">={rung.threshold:4.0f}°"

            bid_str = (
                f"{snap_c.best_bid:4.2f}({snap_c.best_bid_size:4d})"
                if snap_c.best_bid is not None
                else "    -     "
            )
            ask_str = (
                f"{snap_c.best_ask:4.2f}({snap_c.best_ask_size:4d})"
                if snap_c.best_ask is not None
                else "    -     "
            )
            sig = edge_calc.evaluate_rung(snap_c, p_mod) if p_mod is not None else None
            if sig is not None:
                raw_signals.append(sig)
            rung_rows.append((lbl, rung.market_id, bid_str, ask_str, p_mod, rung.market_id))

        max_rungs = config.risk_limits.max_rungs_per_event
        raw_signals.sort(key=lambda s: s.net_edge, reverse=True)
        daily_signals = raw_signals[: max(1, max_rungs)] if max_rungs is not None else raw_signals
        selected_by_mkt = {s.market_id: s for s in daily_signals}

        print(
            "\nContract       | Ticker                         |  Bid (Sz)  |  Ask (Sz)  | "
            "Model  | Signal"
        )
        print("-" * 96)
        for lbl, mkt_id, bid_str, ask_str, p_mod, _ in rung_rows:
            sig = selected_by_mkt.get(mkt_id)
            sig_str = (
                f"{sig.side.value.upper()} +{sig.net_edge:.1%} @ {sig.executable_price:.2f}"
                if sig is not None
                else "-"
            )
            print(
                f"{lbl:<14s} | {mkt_id:<30s} | {bid_str} | {ask_str} | "
                f"{_format_prob(p_mod)} | {sig_str}"
            )

        if shadow_log_path:
            from src.data.features import BaselineForecast, FeatureSnapshot

            shadow_snap = FeatureSnapshot(
                event_id=event_id,
                station_id=station.station_id,
                target_time=close_time,
                latitude=station.latitude,
                longitude=station.longitude,
                baseline=BaselineForecast(
                    source="daily_multimodel_cli",
                    issued_at=datetime.now(UTC),
                    current_value_forecast=daily_snap.baseline_daily_forecast,
                    target_value_forecast=adj_mean,
                    forecast_std=daily_snap.nbm_daily_std,
                ),
                live=metar,
            )
            ShadowAuditLogger(shadow_log_path).log_event_snapshot(
                snapshot=shadow_snap,
                distribution=blended_dist,
                orderbooks=daily_books,
                signals=daily_signals,
                mode_label="DAILY HIGH (HRRR+NBM+ECMWF+GFS + CLI Bias + T_max Truncation)",
                extra={
                    "market_type": "daily_high",
                    "target_date": target_date.isoformat(),
                    "obs_max_so_far": obs_max_so_far,
                },
            )
    finally:
        await adapter.disconnect()


async def run_train_daily(
    series_or_station: str,
    model_dir: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> None:
    """Train a per-station DailyWeatherForecastPipeline on NWS CLI + Open-Meteo archive."""
    import json as _json
    import pickle
    from datetime import date as _date

    from src.data.daily_feeds import fetch_historical_daily_dataset
    from src.models.daily import DailyWeatherForecastPipeline, NWSCLIBiasAdjuster
    from src.models.ensemble import brier_score, crps_discrete

    station = resolve_station(series_or_station)
    if station.daily_cli_station_id:
        station = resolve_station(station.daily_cli_station_id)

    end_d = _date.fromisoformat(end_date) if end_date else datetime.now(UTC).date() - timedelta(days=1)
    start_d = _date.fromisoformat(start_date) if start_date else _date(2024, 1, 1)

    print(
        f"[{station.station_id}] Fetching NWS CLI + Open-Meteo Historical Forecast "
        f"({start_d} to {end_d})...",
        flush=True,
    )
    dataset = await fetch_historical_daily_dataset(
        station.station_id,
        start_date=start_d,
        end_date=end_d,
    )
    print(
        f"[{station.station_id}] Loaded {len(dataset.snapshots)} days. "
        f"Evaluating holdout & fitting DailyWeatherForecastPipeline...",
        flush=True,
    )

    realized = np.asarray(dataset.realized_cli_highs, dtype=np.float64)
    adjuster = NWSCLIBiasAdjuster(default_high_bias_f=dataset.empirical_cli_bias_f)

    # Chronological 70/30 out-of-sample evaluation vs. raw multi-model Gaussian benchmark
    oof_metrics: dict[str, float | None] = {}
    if len(dataset.snapshots) >= 60:
        split = int(0.70 * len(dataset.snapshots))
        train_snaps = dataset.snapshots[:split]
        val_snaps = dataset.snapshots[split:]
        val_y = realized[split:]
        train_diffs = realized[:split] - np.array(
            [s.baseline_daily_forecast for s in train_snaps], dtype=np.float64
        )
        tr_bias = float(np.mean(train_diffs))
        tr_std = max(0.8, float(np.std(train_diffs - tr_bias)))

        eval_pipe = DailyWeatherForecastPipeline(
            cli_bias_adjuster=NWSCLIBiasAdjuster(default_high_bias_f=tr_bias)
        )
        eval_pipe.fit(train_snaps, realized[:split], fit_ensemble_weights=True)

        deltas_arr = np.asarray(eval_pipe.deltas, dtype=np.float64)
        model_surv_rows: list[np.ndarray] = []
        bench_surv_rows: list[np.ndarray] = []
        model_pmf_rows: list[np.ndarray] = []
        bench_pmf_rows: list[np.ndarray] = []
        val_y_deltas: list[float] = []
        for s, y_cli in zip(val_snaps, val_y, strict=True):
            ref = s.baseline_daily_forecast
            dist_m = eval_pipe.predict_distribution(s, apply_truncation=False)
            dist_b = GaussianBenchmarkAdapter(
                mean=ref + tr_bias,
                std=max(tr_std, s.nbm_daily_std),
                continuity_correction=0.5,
                source_name="daily_nwp_gaussian",
            ).to_distribution(event_id=s.event_id, reference_value=ref, deltas=eval_pipe.deltas)
            model_surv_rows.append(np.asarray(dist_m.survival_probs, dtype=np.float64))
            bench_surv_rows.append(np.asarray(dist_b.survival_probs, dtype=np.float64))
            model_pmf_rows.append(np.asarray(dist_m.pmf_probs, dtype=np.float64))
            bench_pmf_rows.append(np.asarray(dist_b.pmf_probs, dtype=np.float64))
            val_y_deltas.append(float(y_cli - ref))

        y_d_arr = np.asarray(val_y_deltas, dtype=np.float64)
        m_surv = np.vstack(model_surv_rows)
        b_surv = np.vstack(bench_surv_rows)
        m_pmf = np.vstack(model_pmf_rows)
        b_pmf = np.vstack(bench_pmf_rows)
        m_brier, _ = brier_score(m_surv, deltas_arr, y_d_arr)
        b_brier, _ = brier_score(b_surv, deltas_arr, y_d_arr)
        m_crps = crps_discrete(m_pmf, deltas_arr, y_d_arr)
        b_crps = crps_discrete(b_pmf, deltas_arr, y_d_arr)
        bss = (1.0 - m_brier / b_brier) if b_brier > 1e-12 else None
        oof_metrics = {
            "n_val": float(len(val_snaps)),
            "model_brier": round(m_brier, 4),
            "bench_brier": round(b_brier, 4),
            "bss_vs_nwp": round(bss, 4) if bss is not None else None,
            "model_crps": round(m_crps, 4),
            "bench_crps": round(b_crps, 4),
        }

    pipeline = DailyWeatherForecastPipeline(cli_bias_adjuster=adjuster)
    pipeline.fit(
        dataset.snapshots,
        realized,
        fit_ensemble_weights=True,
    )

    out_dir = Path(model_dir or "models") / f"{station.station_id}_daily"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "daily_pipeline.pkl").open("wb") as f:
        pickle.dump(pipeline, f)

    meta = {
        "station_id": station.station_id,
        "source": dataset.source,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "n_days": len(dataset.snapshots),
        "empirical_cli_bias_f": dataset.empirical_cli_bias_f,
        "empirical_residual_std_f": dataset.empirical_residual_std_f,
        "per_model_stats": dataset.per_model_stats,
        "model_biases_f": dataset.model_biases_f,
        "model_weights": dataset.model_weights,
        "oof_metrics": oof_metrics,
        "ensemble_weights": pipeline.ensemble.weights,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "metadata.json").write_text(_json.dumps(meta, indent=2), encoding="utf-8")

    print(f"=== Trained Per-Station Daily Model: {station.station_id} ===")
    print(f"Source      : {dataset.source} ({start_d} to {end_d}, {len(dataset.snapshots)} days)")
    print(f"Saved to    : {out_dir}")
    print(
        f"CLI Bias    : {dataset.empirical_cli_bias_f:+.3f}°F | "
        f"Residual Std: {dataset.empirical_residual_std_f:.3f}°F"
    )
    if dataset.per_model_stats:
        print("Per-Model   :")
        for m_name, st in dataset.per_model_stats.items():
            w_val = dataset.model_weights.get(m_name)
            w_str = f" | w={w_val:.3f}" if w_val is not None else " | w=0.000 (dedup)"
            print(
                f"  {m_name:<18s} n={int(st['n']):4d} | "
                f"bias={st['bias_f']:+.2f}°F | std={st['std_f']:.2f}°F | "
                f"rmse={st['rmse_f']:.2f}°F{w_str}"
            )
    if oof_metrics:
        print(
            f"OOF (n={int(oof_metrics['n_val'] or 0)}) : "
            f"Brier={oof_metrics['model_brier']} (NWP={oof_metrics['bench_brier']}, "
            f"BSS={oof_metrics['bss_vs_nwp']}) | "
            f"CRPS={oof_metrics['model_crps']} (NWP={oof_metrics['bench_crps']})"
        )
    print(f"Weights     : {pipeline.ensemble.weights}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = _build_parser().parse_args()

    mode = TradingMode.DRY_RUN if args.dry_run else TradingMode.LIVE
    limits, max_obs_age_minutes = resolve_cli_runtime_settings(args)
    config = SniperConfig(
        exchange=ExchangeName.KALSHI
        if args.command in ("live-dry-run", "live-snipe", "daily-dry-run")
        else (ExchangeName.PAPER if mode == TradingMode.DRY_RUN else ExchangeName.KALSHI),
        mode=mode,
        confirm_live_trading=(args.confirm_live_trading == LIVE_TRADING_CONFIRMATION_PHRASE),
        live_confirmation_phrase=args.confirm_live_trading,
        risk_limits=limits,
    )

    credentials: KalshiCredentials | None = None
    if mode == TradingMode.LIVE:
        if args.command != "live-snipe":
            raise PermissionError(
                f"Command '{args.command}' does not support --live. Use 'live-snipe --live'."
            )
        credentials = KalshiCredentials.from_env()
        config.validate_live_authorization(has_credentials=credentials.is_configured)

    if args.command == "backtest":
        run_synthetic_backtest(n_events=args.events, risk_limits=limits)
    elif args.command == "snipe-demo":
        asyncio.run(run_snipe_demo(config))
    elif args.command == "train-station":
        asyncio.run(
            run_train_station(
                series_or_station=args.series,
                start_date_str=args.start_date,
                end_date_str=args.end_date,
                model_dir=args.model_dir,
                use_synthetic=args.synthetic,
                n_synthetic_events=args.events,
                recency_half_life_days=args.recency_half_life_days,
            )
        )
    elif args.command == "train-daily":
        asyncio.run(
            run_train_daily(
                series_or_station=args.series,
                model_dir=args.model_dir,
                start_date=args.start_date,
                end_date=args.end_date,
            )
        )
    elif args.command == "evaluate-shadow":
        asyncio.run(
            run_evaluate_shadow(
                shadow_log_path=args.shadow_log or "logs/shadow_audit.jsonl",
                contracts_per_signal=args.max_lots,
            )
        )
    elif args.command == "daily-dry-run":
        daily_log = (
            args.shadow_log
            if args.shadow_log != "logs/shadow_audit.jsonl"
            else "logs/shadow_daily.jsonl"
        )
        asyncio.run(
            run_daily_dry_run(
                series_or_station=args.series,
                explicit_event_id=args.event_id,
                polls=args.polls,
                poll_interval=args.poll_interval,
                config=config,
                shadow_log_path=daily_log or None,
                model_dir=args.model_dir,
            )
        )
    elif args.command == "live-snipe":
        asyncio.run(
            run_live_snipe(
                series_or_station=args.series,
                explicit_event_id=args.event_id,
                polls=args.polls,
                poll_interval=args.poll_interval,
                benchmark_only=args.benchmark_only,
                config=config,
                model_dir=args.model_dir,
                shadow_log_path=args.shadow_log or None,
                credentials=credentials,
                max_observation_age_minutes=max_obs_age_minutes,
            )
        )
    else:
        asyncio.run(
            run_live_dry_run(
                series_or_station=args.series,
                explicit_event_id=args.event_id,
                polls=args.polls,
                poll_interval=args.poll_interval,
                benchmark_only=args.benchmark_only,
                config=config,
                model_dir=args.model_dir,
                shadow_log_path=args.shadow_log or None,
                max_observation_age_minutes=max_obs_age_minutes,
            )
        )


if __name__ == "__main__":
    main()
