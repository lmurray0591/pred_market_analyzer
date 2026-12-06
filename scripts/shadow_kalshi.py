#!/usr/bin/env python3
"""Shadow-testing CLI for live Kalshi public orderbooks + NOAA feeds.

Subcommands:
  record  Fetch live public NOAA (METAR + HRRR + NBM) and Kalshi orderbooks for specified
          series, evaluate EdgeCalculator, and append snapshots + paper signals to JSONL.
  score   Resolve recorded JSONL entries against Kalshi's public GET /markets endpoint
          (`result`: yes/no) and report paper P&L, win rate, edge-vs-realized correlation,
          and Model vs. Market Mid Brier score.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.features import DisagreementFeatureBuilder  # noqa: E402
from src.data.live_feeds import (  # noqa: E402
    PublicNOAAWeatherFeed,
    fetch_historical_training_samples,
    resolve_station,
)
from src.execution.adapter import KalshiAdapter  # noqa: E402
from src.execution.edge import EdgeCalculator, KalshiFeeModel  # noqa: E402
from src.models.benchmark_feed import GaussianBenchmarkAdapter, NBMStationBulletinParser  # noqa: E402
from src.models.ensemble import LogOddsEnsemble, edge_realized_correlation  # noqa: E402
from src.models.ladder_xgb import LadderXGBModel  # noqa: E402
from src.models.nn_model import LadderMLPModel  # noqa: E402
from src.schemas import OrderSide, RiskLimits  # noqa: E402

KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


async def record_series_snapshot(
    series_or_station: str,
    adapter: KalshiAdapter,
    weather_feed: PublicNOAAWeatherFeed,
    limits: RiskLimits,
    benchmark_only: bool,
    history_days: int = 60,
    seen_events: set[tuple[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Fetch live NOAA + Kalshi orderbooks for one series and return a JSON-serializable record."""
    station = resolve_station(series_or_station)
    open_events = await adapter.fetch_open_events_for_series(station.kalshi_hourly_series)
    if not open_events:
        raise RuntimeError(
            f"No open Kalshi events found for series '{station.kalshi_hourly_series}'."
        )
    event_id = open_events[0]
    if seen_events is not None and (station.kalshi_hourly_series, event_id) in seen_events:
        return None

    rungs = await adapter.fetch_event_rungs(event_id)
    if not rungs:
        raise RuntimeError(f"No open threshold rungs found for event '{event_id}'.")

    open_time = rungs[0].open_time or datetime.now(UTC)
    target_time = rungs[0].close_time or (open_time + timedelta(hours=1))

    feature_snap, nbm_adapter = await weather_feed.fetch_snapshot_and_benchmark(
        station_id=station.station_id,
        event_id=event_id,
        target_time=target_time,
    )

    builder = DisagreementFeatureBuilder()
    feat_vec = builder.transform_one(feature_snap)
    feat_dict = builder.to_feature_dict(feature_snap)

    ref_val = float(round(feature_snap.live.actual_value))
    live_deltas = [round(r.threshold - ref_val, 4) for r in rungs]

    dist_nbm = nbm_adapter.to_distribution(
        event_id=event_id,
        reference_value=ref_val,
        deltas=live_deltas,
    )

    if benchmark_only:
        hrrr_adj_mean = (
            feature_snap.baseline.target_value_forecast + 0.35 * feat_dict["disagreement_value"]
        )
        dist_hrrr = GaussianBenchmarkAdapter(
            mean=hrrr_adj_mean,
            std=1.0,
            source_name="noaa_hrrr_disagreement",
        ).to_distribution(event_id=event_id, reference_value=ref_val, deltas=live_deltas)
        ensemble = LogOddsEnsemble(weights={"hrrr": 0.60, "benchmark": 0.40})
        blended_dist = ensemble.blend_distributions({"hrrr": dist_hrrr, "benchmark": dist_nbm})
    else:
        hist_snaps, hist_deltas, hist_nbm_means = await fetch_historical_training_samples(
            station_id=station.station_id,
            days=history_days,
        )
        if len(hist_snaps) < 80:
            raise RuntimeError(
                f"Insufficient historical NOAA/METAR samples ({len(hist_snaps)}) "
                f"for {station.station_id}."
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

    snapshots = await asyncio.gather(
        *(adapter.fetch_orderbook(r.market_id, r.event_id, r.threshold) for r in rungs)
    )
    edge_calc = EdgeCalculator(fee_model=adapter.fee_model, risk_limits=limits)

    rung_records: list[dict[str, Any]] = []
    for rung, snap in zip(rungs, snapshots, strict=True):
        p_blend = blended_dist.prob_at_or_above(rung.threshold)
        p_nbm = dist_nbm.prob_at_or_above(rung.threshold)
        sig = edge_calc.evaluate_rung(snap, p_blend) if p_blend is not None else None

        sig_payload: dict[str, Any] | None = None
        if sig is not None:
            paper_qty = min(sig.available_size, limits.max_lots_per_trade)
            sig_payload = {
                "side": sig.side.value,
                "executable_price": sig.executable_price,
                "fee_per_contract": round(sig.fee_per_contract, 6),
                "gross_edge": round(sig.gross_edge, 6),
                "net_edge": round(sig.net_edge, 6),
                "available_size": sig.available_size,
                "paper_quantity": paper_qty,
            }

        rung_records.append(
            {
                "market_id": rung.market_id,
                "threshold": rung.threshold,
                "best_bid": snap.best_bid,
                "best_bid_size": snap.best_bid_size,
                "best_ask": snap.best_ask,
                "best_ask_size": snap.best_ask_size,
                "midpoint": snap.midpoint,
                "model_prob": round(p_blend, 6) if p_blend is not None else None,
                "nbm_prob": round(p_nbm, 6) if p_nbm is not None else None,
                "signal": sig_payload,
            }
        )

    return {
        "recorded_at": datetime.now(UTC).isoformat(),
        "series": station.kalshi_hourly_series,
        "station_id": station.station_id,
        "event_id": event_id,
        "open_time": open_time.isoformat(),
        "close_time": target_time.isoformat(),
        "benchmark_only": benchmark_only,
        "metar_temp_f": feature_snap.live.actual_value,
        "hrrr_current_f": feature_snap.baseline.current_value_forecast,
        "hrrr_target_f": feature_snap.baseline.target_value_forecast,
        "nbm_mean_f": nbm_adapter.mean,
        "nbm_std_f": nbm_adapter.std,
        "rungs": rung_records,
    }


async def cmd_record(
    series_list: list[str],
    output_path: Path,
    min_net_edge: float,
    max_lots: int,
    benchmark_only: bool,
    history_days: int = 60,
    min_price: float = 0.25,
    max_price: float = 0.75,
    max_net_edge: float = 0.45,
    market_prior_weight: float = 0.20,
    allow_duplicates: bool = False,
) -> None:
    """Record live NOAA + Kalshi orderbook snapshots and paper signals to JSONL."""
    limits = RiskLimits(
        max_lots_per_trade=max_lots,
        max_lots_per_rung=max_lots,
        max_lots_per_event=max(max_lots * 5, 500),
        min_net_edge=min_net_edge,
        max_net_edge=max_net_edge,
        min_executable_price=min_price,
        max_executable_price=max_price,
        market_prior_weight=market_prior_weight,
        prob_floor=0.04,
        prob_ceil=0.96,
    )
    seen_events: set[tuple[str, str]] | None = None
    if not allow_duplicates and output_path.exists():
        seen_events = set()
        with output_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if row.get("series") and row.get("event_id"):
                    seen_events.add((str(row["series"]), str(row["event_id"])))

    adapter = KalshiAdapter(dry_run=True, fee_model=KalshiFeeModel())
    weather_feed = PublicNOAAWeatherFeed()

    await adapter.connect()
    records_written = 0
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as fh:
            for series in series_list:
                try:
                    rec = await record_series_snapshot(
                        series_or_station=series,
                        adapter=adapter,
                        weather_feed=weather_feed,
                        limits=limits,
                        benchmark_only=benchmark_only,
                        history_days=history_days,
                        seen_events=seen_events,
                    )
                except Exception as exc:
                    print(f"[WARN] Failed recording {series}: {exc}")
                    continue

                if rec is None:
                    print(f"[SKIP] {series}: current open event already recorded.")
                    continue

                fh.write(json.dumps(rec) + "\n")
                if seen_events is not None:
                    seen_events.add((rec["series"], rec["event_id"]))
                records_written += 1
                n_signals = sum(1 for r in rec["rungs"] if r["signal"] is not None)
                print(
                    f"[RECORDED] {rec['series']} ({rec['event_id']}) | "
                    f"METAR={rec['metar_temp_f']:.1f}F HRRR={rec['hrrr_target_f']:.1f}F "
                    f"NBM={rec['nbm_mean_f']:.1f}F | "
                    f"Rungs={len(rec['rungs'])} | Paper Signals={n_signals}"
                )
    finally:
        await adapter.disconnect()

    print(f"Appended {records_written} record(s) to {output_path}.")


async def _fetch_event_results(
    client: httpx.AsyncClient,
    event_ids: set[str],
) -> dict[str, str]:
    """Query Kalshi public GET /markets for each event_id and return {ticker: result}."""
    results: dict[str, str] = {}
    for idx, event_id in enumerate(sorted(event_ids)):
        if idx > 0:
            await asyncio.sleep(0.25)
        for attempt in range(4):
            resp = await client.get(
                "/markets",
                params={"event_ticker": event_id, "limit": "100"},
            )
            if resp.status_code == 429:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            for m in resp.json().get("markets", []) or []:
                ticker = str(m.get("ticker", ""))
                res = str(m.get("result", "")).strip().lower()
                if ticker and res in {"yes", "no"}:
                    results[ticker] = res
            break
    return results


async def cmd_score(input_path: Path, base_url: str) -> str:
    """Resolve shadow_records.jsonl against Kalshi GET /markets and report paper performance."""
    if not input_path.exists():
        raise FileNotFoundError(f"Shadow records file not found: {input_path}")

    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))

    if not records:
        msg = f"No records found in {input_path}."
        print(msg)
        return msg

    event_ids = {str(r["event_id"]) for r in records if r.get("event_id")}
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        timeout=15.0,
        headers={"User-Agent": "pred-market-analyzer/0.1"},
    ) as client:
        market_results = await _fetch_event_results(client, event_ids)

    fee_model = KalshiFeeModel()

    settled_rungs = 0
    pending_rungs = 0
    model_sq_errors: list[float] = []
    market_sq_errors: list[float] = []

    trade_pnls: list[float] = []
    trade_fees: list[float] = []
    trade_gross: list[float] = []
    perceived_edges: list[float] = []
    realized_returns: list[float] = []
    wins = 0

    for rec in records:
        for rung in rec.get("rungs", []):
            market_id = str(rung.get("market_id", ""))
            res = market_results.get(market_id)
            if res is None:
                pending_rungs += 1
                continue

            settled_rungs += 1
            y = 1.0 if res == "yes" else 0.0

            model_prob = rung.get("model_prob")
            midpoint = rung.get("midpoint")
            if model_prob is not None:
                model_sq_errors.append((float(model_prob) - y) ** 2)
                if midpoint is not None:
                    market_sq_errors.append((float(midpoint) - y) ** 2)

            sig = rung.get("signal")
            if sig is not None:
                side = OrderSide(sig["side"])
                qty = int(sig["paper_quantity"])
                entry_price = float(sig["executable_price"])
                fee_usd = fee_model.total_fee_usd(entry_price, qty, side)
                gross_per = (y - entry_price) if side == OrderSide.BUY_YES else (entry_price - y)
                gross_usd = gross_per * qty
                net_usd = gross_usd - fee_usd
                ret_per = net_usd / qty

                trade_gross.append(gross_usd)
                trade_fees.append(fee_usd)
                trade_pnls.append(net_usd)
                perceived_edges.append(float(sig["net_edge"]))
                realized_returns.append(ret_per)
                if net_usd > 0.0:
                    wins += 1

    lines: list[str] = [
        "=" * 72,
        f"KALSHI SHADOW SCORING REPORT ({input_path})",
        f"Updated: {datetime.now(UTC).isoformat()}",
        "=" * 72,
        (
            f"Snapshots: {len(records)} | Events: {len(event_ids)} | "
            f"Settled Rungs: {settled_rungs} | Pending Rungs: {pending_rungs}"
        ),
    ]

    if settled_rungs == 0:
        lines.append("No settled rungs available yet (markets are still open/unfinalized).")
    else:
        model_brier = float(np.mean(model_sq_errors)) if model_sq_errors else None
        market_brier = float(np.mean(market_sq_errors)) if market_sq_errors else None
        model_bs_str = f"{model_brier:.4f}" if model_brier is not None else "N/A"
        mkt_bs_str = f"{market_brier:.4f}" if market_brier is not None else "N/A"
        lines.append(f"Model Brier Score     : {model_bs_str} (n={len(model_sq_errors)})")
        lines.append(f"Market Mid Brier Score: {mkt_bs_str} (n={len(market_sq_errors)})")

        if trade_pnls:
            n_trades = len(trade_pnls)
            win_rate = wins / n_trades
            corr_p, corr_s = edge_realized_correlation(perceived_edges, realized_returns)
            corr_p_str = f"{corr_p:+.3f}" if corr_p is not None else "N/A"
            corr_s_str = f"{corr_s:+.3f}" if corr_s is not None else "N/A"
            lines.append(f"Settled Paper Trades  : {n_trades} | Win Rate: {win_rate:.1%}")
            lines.append(
                f"Paper Gross P&L       : ${sum(trade_gross):,.2f} | "
                f"Fees: ${sum(trade_fees):,.2f} | Net P&L: ${sum(trade_pnls):,.2f}"
            )
            lines.append(f"Edge-vs-Realized Corr : Pearson={corr_p_str} | Spearman={corr_s_str}")
        else:
            lines.append("Settled Paper Trades  : 0 (no signals triggered above min_net_edge)")

    report = "\n".join(lines)
    print(report)
    return report


def _seconds_until_next_hour_minute(align_minute: int) -> float:
    now = datetime.now(UTC)
    candidate = now.replace(minute=align_minute, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(hours=1)
    return (candidate - now).total_seconds()


async def cmd_loop(
    series_list: list[str],
    output_path: Path,
    report_path: Path,
    min_net_edge: float,
    max_lots: int,
    benchmark_only: bool,
    history_days: int,
    min_price: float,
    max_price: float,
    align_minute: int,
    base_url: str,
    max_cycles: int | None,
) -> None:
    """Run record + score hourly at `align_minute` past each hour and save the latest report."""
    cycle = 0
    while max_cycles is None or cycle < max_cycles:
        cycle += 1
        print(
            f"\n[CYCLE {cycle} @ {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}] "
            f"Recording & scoring...",
            flush=True,
        )
        try:
            await cmd_record(
                series_list=series_list,
                output_path=output_path,
                min_net_edge=min_net_edge,
                max_lots=max_lots,
                benchmark_only=benchmark_only,
                history_days=history_days,
                min_price=min_price,
                max_price=max_price,
            )
        except Exception as exc:
            print(f"[ERROR] record failed: {exc}", flush=True)

        if output_path.exists():
            try:
                report = await cmd_score(input_path=output_path, base_url=base_url)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(report + "\n", encoding="utf-8")
            except Exception as exc:
                print(f"[ERROR] score failed: {exc}", flush=True)

        if max_cycles is not None and cycle >= max_cycles:
            break

        sleep_sec = _seconds_until_next_hour_minute(align_minute)
        next_run = datetime.now(UTC) + timedelta(seconds=sleep_sec)
        print(
            f"[SLEEP] Next cycle at {next_run.strftime('%Y-%m-%d %H:%M:%S UTC')} "
            f"({sleep_sec / 60.0:.1f} min).",
            flush=True,
        )
        await asyncio.sleep(sleep_sec)


def _add_record_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--series",
        nargs="+",
        default=[
            "KXTEMPLAXHS",
            "KXTEMPNYCHS",
            "KXTEMPCHIHS",
            "KXTEMPMIAH",
            "KXTEMPAUSH",
            "KXTEMPDCH",
            "KXTEMPBOSH",
        ],
        help="Kalshi series or ICAO stations (default: all 7 US hourly temperature series).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("shadow_records.jsonl"),
        help="Output JSONL file path (default: shadow_records.jsonl).",
    )
    parser.add_argument(
        "--min-net-edge",
        type=float,
        default=0.12,
        help="Minimum net edge after fees to emit a paper signal (default: 0.12).",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=0.25,
        help="Minimum executable YES price to trade (default: 0.25).",
    )
    parser.add_argument(
        "--max-price",
        type=float,
        default=0.75,
        help="Maximum executable YES price to trade (default: 0.75).",
    )
    parser.add_argument(
        "--max-lots",
        type=int,
        default=100,
        help="Max paper contracts per signal (default: 100).",
    )
    parser.add_argument(
        "--history-days",
        type=int,
        default=60,
        help="Days of historical NOAA/METAR data for model fitting (default: 60).",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        default=False,
        help="Forecast purely from live NOAA HRRR + NBM without historical XGB/MLP.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shadow-test Kalshi hourly temperature markets against live NOAA feeds."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    rec_p = sub.add_parser(
        "record", help="Record live NOAA + Kalshi orderbook snapshots & signals."
    )
    _add_record_args(rec_p)

    score_p = sub.add_parser(
        "score", help="Score shadow_records.jsonl against settled Kalshi markets."
    )
    score_p.add_argument(
        "--input",
        type=Path,
        default=Path("shadow_records.jsonl"),
        help="Input JSONL file path (default: shadow_records.jsonl).",
    )
    score_p.add_argument(
        "--base-url",
        default=KALSHI_BASE_URL,
        help="Kalshi REST v2 base URL.",
    )

    loop_p = sub.add_parser(
        "loop", help="Run record + score hourly and write updated report to disk."
    )
    _add_record_args(loop_p)
    loop_p.add_argument(
        "--report",
        type=Path,
        default=Path("shadow_report.txt"),
        help="Path to write latest scoring report (default: shadow_report.txt).",
    )
    loop_p.add_argument(
        "--align-minute",
        type=int,
        default=2,
        help="UTC minute past each hour to run record+score (default: 2).",
    )
    loop_p.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional max hourly cycles before exiting (default: run indefinitely).",
    )
    loop_p.add_argument(
        "--base-url",
        default=KALSHI_BASE_URL,
        help="Kalshi REST v2 base URL.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.subcommand == "record":
        asyncio.run(
            cmd_record(
                series_list=args.series,
                output_path=args.output,
                min_net_edge=args.min_net_edge,
                max_lots=args.max_lots,
                benchmark_only=args.benchmark_only,
                history_days=args.history_days,
                min_price=args.min_price,
                max_price=args.max_price,
            )
        )
    elif args.subcommand == "score":
        asyncio.run(cmd_score(input_path=args.input, base_url=args.base_url))
    elif args.subcommand == "loop":
        asyncio.run(
            cmd_loop(
                series_list=args.series,
                output_path=args.output,
                report_path=args.report,
                min_net_edge=args.min_net_edge,
                max_lots=args.max_lots,
                benchmark_only=args.benchmark_only,
                history_days=args.history_days,
                min_price=args.min_price,
                max_price=args.max_price,
                align_minute=args.align_minute,
                base_url=args.base_url,
                max_cycles=args.max_cycles,
            )
        )


if __name__ == "__main__":
    main()
