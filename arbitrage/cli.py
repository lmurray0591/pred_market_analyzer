"""CLI entrypoint (`pred-market-arb`) for cross-platform arbitrage & sharp-consensus +EV.

Subcommands:
- `verify-auth`: Non-destructive credential & API connectivity verification.
- `scan`: One-shot live cross-venue scan (hits real public Kalshi & Polymarket US APIs;
  gracefully skips optional sportsbook APIs if keys are unset — zero synthetic data).
- `paper-run`: Continuous paper-trading loop with SQLite WAL + JSONL logging and 5s/20s
  quote-persistence verification.
- `report`: Gate 1 quantitative validation dashboard from SQLite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from arbitrage.config import ArbConfig
from arbitrage.connectors.kalshi import KalshiArbConnector
from arbitrage.connectors.polymarket_us import PolymarketUSConnector
from arbitrage.connectors.sportsbooks import (
    CreditBudgetExhausted,
    SharpAPIConnector,
    TheOddsAPIConnector,
    compute_sharp_consensus_map,
)
from arbitrage.detector import (
    detect_book_exchange_arbs,
    detect_entertainment_dislocations,
    detect_ev_signals,
)
from arbitrage.executor import ArbExecutor, format_manual_arb_alert
from arbitrage.matcher import match_quotes
from arbitrage.paper_trader import PaperLedger, format_gate1_report
from arbitrage.schemas import AuthStatus, League, VenueQuote

logger = logging.getLogger(__name__)


def _parse_leagues(raw: str) -> list[League]:
    leagues: list[League] = []
    for token in raw.split(","):
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        leagues.append(League(cleaned))
    return leagues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pred-market-arb",
        description=(
            "Cross-platform prediction market arbitrage & sharp-consensus +EV engine "
            "(Kalshi, Polymarket US, and US Sportsbook feeds)."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: WARNING)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. verify-auth
    p_auth = sub.add_parser(
        "verify-auth",
        help="Non-destructive credential & connectivity check across venues",
    )
    p_auth.add_argument(
        "--venues",
        default="kalshi,polymarket_us,odds_api,sharpapi",
        help="Comma-separated venues to check",
    )
    p_auth.add_argument(
        "--preview-order",
        action="store_true",
        help="Also run non-executing Polymarket US POST /v1/orders/preview when authenticated",
    )
    p_auth.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    # 2. scan
    p_scan = sub.add_parser(
        "scan",
        help="One-shot live cross-venue scan across Kalshi, Polymarket US, and sportsbook feeds",
    )
    p_scan.add_argument(
        "--leagues",
        default="nfl,nba,nhl,oscars",
        help="Comma-separated leagues (nfl,nba,nhl,mlb,oscars,grammys)",
    )
    p_scan.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Dry-run scan only (always enabled for scan)",
    )
    p_scan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    p_scan.add_argument(
        "--use-odds-api",
        action="store_true",
        help="Consume The Odds API credits when THE_ODDS_API_KEY is configured",
    )
    p_scan.add_argument("--min-ev-maker", type=float, default=None, help="Min maker +EV net edge")
    p_scan.add_argument(
        "--min-arb-roi", type=float, default=None, help="Min book->exchange net ROI"
    )
    p_scan.add_argument("--min-apr", type=float, default=None, help="Min entertainment APR")
    p_scan.add_argument(
        "--max-markets",
        type=int,
        default=40,
        help="Max markets to inspect per venue (keeps public scans fast & polite)",
    )

    # 3. paper-run
    p_paper = sub.add_parser(
        "paper-run",
        help="Continuous paper-trading loop with SQLite WAL + JSONL logging and persistence checks",
    )
    p_paper.add_argument("--leagues", default="nfl,nba,nhl,oscars", help="Comma-separated leagues")
    p_paper.add_argument(
        "--interval-seconds",
        type=float,
        default=60.0,
        help="Seconds between scan cycles",
    )
    p_paper.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle bound (omit for continuous run)",
    )
    p_paper.add_argument(
        "--bankroll-usd", type=float, default=None, help="Total paper bankroll USD"
    )
    p_paper.add_argument("--db-path", type=str, default=None, help="SQLite ledger path")
    p_paper.add_argument(
        "--webhook-url", type=str, default="", help="Optional Discord/Telegram webhook"
    )
    p_paper.add_argument(
        "--use-odds-api",
        action="store_true",
        help="Enable The Odds API polling within SQLite credit-budget guard",
    )
    p_paper.add_argument(
        "--skip-persistence-wait",
        action="store_true",
        help="Skip 5s/20s async persistence wait (useful for bounded smoke runs)",
    )

    # 4. report
    p_rep = sub.add_parser(
        "report",
        help="Generate Gate 1 quantitative validation dashboard from SQLite paper ledger",
    )
    p_rep.add_argument("--db-path", type=str, default=None, help="SQLite ledger path")
    p_rep.add_argument("--days", type=int, default=30, help="Lookback window in days")
    p_rep.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    return parser


async def _run_verify_auth(args: argparse.Namespace) -> int:
    cfg = ArbConfig.from_env()
    requested = [v.strip().lower() for v in args.venues.split(",") if v.strip()]
    results: list[AuthStatus] = []

    if "kalshi" in requested:
        async with KalshiArbConnector(cfg) as kalshi:
            results.append(await kalshi.verify_auth())
    if "polymarket_us" in requested:
        async with PolymarketUSConnector(cfg) as pm:
            results.append(await pm.verify_auth(run_preview=args.preview_order))
    if "odds_api" in requested:
        async with TheOddsAPIConnector(cfg) as odds:
            results.append(await odds.verify_auth())
    if "sharpapi" in requested:
        async with SharpAPIConnector(cfg) as sharp:
            results.append(await sharp.verify_auth())

    if args.as_json:
        print(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    else:
        print("=" * 72)
        print("VENUE AUTH & CONNECTIVITY VERIFICATION")
        print("-" * 72)
        for r in results:
            state = "OK" if r.ok else "FAIL"
            auth = (
                "AUTH" if r.authenticated else ("UNCONFIGURED" if not r.configured else "AUTH_ERR")
            )
            print(f"  {r.venue:<15} [{state:<4}] ({auth:<12}) {r.message}")
        print("=" * 72)

    return 0 if all(r.ok for r in results) else 1


async def _collect_live_scan(
    cfg: ArbConfig,
    leagues: Sequence[League],
    *,
    use_odds_api: bool = False,
    max_markets: int = 40,
) -> dict[str, Any]:
    kalshi_quotes: list[VenueQuote] = []
    pm_quotes: list[VenueQuote] = []
    book_quotes: list[VenueQuote] = []
    notes: list[str] = []

    async with KalshiArbConnector(cfg) as kalshi:
        kalshi_quotes = await kalshi.fetch_quotes(
            leagues, include_orderbook=False, max_markets_per_series=max(max_markets, 200)
        )

    async with PolymarketUSConnector(cfg) as pm:
        pm_quotes = await pm.fetch_quotes(leagues, include_orderbook=True, max_markets=max_markets)

    async with SharpAPIConnector(cfg) as sharp:
        if sharp.is_configured:
            book_quotes.extend(await sharp.fetch_quotes(leagues))
        else:
            notes.append("SHARPAPI_KEY unset; SharpAPI skipped")

    if use_odds_api:
        async with TheOddsAPIConnector(cfg) as odds:
            if odds.is_configured:
                try:
                    book_quotes.extend(await odds.fetch_quotes(leagues, enforce_budget=True))
                except CreditBudgetExhausted as exc:
                    notes.append(f"The Odds API skipped: {exc}")
            else:
                notes.append("THE_ODDS_API_KEY unset; The Odds API skipped")
    else:
        notes.append("The Odds API disabled (pass --use-odds-api to enable)")

    exchange_quotes = [*kalshi_quotes, *pm_quotes]
    sharp_consensus = compute_sharp_consensus_map(book_quotes, devig_method="power")

    # Cross-venue matching
    exch_pairs = match_quotes(kalshi_quotes, pm_quotes, hedge_mode=False)
    book_pairs = match_quotes(book_quotes, exchange_quotes, hedge_mode=True)

    ev_signals = detect_ev_signals(exchange_quotes, sharp_consensus, config=cfg)
    arb_signals = detect_book_exchange_arbs(book_pairs, config=cfg)
    ent_signals = detect_entertainment_dislocations(exch_pairs, config=cfg)

    return {
        "kalshi_quotes": kalshi_quotes,
        "pm_quotes": pm_quotes,
        "book_quotes": book_quotes,
        "exchange_pairs": exch_pairs,
        "book_pairs": book_pairs,
        "ev_signals": ev_signals,
        "arb_signals": arb_signals,
        "ent_signals": ent_signals,
        "notes": notes,
    }


async def _run_scan(args: argparse.Namespace) -> int:
    base_cfg = ArbConfig.from_env()
    overrides: dict[str, Any] = {}
    if args.min_ev_maker is not None:
        overrides["min_ev_maker"] = args.min_ev_maker
    if args.min_arb_roi is not None:
        overrides["min_arb_roi"] = args.min_arb_roi
    if args.min_apr is not None:
        overrides["min_entertainment_apr"] = args.min_apr
    cfg = base_cfg.model_copy(update=overrides) if overrides else base_cfg

    leagues = _parse_leagues(args.leagues)
    res = await _collect_live_scan(
        cfg,
        leagues,
        use_odds_api=args.use_odds_api,
        max_markets=args.max_markets,
    )

    if args.as_json:
        payload = {
            "counts": {
                "kalshi_quotes": len(res["kalshi_quotes"]),
                "polymarket_us_quotes": len(res["pm_quotes"]),
                "sportsbook_quotes": len(res["book_quotes"]),
                "exchange_matched_pairs": len(res["exchange_pairs"]),
                "book_matched_pairs": len(res["book_pairs"]),
                "ev_signals": len(res["ev_signals"]),
                "arb_signals": len(res["arb_signals"]),
                "entertainment_signals": len(res["ent_signals"]),
            },
            "notes": res["notes"],
            "ev_signals": [s.model_dump(mode="json") for s in res["ev_signals"]],
            "arb_signals": [s.model_dump(mode="json") for s in res["arb_signals"]],
            "entertainment_signals": [s.model_dump(mode="json") for s in res["ent_signals"]],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=" * 72)
    print(f"LIVE CROSS-VENUE SCAN ({', '.join(lg.value for lg in leagues)})")
    print("-" * 72)
    print(
        f"  Quotes:   Kalshi={len(res['kalshi_quotes'])} | "
        f"Polymarket US={len(res['pm_quotes'])} | Sportsbooks={len(res['book_quotes'])}"
    )
    print(
        f"  Matched:  Kalshi<->PM_US={len(res['exchange_pairs'])} | "
        f"Book<->Exchange={len(res['book_pairs'])}"
    )
    print(
        f"  Signals:  +EV={len(res['ev_signals'])} | "
        f"Book-Arb={len(res['arb_signals'])} | Entertainment={len(res['ent_signals'])}"
    )
    for note in res["notes"]:
        print(f"  Note:     {note}")
    print("=" * 72)

    for ev_sig in res["ev_signals"]:
        print(
            f"  [+EV {ev_sig.net_edge * 100:+.2f}%] {ev_sig.quote.venue.value} "
            f"{ev_sig.quote.venue_market_id} {ev_sig.target_side} ({ev_sig.execution_role.value}) "
            f"@ ${ev_sig.target_price:.4f} vs fair {ev_sig.sharp_fair_prob:.4f} "
            f"| {ev_sig.recommended_contracts} cts (${ev_sig.recommended_stake_usd:.2f})"
        )
    for arb_sig in res["arb_signals"]:
        print(format_manual_arb_alert(arb_sig))
    for ent_sig in res["ent_signals"]:
        print(
            f"  [{ent_sig.strategy.value.upper()} APR={ent_sig.annualized_roc_apr * 100:.1f}%] "
            f"{ent_sig.pair.event.display_name} | "
            f"BUY YES {ent_sig.buy_yes_venue.value} @ ${ent_sig.buy_yes_price:.4f} + "
            f"BUY NO {ent_sig.buy_no_venue.value} @ ${ent_sig.buy_no_price:.4f} | "
            f"gross={ent_sig.gross_dislocation * 100:.2f}c lockup={ent_sig.lockup_days:.0f}d"
        )
    return 0


async def _run_paper_loop(args: argparse.Namespace) -> int:
    base_cfg = ArbConfig.from_env()
    overrides: dict[str, Any] = {}
    if args.bankroll_usd is not None:
        overrides["bankroll_usd"] = args.bankroll_usd
    if args.db_path:
        db_p = Path(args.db_path)
        overrides["db_path"] = db_p
        if not os.environ.get("ARB_AUDIT_DIR", "").strip():
            overrides["audit_dir"] = db_p.parent
    if args.webhook_url:
        overrides["webhook_url"] = args.webhook_url
    cfg = base_cfg.model_copy(update=overrides) if overrides else base_cfg

    leagues = _parse_leagues(args.leagues)
    ledger = PaperLedger(db_path=cfg.db_path, audit_dir=cfg.audit_dir, config=cfg)
    executor = ArbExecutor(config=cfg, dry_run=True)

    cycle = 0
    while args.max_cycles is None or cycle < args.max_cycles:
        cycle += 1
        res = await _collect_live_scan(cfg, leagues, use_odds_api=args.use_odds_api, max_markets=40)
        for ev_sig in res["ev_signals"]:
            ledger.record_ev_signal(ev_sig)
        for arb_sig in res["arb_signals"]:
            ledger.record_arb_signal(arb_sig)
            alert_text, _ = await executor.emit_manual_arb_alert(arb_sig)
            print(alert_text)
        for ent_sig in res["ent_signals"]:
            ledger.record_entertainment_signal(ent_sig)

        print(
            f"[paper-run cycle {cycle}] quotes(K={len(res['kalshi_quotes'])}, "
            f"PM={len(res['pm_quotes'])}, SB={len(res['book_quotes'])}) | "
            f"logged(ev={len(res['ev_signals'])}, arb={len(res['arb_signals'])}, "
            f"ent={len(res['ent_signals'])})"
        )

        if args.max_cycles is not None and cycle >= args.max_cycles:
            break
        await asyncio.sleep(max(1.0, float(args.interval_seconds)))

    return 0


def _run_report(args: argparse.Namespace) -> int:
    cfg = ArbConfig.from_env()
    db_path = Path(args.db_path) if args.db_path else cfg.db_path
    ledger = PaperLedger(db_path=db_path, audit_dir=cfg.audit_dir, config=cfg)
    metrics = ledger.evaluate_gate1(days=args.days)
    if args.as_json:
        print(metrics.model_dump_json(indent=2))
    else:
        print(format_gate1_report(metrics))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=getattr(logging, args.log_level, logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "verify-auth":
        return asyncio.run(_run_verify_auth(args))
    if args.command == "scan":
        return asyncio.run(_run_scan(args))
    if args.command == "paper-run":
        return asyncio.run(_run_paper_loop(args))
    if args.command == "report":
        return _run_report(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
