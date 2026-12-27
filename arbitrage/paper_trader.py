"""SQLite WAL paper ledger, JSONL audit log, persistence checker, and Gate 1 report."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import stats

from arbitrage.config import ArbConfig
from arbitrage.schemas import (
    ArbSignal,
    ClvSnapshot,
    EntertainmentDislocationSignal,
    EvSignal,
    ExecutionRole,
    Gate1Metrics,
    PaperTrade,
    SignalStrategy,
    Venue,
)


class PaperLedger:
    """Local-first SQLite WAL ledger + append-only daily JSONL audit trail."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        audit_dir: Path | str | None = None,
        config: ArbConfig | None = None,
    ) -> None:
        self.config = config or ArbConfig()
        self.db_path = Path(db_path) if db_path is not None else self.config.db_path
        self.audit_dir = Path(audit_dir) if audit_dir is not None else self.config.audit_dir
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    signal_id TEXT PRIMARY KEY,
                    strategy TEXT NOT NULL,
                    event_key TEXT NOT NULL,
                    outcome_entity_id TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    venue_market_id TEXT NOT NULL,
                    side TEXT NOT NULL,
                    execution_role TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    fair_prob REAL,
                    expected_net_edge REAL,
                    net_roi REAL,
                    apr REAL,
                    settlement_compat TEXT NOT NULL,
                    side_orientation_verified INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS quote_persistence_checks (
                    check_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL REFERENCES signals(signal_id),
                    delay_seconds INTEGER NOT NULL,
                    still_executable INTEGER NOT NULL,
                    rechecked_price REAL,
                    rechecked_size REAL,
                    rechecked_net_edge REAL,
                    checked_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL REFERENCES signals(signal_id),
                    strategy TEXT NOT NULL,
                    event_key TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    venue_market_id TEXT NOT NULL,
                    side TEXT NOT NULL,
                    execution_role TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    contracts REAL NOT NULL,
                    stake_usd REAL NOT NULL,
                    fee_usd REAL NOT NULL,
                    slippage_usd REAL NOT NULL,
                    expected_net_edge REAL NOT NULL,
                    status TEXT NOT NULL,
                    realized_pnl_usd REAL,
                    opened_at_utc TEXT NOT NULL,
                    settled_at_utc TEXT
                );

                CREATE TABLE IF NOT EXISTS clv_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL REFERENCES signals(signal_id),
                    event_key TEXT NOT NULL,
                    outcome_entity_id TEXT NOT NULL,
                    signal_entry_prob REAL NOT NULL,
                    closing_fair_prob REAL NOT NULL,
                    clv_delta REAL NOT NULL,
                    closing_sources TEXT NOT NULL,
                    minutes_before_start REAL NOT NULL,
                    captured_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS api_credit_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    credits_used INTEGER NOT NULL,
                    credits_remaining INTEGER,
                    recorded_at_utc TEXT NOT NULL
                );
                """
            )

    def _append_jsonl(self, record_type: str, payload: dict[str, Any]) -> Path:
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        day_str = datetime.now(UTC).strftime("%Y%m%d")
        audit_path = self.audit_dir / f"audit_{day_str}.jsonl"
        entry = {
            "record_type": record_type,
            "logged_at_utc": datetime.now(UTC).isoformat(),
            "payload": payload,
        }
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return audit_path

    def record_ev_signal(self, signal: EvSignal) -> PaperTrade:
        """Persist an Engine 1 EvSignal and open its corresponding PaperTrade."""
        payload_json = signal.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, strategy, event_key, outcome_entity_id, venue, venue_market_id,
                    side, execution_role, entry_price, fair_prob, expected_net_edge, net_roi,
                    apr, settlement_compat, side_orientation_verified, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    SignalStrategy.SHARP_EV.value,
                    signal.event.event_key,
                    signal.event.outcome_entity_id,
                    signal.quote.venue.value,
                    signal.quote.venue_market_id,
                    signal.target_side,
                    signal.execution_role.value,
                    signal.target_price,
                    signal.sharp_fair_prob,
                    signal.net_edge,
                    None,
                    None,
                    "verified_compatible",
                    1,
                    payload_json,
                    signal.created_at_utc.isoformat(),
                ),
            )

        trade = PaperTrade(
            trade_id=f"pt-{uuid.uuid4().hex[:12]}",
            signal_id=signal.signal_id,
            strategy=SignalStrategy.SHARP_EV,
            event_key=signal.event.event_key,
            venue=signal.quote.venue,
            venue_market_id=signal.quote.venue_market_id,
            side=signal.target_side,
            execution_role=signal.execution_role,
            entry_price=signal.target_price,
            contracts=float(signal.recommended_contracts),
            stake_usd=signal.recommended_stake_usd,
            fee_usd=round(signal.fee_per_contract * signal.recommended_contracts, 4),
            slippage_usd=0.0,
            expected_net_edge=signal.net_edge,
            opened_at_utc=signal.created_at_utc,
        )
        self._insert_trade(trade)
        self._append_jsonl("ev_signal", json.loads(payload_json))
        return trade

    def record_arb_signal(self, signal: ArbSignal) -> PaperTrade:
        """Persist an Engine 2 Book->Exchange ArbSignal and open its PaperTrade."""
        payload_json = signal.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, strategy, event_key, outcome_entity_id, venue, venue_market_id,
                    side, execution_role, entry_price, fair_prob, expected_net_edge, net_roi,
                    apr, settlement_compat, side_orientation_verified, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    SignalStrategy.BOOK_EXCHANGE_ARB.value,
                    signal.pair.event.event_key,
                    signal.pair.event.outcome_entity_id,
                    signal.exchange_venue.value,
                    signal.exchange_market_id,
                    signal.exchange_side,
                    ExecutionRole.TAKER.value,
                    signal.exchange_limit_price,
                    None,
                    signal.net_roi,
                    signal.net_roi,
                    None,
                    signal.pair.settlement_compat.value,
                    1 if signal.pair.side_orientation_verified else 0,
                    payload_json,
                    signal.created_at_utc.isoformat(),
                ),
            )

        trade = PaperTrade(
            trade_id=f"pt-{uuid.uuid4().hex[:12]}",
            signal_id=signal.signal_id,
            strategy=SignalStrategy.BOOK_EXCHANGE_ARB,
            event_key=signal.pair.event.event_key,
            venue=signal.exchange_venue,
            venue_market_id=signal.exchange_market_id,
            side=signal.exchange_side,
            execution_role=ExecutionRole.TAKER,
            entry_price=signal.exchange_limit_price,
            contracts=float(signal.exchange_contracts),
            stake_usd=signal.total_outlay_usd,
            fee_usd=signal.exchange_fee_usd,
            slippage_usd=signal.slippage_haircut_usd,
            expected_net_edge=signal.net_roi,
            opened_at_utc=signal.created_at_utc,
        )
        self._insert_trade(trade)
        self._append_jsonl("arb_signal", json.loads(payload_json))
        return trade

    def record_entertainment_signal(self, signal: EntertainmentDislocationSignal) -> PaperTrade:
        """Persist an Engine 3 EntertainmentDislocationSignal and open its PaperTrade."""
        payload_json = signal.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, strategy, event_key, outcome_entity_id, venue, venue_market_id,
                    side, execution_role, entry_price, fair_prob, expected_net_edge, net_roi,
                    apr, settlement_compat, side_orientation_verified, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    signal.strategy.value,
                    signal.pair.event.event_key,
                    signal.pair.event.outcome_entity_id,
                    signal.buy_yes_venue.value,
                    signal.pair.leg_a.venue_market_id,
                    "BUY_YES_AND_NO",
                    ExecutionRole.MAKER.value,
                    signal.buy_yes_price,
                    None,
                    signal.net_return,
                    signal.net_return,
                    signal.annualized_roc_apr,
                    signal.pair.settlement_compat.value,
                    1 if signal.pair.side_orientation_verified else 0,
                    payload_json,
                    signal.created_at_utc.isoformat(),
                ),
            )

        outlay = (
            signal.buy_yes_price + signal.buy_no_price + signal.estimated_fees
        ) * signal.recommended_contracts
        trade = PaperTrade(
            trade_id=f"pt-{uuid.uuid4().hex[:12]}",
            signal_id=signal.signal_id,
            strategy=signal.strategy,
            event_key=signal.pair.event.event_key,
            venue=signal.buy_yes_venue,
            venue_market_id=signal.pair.leg_a.venue_market_id,
            side="BUY_YES_AND_NO",
            execution_role=ExecutionRole.MAKER,
            entry_price=signal.buy_yes_price,
            contracts=float(signal.recommended_contracts),
            stake_usd=round(max(outlay, 0.01), 4),
            fee_usd=round(signal.estimated_fees * signal.recommended_contracts, 4),
            slippage_usd=0.0,
            expected_net_edge=signal.net_return,
            opened_at_utc=signal.created_at_utc,
        )
        self._insert_trade(trade)
        self._append_jsonl("entertainment_signal", json.loads(payload_json))
        return trade

    def _insert_trade(self, trade: PaperTrade) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_trades (
                    trade_id, signal_id, strategy, event_key, venue, venue_market_id,
                    side, execution_role, entry_price, contracts, stake_usd, fee_usd,
                    slippage_usd, expected_net_edge, status, realized_pnl_usd,
                    opened_at_utc, settled_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.trade_id,
                    trade.signal_id,
                    trade.strategy.value,
                    trade.event_key,
                    trade.venue.value,
                    trade.venue_market_id,
                    trade.side,
                    trade.execution_role.value,
                    trade.entry_price,
                    trade.contracts,
                    trade.stake_usd,
                    trade.fee_usd,
                    trade.slippage_usd,
                    trade.expected_net_edge,
                    trade.status,
                    trade.realized_pnl_usd,
                    trade.opened_at_utc.isoformat(),
                    trade.settled_at_utc.isoformat() if trade.settled_at_utc else None,
                ),
            )

    def record_persistence_check(
        self,
        *,
        signal_id: str,
        delay_seconds: int,
        still_executable: bool,
        rechecked_price: float | None = None,
        rechecked_size: float | None = None,
        rechecked_net_edge: float | None = None,
    ) -> str:
        """Record a 5s (exchange) or 20s (manual book) quote-persistence verification."""
        check_id = f"chk-{uuid.uuid4().hex[:12]}"
        now = datetime.now(UTC)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO quote_persistence_checks (
                    check_id, signal_id, delay_seconds, still_executable,
                    rechecked_price, rechecked_size, rechecked_net_edge, checked_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    check_id,
                    signal_id,
                    int(delay_seconds),
                    1 if still_executable else 0,
                    rechecked_price,
                    rechecked_size,
                    rechecked_net_edge,
                    now.isoformat(),
                ),
            )
        self._append_jsonl(
            "persistence_check",
            {
                "check_id": check_id,
                "signal_id": signal_id,
                "delay_seconds": delay_seconds,
                "still_executable": still_executable,
                "rechecked_price": rechecked_price,
                "rechecked_size": rechecked_size,
                "rechecked_net_edge": rechecked_net_edge,
            },
        )
        return check_id

    async def schedule_persistence_check(
        self,
        *,
        signal_id: str,
        delay_seconds: int,
        refetch_fn: Callable[[], Awaitable[tuple[bool, float | None, float | None, float | None]]],
    ) -> str:
        """Sleep `delay_seconds`, re-fetch top-of-book via `refetch_fn`, and persist result."""
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        still_exec, price, size, net_edge = await refetch_fn()
        return self.record_persistence_check(
            signal_id=signal_id,
            delay_seconds=delay_seconds,
            still_executable=still_exec,
            rechecked_price=price,
            rechecked_size=size,
            rechecked_net_edge=net_edge,
        )

    def record_clv_snapshot(
        self,
        *,
        signal_id: str,
        event_key: str,
        outcome_entity_id: str,
        signal_entry_prob: float,
        closing_fair_prob: float,
        closing_sources: tuple[Venue, ...],
        side: Literal["BUY_YES", "BUY_NO"] = "BUY_YES",
        minutes_before_start: float = 10.0,
    ) -> ClvSnapshot:
        """Compute and persist Closing Line Value (CLV) with exact YES/NO sign convention."""
        if side == "BUY_YES":
            clv_delta = closing_fair_prob - signal_entry_prob
        else:
            # For BUY_NO, signal_entry_prob is NO entry price; closing NO fair = 1 - closing_yes
            clv_delta = (1.0 - closing_fair_prob) - signal_entry_prob

        snap = ClvSnapshot(
            snapshot_id=f"clv-{uuid.uuid4().hex[:12]}",
            signal_id=signal_id,
            event_key=event_key,
            outcome_entity_id=outcome_entity_id,
            signal_entry_prob=signal_entry_prob,
            closing_fair_prob=closing_fair_prob,
            closing_sources=closing_sources,
            clv_delta=round(clv_delta, 6),
            minutes_before_start=minutes_before_start,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO clv_snapshots (
                    snapshot_id, signal_id, event_key, outcome_entity_id,
                    signal_entry_prob, closing_fair_prob, clv_delta,
                    closing_sources, minutes_before_start, captured_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.snapshot_id,
                    snap.signal_id,
                    snap.event_key,
                    snap.outcome_entity_id,
                    snap.signal_entry_prob,
                    snap.closing_fair_prob,
                    snap.clv_delta,
                    ",".join(v.value for v in snap.closing_sources),
                    snap.minutes_before_start,
                    snap.captured_at_utc.isoformat(),
                ),
            )
        self._append_jsonl("clv_snapshot", json.loads(snap.model_dump_json()))
        return snap

    def evaluate_gate1(
        self,
        *,
        days: int = 30,
        now_utc: datetime | None = None,
    ) -> Gate1Metrics:
        """Evaluate all 5 Stage 2 Gate 1 quantitative validation criteria from SQLite."""
        now = now_utc or datetime.now(UTC)
        window_start = now - timedelta(days=days)
        start_iso = window_start.isoformat()

        with self._connect() as conn:
            sig_rows = conn.execute(
                "SELECT * FROM signals WHERE created_at_utc >= ?",
                (start_iso,),
            ).fetchall()
            clv_rows = conn.execute(
                "SELECT clv_delta FROM clv_snapshots WHERE captured_at_utc >= ?",
                (start_iso,),
            ).fetchall()
            chk_rows = conn.execute(
                "SELECT delay_seconds, still_executable FROM quote_persistence_checks "
                "WHERE checked_at_utc >= ?",
                (start_iso,),
            ).fetchall()

        total_signals = len(sig_rows)
        weeks = max(days / 7.0, 1.0 / 7.0)
        signals_per_week = total_signals / weeks

        side_inversion_errors = sum(1 for r in sig_rows if int(r["side_orientation_verified"]) == 0)
        unflagged_settlement_errors = sum(
            1 for r in sig_rows if str(r["settlement_compat"]) == "blocked"
        )

        # +EV CLV mean & one-sided one-sample t-test (H1: mean CLV > 0)
        clv_values = [float(r["clv_delta"]) for r in clv_rows]
        ev_sample_size = len(clv_values)
        ev_mean_clv: float | None = None
        ev_clv_pvalue: float | None = None
        if ev_sample_size > 0:
            ev_mean_clv = float(np.mean(clv_values))
        if ev_sample_size >= 2:
            arr = np.asarray(clv_values, dtype=float)
            if float(np.std(arr, ddof=1)) == 0.0:
                ev_clv_pvalue = 0.0 if ev_mean_clv and ev_mean_clv > 0.0 else 1.0
            else:
                res = stats.ttest_1samp(arr, popmean=0.0, alternative="greater")
                ev_clv_pvalue = float(res.pvalue)

        # Arb net ROI
        arb_rois = [
            float(r["net_roi"])
            for r in sig_rows
            if r["strategy"] == SignalStrategy.BOOK_EXCHANGE_ARB.value and r["net_roi"] is not None
        ]
        arb_sample_size = len(arb_rois)
        arb_mean_net_roi = float(np.mean(arb_rois)) if arb_rois else None

        # Quote persistence rates
        chk_5s = [int(r["still_executable"]) for r in chk_rows if int(r["delay_seconds"]) <= 10]
        chk_20s = [int(r["still_executable"]) for r in chk_rows if int(r["delay_seconds"]) >= 15]
        persistence_5s_rate = (sum(chk_5s) / len(chk_5s)) if chk_5s else None
        persistence_20s_rate = (sum(chk_20s) / len(chk_20s)) if chk_20s else None

        failed: list[str] = []
        if total_signals < self.config.gate1_min_signals:
            failed.append(f"signal_volume ({total_signals} < {self.config.gate1_min_signals})")
        if signals_per_week < self.config.gate1_min_signals_per_week:
            failed.append(
                f"signals_per_week ({signals_per_week:.1f} < "
                f"{self.config.gate1_min_signals_per_week:.1f})"
            )
        if ev_mean_clv is None or ev_mean_clv < self.config.gate1_min_ev_clv:
            failed.append(f"ev_mean_clv ({ev_mean_clv} < {self.config.gate1_min_ev_clv})")
        if ev_clv_pvalue is None or ev_clv_pvalue >= self.config.gate1_max_clv_pvalue:
            failed.append(f"ev_clv_pvalue ({ev_clv_pvalue} >= {self.config.gate1_max_clv_pvalue})")
        if arb_sample_size > 0 and (
            arb_mean_net_roi is None or arb_mean_net_roi < self.config.gate1_min_arb_roi
        ):
            failed.append(
                f"arb_mean_net_roi ({arb_mean_net_roi} < {self.config.gate1_min_arb_roi})"
            )
        if (
            persistence_5s_rate is None
            or persistence_5s_rate < self.config.gate1_min_persistence_rate
        ):
            failed.append(
                f"persistence_5s_rate ({persistence_5s_rate} < "
                f"{self.config.gate1_min_persistence_rate})"
            )
        if arb_sample_size > 0 and (
            persistence_20s_rate is None
            or persistence_20s_rate < self.config.gate1_min_persistence_rate
        ):
            failed.append(
                f"persistence_20s_rate ({persistence_20s_rate} < "
                f"{self.config.gate1_min_persistence_rate})"
            )
        if side_inversion_errors > 0:
            failed.append(f"side_inversion_errors ({side_inversion_errors} > 0)")
        if unflagged_settlement_errors > 0:
            failed.append(f"unflagged_settlement_errors ({unflagged_settlement_errors} > 0)")

        if total_signals < self.config.gate1_min_signals:
            status: Literal["PASS", "FAIL", "INSUFFICIENT_DATA"] = "INSUFFICIENT_DATA"
        elif failed:
            status = "FAIL"
        else:
            status = "PASS"

        return Gate1Metrics(
            window_start_utc=window_start,
            window_end_utc=now,
            total_qualified_signals=total_signals,
            signals_per_week=round(signals_per_week, 2),
            ev_sample_size=ev_sample_size,
            ev_mean_clv=round(ev_mean_clv, 6) if ev_mean_clv is not None else None,
            ev_clv_pvalue=round(ev_clv_pvalue, 6) if ev_clv_pvalue is not None else None,
            arb_sample_size=arb_sample_size,
            arb_mean_net_roi=round(arb_mean_net_roi, 6) if arb_mean_net_roi is not None else None,
            persistence_5s_rate=round(persistence_5s_rate, 4)
            if persistence_5s_rate is not None
            else None,
            persistence_20s_rate=round(persistence_20s_rate, 4)
            if persistence_20s_rate is not None
            else None,
            side_inversion_errors=side_inversion_errors,
            unflagged_settlement_errors=unflagged_settlement_errors,
            gate1_status=status,
            failed_criteria=tuple(failed),
        )


def format_gate1_report(metrics: Gate1Metrics) -> str:
    """Render a crisp ASCII summary table for `pred-market-arb report`."""

    def _pct(val: float | None) -> str:
        return f"{val * 100:.2f}%" if val is not None else "N/A"

    w_start = metrics.window_start_utc.strftime("%Y-%m-%d")
    w_end = metrics.window_end_utc.strftime("%Y-%m-%d")
    pval_str = str(metrics.ev_clv_pvalue) if metrics.ev_clv_pvalue is not None else "N/A"
    lines = [
        "=" * 72,
        f"GATE 1 QUANTITATIVE VALIDATION REPORT  |  VERDICT: {metrics.gate1_status}",
        f"Window: {w_start} -> {w_end} UTC",
        "-" * 72,
        (
            f"  1. Qualified Signals:       {metrics.total_qualified_signals:>6}  "
            f"(rate: {metrics.signals_per_week:.1f}/wk, target >=20/wk & >=100)"
        ),
        (
            f"  2. +EV Mean CLV (n={metrics.ev_sample_size:<4}):  "
            f"{_pct(metrics.ev_mean_clv):>7}  (p={pval_str}, target >=+1.5% & p<0.05)"
        ),
        (
            f"  3. Arb Mean Net ROI (n={metrics.arb_sample_size:<3}): "
            f"{_pct(metrics.arb_mean_net_roi):>7}  (target >=+1.2% post-fees/slippage)"
        ),
        (
            f"  4. Quote Persistence (5s):  {_pct(metrics.persistence_5s_rate):>7}  "
            f"(20s book: {_pct(metrics.persistence_20s_rate)}, target >=60%)"
        ),
        (
            f"  5. Execution Hygiene:       side_inv={metrics.side_inversion_errors}, "
            f"settlement_err={metrics.unflagged_settlement_errors}  (target 0 / 0)"
        ),
        "-" * 72,
    ]
    if metrics.failed_criteria:
        lines.append("  Unmet / Failed Criteria:")
        for item in metrics.failed_criteria:
            lines.append(f"    - {item}")
    else:
        lines.append("  All 5 Gate 1 criteria PASSED. Eligible for Tier 1 Micro-Live.")
    lines.append("=" * 72)
    return "\n".join(lines)
