"""Automated evaluation of `logs/shadow_audit.jsonl` against settled IEM ASOS METARs.

Computes:
1. Realized Net P&L, Gross P&L, Fees, and Win Rate on triggered signals.
2. Model Brier Score vs. Kalshi Opening Midpoint Brier Score (Brier Skill Score vs. Market).
3. Market-Disagreement Correlation (Pearson & Spearman between `model_prob - mid` and `y - mid`).
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.data.daily_feeds import IEMNWSCLIClient
from src.data.features import LiveSensorReading
from src.data.historical import IEMHistoricalASOSClient, _floor_hour_utc
from src.execution.edge import FeeModel, KalshiFeeModel
from src.models.ensemble import edge_realized_correlation
from src.schemas import ContractType, OrderSide, contract_resolves_yes


class ShadowEvalReport(BaseModel):
    """Summary of live shadow-audit performance against settled METAR outcomes."""

    model_config = ConfigDict(frozen=True)

    total_logged_events: int
    settled_events: int
    pending_events: int
    rungs_evaluated: int
    signals_evaluated: int
    win_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    gross_pnl_usd: float = 0.0
    total_fees_usd: float = 0.0
    net_pnl_usd: float = 0.0
    model_brier_score: float | None = None
    market_mid_brier_score: float | None = None
    bss_vs_market: float | None = None
    disagreement_corr_pearson: float | None = None
    disagreement_corr_spearman: float | None = None
    per_station: dict[str, dict[str, Any]] = Field(default_factory=dict)


def load_shadow_records(
    log_path: str | Path,
    deduplicate_by_event: bool = True,
) -> list[dict[str, Any]]:
    """Load JSONL shadow audit records, optionally keeping the earliest record per event_id."""
    path = Path(log_path)
    if not path.exists():
        raise FileNotFoundError(f"Shadow log file not found: {path}")

    records: list[dict[str, Any]] = []
    seen_events: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ev_id = str(rec.get("event_id", ""))
        if deduplicate_by_event and ev_id:
            if ev_id in seen_events:
                continue
            seen_events.add(ev_id)
        records.append(rec)
    return records


def evaluate_shadow_records(
    records: list[dict[str, Any]],
    obs_by_station_hour: dict[str, dict[datetime, LiveSensorReading]],
    fee_model: FeeModel | None = None,
    contracts_per_signal: int = 1,
    now: datetime | None = None,
    cli_highs_by_station_date: dict[str, dict[date, float]] | None = None,
) -> ShadowEvalReport:
    """Score shadow-audit records against settled hourly METAR or daily NWS CLI outcomes."""
    fees = fee_model or KalshiFeeModel()
    ref_now = now or datetime.now(UTC)
    cli_map = cli_highs_by_station_date or {}

    settled_events = 0
    pending_events = 0

    model_sq_errors: list[float] = []
    market_sq_errors: list[float] = []
    disagreement_x: list[float] = []
    disagreement_y: list[float] = []

    sig_wins = 0
    sig_total = 0
    gross_pnl = 0.0
    total_fees = 0.0

    station_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "events": 0,
            "signals": 0,
            "wins": 0,
            "net_pnl_usd": 0.0,
            "model_sq_err": [],
            "market_sq_err": [],
        }
    )

    for rec in records:
        station_id = str(rec.get("station_id", "")).upper()
        extra = rec.get("extra") or {}
        is_daily = isinstance(extra, dict) and extra.get("market_type") == "daily_high"

        realized_val: float | None = None
        if is_daily:
            td_raw = extra.get("target_date")
            if not station_id or not isinstance(td_raw, str):
                continue
            td = date.fromisoformat(td_raw[:10])
            realized_val = cli_map.get(station_id, {}).get(td)
            if realized_val is None:
                pending_events += 1
                continue
        else:
            target_raw = rec.get("target_time")
            if not station_id or not isinstance(target_raw, str):
                continue
            target_dt = datetime.fromisoformat(target_raw.replace("Z", "+00:00"))
            target_hour = _floor_hour_utc(target_dt)

            if target_hour > ref_now:
                pending_events += 1
                continue

            obs_map = obs_by_station_hour.get(station_id, {})
            settled_obs = obs_map.get(target_hour)
            if settled_obs is None:
                pending_events += 1
                continue
            realized_val = float(settled_obs.actual_value)

        settled_events += 1
        st = station_stats[station_id]
        st["events"] += 1

        for rung in rec.get("rungs", []):
            p_model = rung.get("model_prob")
            if p_model is None:
                continue
            p_m = float(p_model)
            ctype = ContractType(str(rung.get("contract_type", ContractType.AT_OR_ABOVE.value)))
            thresh = float(rung["threshold"])
            upper = rung.get("upper_threshold")
            upper_f = float(upper) if upper is not None else None

            settled_yes = contract_resolves_yes(
                contract_type=ctype,
                threshold=thresh,
                realized_value=realized_val,
                upper_threshold=upper_f,
            )
            y_bin = 1.0 if settled_yes else 0.0

            m_err = (p_m - y_bin) ** 2
            model_sq_errors.append(m_err)
            st["model_sq_err"].append(m_err)

            mid = rung.get("midpoint")
            if mid is not None:
                mid_f = float(mid)
                mkt_err = (mid_f - y_bin) ** 2
                market_sq_errors.append(mkt_err)
                st["market_sq_err"].append(mkt_err)
                disagreement_x.append(p_m - mid_f)
                disagreement_y.append(y_bin - mid_f)

            sig_side_raw = rung.get("signal_side")
            sig_price = rung.get("signal_price")
            if sig_side_raw is not None and sig_price is not None:
                side = OrderSide(str(sig_side_raw))
                price = float(sig_price)
                qty = max(1, int(contracts_per_signal))
                payout = 1.0 if settled_yes else 0.0
                g_pnl = (payout - price if side == OrderSide.BUY_YES else price - payout) * qty
                fee_usd = fees.total_fee_usd(price, qty, side)
                n_pnl = g_pnl - fee_usd

                sig_total += 1
                if n_pnl > 0.0:
                    sig_wins += 1
                gross_pnl += g_pnl
                total_fees += fee_usd

                st["signals"] += 1
                if n_pnl > 0.0:
                    st["wins"] += 1
                st["net_pnl_usd"] += n_pnl

    model_bs = float(np.mean(model_sq_errors)) if model_sq_errors else None
    market_bs = float(np.mean(market_sq_errors)) if market_sq_errors else None
    bss = (
        round(1.0 - (model_bs / market_bs), 4)
        if (model_bs is not None and market_bs is not None and market_bs > 1e-12)
        else None
    )
    pearson_r, spearman_r = edge_realized_correlation(disagreement_x, disagreement_y)

    compiled_stations: dict[str, dict[str, Any]] = {}
    for st_id, st_data in sorted(station_stats.items()):
        n_sig = int(st_data["signals"])
        m_list = st_data["model_sq_err"]
        k_list = st_data["market_sq_err"]
        compiled_stations[st_id] = {
            "events": int(st_data["events"]),
            "signals": n_sig,
            "win_rate": round(st_data["wins"] / n_sig, 4) if n_sig > 0 else 0.0,
            "net_pnl_usd": round(float(st_data["net_pnl_usd"]), 4),
            "model_brier": round(float(np.mean(m_list)), 4) if m_list else None,
            "market_brier": round(float(np.mean(k_list)), 4) if k_list else None,
        }

    return ShadowEvalReport(
        total_logged_events=len(records),
        settled_events=settled_events,
        pending_events=pending_events,
        rungs_evaluated=len(model_sq_errors),
        signals_evaluated=sig_total,
        win_rate=(sig_wins / sig_total) if sig_total > 0 else 0.0,
        gross_pnl_usd=round(gross_pnl, 4),
        total_fees_usd=round(total_fees, 4),
        net_pnl_usd=round(gross_pnl - total_fees, 4),
        model_brier_score=round(model_bs, 6) if model_bs is not None else None,
        market_mid_brier_score=round(market_bs, 6) if market_bs is not None else None,
        bss_vs_market=bss,
        disagreement_corr_pearson=pearson_r,
        disagreement_corr_spearman=spearman_r,
        per_station=compiled_stations,
    )


async def evaluate_shadow_log_file(
    log_path: str | Path,
    contracts_per_signal: int = 1,
    asos_client: IEMHistoricalASOSClient | None = None,
    cli_client: IEMNWSCLIClient | None = None,
) -> ShadowEvalReport:
    """Load `log_path`, fetch settled IEM ASOS / NWS CLI outcomes, and score."""
    records = load_shadow_records(log_path)
    if not records:
        return ShadowEvalReport(
            total_logged_events=0,
            settled_events=0,
            pending_events=0,
            rungs_evaluated=0,
            signals_evaluated=0,
        )

    date_ranges: dict[str, tuple[datetime, datetime]] = {}
    cli_years: set[tuple[str, int]] = set()
    now = datetime.now(UTC)
    for rec in records:
        st_id = str(rec.get("station_id", "")).upper()
        extra = rec.get("extra") or {}
        if isinstance(extra, dict) and extra.get("market_type") == "daily_high":
            td_raw = extra.get("target_date")
            if st_id and isinstance(td_raw, str):
                cli_years.add((st_id, date.fromisoformat(td_raw[:10]).year))
            continue

        t_raw = rec.get("target_time")
        if not st_id or not isinstance(t_raw, str):
            continue
        dt = datetime.fromisoformat(t_raw.replace("Z", "+00:00"))
        if dt > now:
            continue
        prev = date_ranges.get(st_id)
        if prev is None:
            date_ranges[st_id] = (dt, dt)
        else:
            date_ranges[st_id] = (min(prev[0], dt), max(prev[1], dt))

    client = asos_client or IEMHistoricalASOSClient()
    obs_by_station: dict[str, dict[datetime, LiveSensorReading]] = {}
    stations = list(date_ranges.keys())
    for idx, st_id in enumerate(stations):
        if idx > 0:
            await asyncio.sleep(0.5)
        obs_by_station[st_id] = await client.fetch_observations(
            st_id,
            start_date=(date_ranges[st_id][0] - timedelta(days=1)).date(),
            end_date=(date_ranges[st_id][1] + timedelta(days=1)).date(),
        )

    cli_highs_by_station_date: dict[str, dict[date, float]] = defaultdict(dict)
    if cli_years:
        nws_cli = cli_client or IEMNWSCLIClient()
        for idx, (st_id, yr) in enumerate(sorted(cli_years)):
            if idx > 0:
                await asyncio.sleep(0.3)
            cli_recs = await nws_cli.fetch_year(st_id, yr)
            for cr in cli_recs:
                if cr.high_f is not None:
                    cli_highs_by_station_date[st_id][cr.trade_date] = cr.high_f

    return evaluate_shadow_records(
        records=records,
        obs_by_station_hour=obs_by_station,
        contracts_per_signal=contracts_per_signal,
        now=now,
        cli_highs_by_station_date=cli_highs_by_station_date,
    )
