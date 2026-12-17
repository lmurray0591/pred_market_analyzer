"""Automated evaluation of `logs/shadow_audit.jsonl` against settled IEM ASOS METARs.

Computes:
1. Realized Net P&L, Gross P&L, Fees, and Win Rate on triggered signals.
2. Model Brier Score vs. Kalshi Opening Midpoint Brier Score (Brier Skill Score vs. Market).
3. Market-Disagreement Correlation (Pearson & Spearman between `model_prob - mid` and `y - mid`).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.data.daily_feeds import IEMNWSCLIClient
from src.data.features import LiveSensorReading
from src.data.historical import IEMHistoricalASOSClient, _floor_hour_utc
from src.data.live_feeds import DEFAULT_HTTP_HEADERS
from src.execution.edge import FeeModel, KalshiFeeModel
from src.models.ensemble import edge_realized_correlation
from src.schemas import ContractType, OrderSide, contract_resolves_yes

logger = logging.getLogger(__name__)

KALSHI_PUBLIC_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


class ShadowEvalReport(BaseModel):
    """Summary of live shadow-audit performance against settled Kalshi / METAR outcomes."""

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


def _extract_kalshi_market_settlement(
    market: dict[str, Any],
    results_by_market: dict[str, bool],
    values_by_event: dict[str, float],
    fallback_event_id: str | None = None,
) -> bool:
    """Extract official Kalshi result/expiration_value; return True if market is settled."""
    ticker = str(market.get("ticker") or "").strip()
    ev_ticker = str(market.get("event_ticker") or fallback_event_id or "").strip().upper()
    result_raw = str(market.get("result") or "").strip().lower()
    status_raw = str(market.get("status") or "").strip().lower()
    is_settled = result_raw in ("yes", "no") or status_raw in ("settled", "finalized")

    if ticker and result_raw == "yes":
        results_by_market[ticker] = True
    elif ticker and result_raw == "no":
        results_by_market[ticker] = False

    if is_settled:
        exp_raw = market.get("expiration_value")
        if ev_ticker and exp_raw is not None:
            exp_str = str(exp_raw).strip()
            if exp_str:
                try:
                    values_by_event[ev_ticker] = float(exp_str)
                except ValueError:
                    pass
    return is_settled


async def fetch_kalshi_settled_outcomes(
    market_ids_or_events: Sequence[str],
    client: httpx.AsyncClient | None = None,
    base_url: str = KALSHI_PUBLIC_BASE_URL,
    timeout: float = 10.0,
    pending_events_out: set[str] | None = None,
) -> tuple[dict[str, bool], dict[str, float]]:
    """Fetch official Kalshi `result` and `expiration_value` for `KXTEMP*`/`KXHIGH*`/`KXLOW*` events.

    When `pending_events_out` is provided, any Kalshi event returned by the API whose markets
    are not yet settled/finalized is recorded in `pending_events_out` so callers keep it
    pending rather than prematurely falling back to single-station ASOS or NWS CLI.
    """
    unique_ids: list[str] = []
    seen: set[str] = set()
    for raw in market_ids_or_events:
        cleaned = str(raw).strip()
        key = cleaned.upper()
        if not key or not key.startswith(("KXTEMP", "KXHIGH", "KXLOW")) or key in seen:
            continue
        seen.add(key)
        unique_ids.append(cleaned)

    results_by_market: dict[str, bool] = {}
    values_by_event: dict[str, float] = {}
    if not unique_ids:
        return results_by_market, values_by_event

    base = base_url.rstrip("/")

    async def _query(http_client: httpx.AsyncClient) -> None:
        for idx, ident in enumerate(unique_ids):
            if idx > 0 and client is None:
                await asyncio.sleep(0.15)
            try:
                resp = await http_client.get(
                    f"{base}/markets",
                    params={"event_ticker": ident, "limit": 200},
                )
                markets: list[dict[str, Any]] = []
                if resp.status_code == 200:
                    payload = resp.json()
                    raw_markets = payload.get("markets") if isinstance(payload, dict) else None
                    if isinstance(raw_markets, list):
                        markets = [m for m in raw_markets if isinstance(m, dict)]

                if not markets and ident.count("-") >= 2:
                    resp_single = await http_client.get(f"{base}/markets/{ident}")
                    if resp_single.status_code == 200:
                        payload_single = resp_single.json()
                        if isinstance(payload_single, dict):
                            m_obj = payload_single.get("market") or payload_single
                            if isinstance(m_obj, dict) and m_obj.get("ticker"):
                                markets = [m_obj]

                any_settled = False
                seen_events: set[str] = set()
                for market in markets:
                    ev_key = str(
                        market.get("event_ticker") or (ident if ident.count("-") < 2 else "")
                    ).strip().upper()
                    if ev_key:
                        seen_events.add(ev_key)
                    if _extract_kalshi_market_settlement(
                        market=market,
                        results_by_market=results_by_market,
                        values_by_event=values_by_event,
                        fallback_event_id=ident if ident.count("-") < 2 else None,
                    ):
                        any_settled = True

                if pending_events_out is not None and markets and not any_settled:
                    for ev_key in seen_events:
                        pending_events_out.add(ev_key)
            except Exception as exc:
                logger.warning("Kalshi settlement fetch failed for %s: %s", ident, exc)

    if client is not None:
        await _query(client)
    else:
        async with httpx.AsyncClient(timeout=timeout, headers=DEFAULT_HTTP_HEADERS) as managed:
            await _query(managed)

    return results_by_market, values_by_event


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
    kalshi_results_by_market: dict[str, bool] | None = None,
    kalshi_values_by_event: dict[str, float] | None = None,
    pending_kalshi_events: set[str] | None = None,
) -> ShadowEvalReport:
    """Score shadow-audit records against official Kalshi settlements, METARs, or NWS CLI."""
    fees = fee_model or KalshiFeeModel()
    ref_now = now or datetime.now(UTC)
    cli_map = cli_highs_by_station_date or {}
    kalshi_results = kalshi_results_by_market or {}
    kalshi_values = {k.strip().upper(): float(v) for k, v in (kalshi_values_by_event or {}).items()}
    pending_kalshi = {ev.strip().upper() for ev in (pending_kalshi_events or set())}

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
        event_id_upper = str(rec.get("event_id", "")).strip().upper()
        extra = rec.get("extra") or {}
        is_daily = isinstance(extra, dict) and extra.get("market_type") == "daily_high"
        rungs = rec.get("rungs", [])

        realized_val: float | None = None
        has_kalshi_rung_results = False
        if is_daily:
            scored_rungs = [r for r in rungs if r.get("model_prob") is not None]
            has_kalshi_rung_results = bool(scored_rungs) and all(
                str(r.get("market_id", "")) in kalshi_results for r in scored_rungs
            )
            kalshi_exp_val = kalshi_values.get(event_id_upper) if event_id_upper else None
            if kalshi_exp_val is not None:
                realized_val = kalshi_exp_val
            elif has_kalshi_rung_results:
                pass
            elif event_id_upper and event_id_upper in pending_kalshi:
                pending_events += 1
                continue
            else:
                td_raw = extra.get("target_date")
                if not station_id or not isinstance(td_raw, str):
                    continue
                td = date.fromisoformat(td_raw[:10])
                realized_val = cli_map.get(station_id, {}).get(td)
                if realized_val is None:
                    pending_events += 1
                    continue
        else:
            scored_rungs = [r for r in rungs if r.get("model_prob") is not None]
            has_kalshi_rung_results = bool(scored_rungs) and all(
                str(r.get("market_id", "")) in kalshi_results for r in scored_rungs
            )
            kalshi_exp_val = kalshi_values.get(event_id_upper) if event_id_upper else None

            if kalshi_exp_val is not None:
                realized_val = kalshi_exp_val
            elif has_kalshi_rung_results:
                pass
            elif event_id_upper and event_id_upper in pending_kalshi:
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

        for rung in rungs:
            p_model = rung.get("model_prob")
            if p_model is None:
                continue
            p_m = float(p_model)
            market_id = str(rung.get("market_id", ""))

            if market_id and market_id in kalshi_results:
                settled_yes = bool(kalshi_results[market_id])
            elif realized_val is not None:
                ctype = ContractType(
                    str(rung.get("contract_type", ContractType.AT_OR_ABOVE.value))
                )
                thresh = float(rung["threshold"])
                upper = rung.get("upper_threshold")
                upper_f = float(upper) if upper is not None else None
                settled_yes = contract_resolves_yes(
                    contract_type=ctype,
                    threshold=thresh,
                    realized_value=realized_val,
                    upper_threshold=upper_f,
                )
            else:
                continue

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
    kalshi_client: httpx.AsyncClient | None = None,
    kalshi_results_by_market: dict[str, bool] | None = None,
    kalshi_values_by_event: dict[str, float] | None = None,
) -> ShadowEvalReport:
    """Load `log_path`, fetch official Kalshi / IEM ASOS / NWS CLI outcomes, and score."""
    records = load_shadow_records(log_path)
    if not records:
        return ShadowEvalReport(
            total_logged_events=0,
            settled_events=0,
            pending_events=0,
            rungs_evaluated=0,
            signals_evaluated=0,
        )

    now = datetime.now(UTC)
    kalshi_events_to_fetch: list[str] = []
    for rec in records:
        ev_id = str(rec.get("event_id", "")).strip()
        ev_upper = ev_id.upper()
        extra = rec.get("extra") or {}
        is_daily = isinstance(extra, dict) and extra.get("market_type") == "daily_high"
        if is_daily:
            if ev_upper.startswith(("KXHIGH", "KXLOW")):
                kalshi_events_to_fetch.append(ev_id)
            continue
        t_raw = rec.get("target_time")
        if ev_upper.startswith("KXTEMP") and isinstance(t_raw, str):
            dt = datetime.fromisoformat(t_raw.replace("Z", "+00:00"))
            if dt <= now:
                kalshi_events_to_fetch.append(ev_id)

    resolved_kalshi_results = dict(kalshi_results_by_market or {})
    resolved_kalshi_values = {
        k.strip().upper(): float(v) for k, v in (kalshi_values_by_event or {}).items()
    }
    pending_kalshi_events: set[str] = set()
    if (
        kalshi_results_by_market is None
        and kalshi_values_by_event is None
        and kalshi_events_to_fetch
        and (kalshi_client is not None or (asos_client is None and cli_client is None))
    ):
        fetched_results, fetched_values = await fetch_kalshi_settled_outcomes(
            kalshi_events_to_fetch,
            client=kalshi_client,
            pending_events_out=pending_kalshi_events,
        )
        resolved_kalshi_results.update(fetched_results)
        resolved_kalshi_values.update(fetched_values)

    date_ranges: dict[str, tuple[datetime, datetime]] = {}
    cli_years: set[tuple[str, int]] = set()
    for rec in records:
        st_id = str(rec.get("station_id", "")).upper()
        ev_id_upper = str(rec.get("event_id", "")).strip().upper()
        extra = rec.get("extra") or {}

        # Skip ASOS/CLI fallback fetch when Kalshi settlement already covers or marks this event pending
        rungs = rec.get("rungs", [])
        scored_rungs = [r for r in rungs if r.get("model_prob") is not None]
        has_kalshi_rungs = bool(scored_rungs) and all(
            str(r.get("market_id", "")) in resolved_kalshi_results for r in scored_rungs
        )
        if (
            ev_id_upper in resolved_kalshi_values
            or has_kalshi_rungs
            or ev_id_upper in pending_kalshi_events
        ):
            continue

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

    obs_by_station: dict[str, dict[datetime, LiveSensorReading]] = {}
    if date_ranges:
        client = asos_client or IEMHistoricalASOSClient()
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
        kalshi_results_by_market=resolved_kalshi_results,
        kalshi_values_by_event=resolved_kalshi_values,
        pending_kalshi_events=pending_kalshi_events,
    )
