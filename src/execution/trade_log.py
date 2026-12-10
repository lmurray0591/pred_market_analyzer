"""Local JSONL trade ledger and automated Kalshi settlement reconciler for live fills."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from src.schemas import OrderFill, OrderSide


@dataclass(frozen=True)
class TradeLogSummary:
    """Aggregated cost, fill, and settled P&L summary from a local JSONL trade log."""

    total_trades: int
    total_contracts: int
    total_contract_cost_usd: float
    total_fees_usd: float
    total_outlay_usd: float
    avg_contract_cost: float
    by_station: dict[str, dict[str, float | int]]
    settled_trades: int = 0
    wins: int = 0
    losses: int = 0
    realized_pnl_usd: float = 0.0
    by_station_pnl: dict[str, float] = field(default_factory=dict)


def contract_cost_per_lot(side: OrderSide, average_yes_price: float) -> float:
    """Return USD cost per $1-payout contract for BUY_YES or SELL_YES (BUY_NO)."""
    if side == OrderSide.BUY_YES:
        return float(average_yes_price)
    return float(1.0 - average_yes_price)


def append_trade_fills(
    log_path: Path,
    *,
    event_id: str,
    station_id: str,
    fills: list[OrderFill],
    regime: str = "steady",
) -> int:
    """Append live (non-dry-run) OrderFill records to a local JSONL ledger."""
    live_fills = [f for f in fills if not f.is_dry_run and f.filled_quantity > 0]
    if not live_fills:
        return 0

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        for fill in live_fills:
            unit_cost = contract_cost_per_lot(fill.side, fill.average_price)
            contract_cost_usd = unit_cost * fill.filled_quantity
            record: dict[str, Any] = {
                "timestamp": fill.timestamp.isoformat(),
                "order_id": fill.order_id,
                "client_order_id": fill.client_order_id,
                "event_id": event_id,
                "station_id": station_id,
                "regime": regime,
                "market_id": fill.market_id,
                "threshold": fill.threshold,
                "side": fill.side.value,
                "status": fill.status.value,
                "quantity": fill.filled_quantity,
                "entry_yes_price": round(fill.average_price, 4),
                "contract_cost_per_lot": round(unit_cost, 4),
                "contract_cost_usd": round(contract_cost_usd, 4),
                "fee_usd": round(fill.fee_usd, 4),
                "total_outlay_usd": round(contract_cost_usd + fill.fee_usd, 4),
            }
            fh.write(json.dumps(record) + "\n")
    return len(live_fills)


async def reconcile_settled_trades(
    log_path: Path,
    base_url: str = "https://api.elections.kalshi.com/trade-api/v2",
    http_client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """Query Kalshi public market status for unsettled rows in `log_path` and persist realized P&L.

    Returns the list of newly settled trade records reconciled during this call.
    """
    if not log_path.exists():
        return []

    raw_lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        return []

    records: list[dict[str, Any]] = [json.loads(ln) for ln in raw_lines]
    unsettled_indices = [
        idx for idx, rec in enumerate(records) if rec.get("settled_result") not in {"yes", "no"}
    ]
    if not unsettled_indices:
        return []

    newly_settled: list[dict[str, Any]] = []

    async def _run_with_client(client: httpx.AsyncClient) -> None:
        for idx in unsettled_indices:
            rec = records[idx]
            market_id = str(rec.get("market_id", "")).strip()
            if not market_id:
                continue
            try:
                resp = await client.get(f"/markets/{market_id}")
                if resp.status_code != 200:
                    continue
                mkt = resp.json().get("market", {})
            except Exception:
                continue

            res = str(mkt.get("result") or "").lower()
            if res not in {"yes", "no"}:
                continue

            side = str(rec.get("side", ""))
            qty = int(rec.get("quantity", 0))
            outlay = float(rec.get("total_outlay_usd", 0.0))
            won = (res == "yes" and side == OrderSide.BUY_YES.value) or (
                res == "no" and side == OrderSide.SELL_YES.value
            )
            payout = float(qty) if won else 0.0
            pnl = round(payout - outlay, 4)

            rec["settled_result"] = res
            rec["expiration_value"] = mkt.get("expiration_value")
            rec["won"] = won
            rec["payout_usd"] = round(payout, 4)
            rec["realized_pnl_usd"] = pnl
            newly_settled.append(rec)

    if http_client is not None:
        await _run_with_client(http_client)
    else:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
            await _run_with_client(client)

    if newly_settled:
        log_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n",
            encoding="utf-8",
        )
    return newly_settled


def summarize_trade_log(log_path: Path) -> TradeLogSummary:
    """Compute cost, win rate, and per-station realized P&L summary from a local JSONL trade log."""
    if not log_path.exists():
        return TradeLogSummary(
            total_trades=0,
            total_contracts=0,
            total_contract_cost_usd=0.0,
            total_fees_usd=0.0,
            total_outlay_usd=0.0,
            avg_contract_cost=0.0,
            by_station={},
        )

    total_trades = 0
    total_contracts = 0
    total_contract_cost_usd = 0.0
    total_fees_usd = 0.0
    settled_trades = 0
    wins = 0
    losses = 0
    realized_pnl_usd = 0.0
    station_pnl: dict[str, float] = defaultdict(float)
    station_acc: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"trades": 0, "contracts": 0, "contract_cost_usd": 0.0, "fees_usd": 0.0}
    )

    for line in log_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        rec = json.loads(raw)
        qty = int(rec.get("quantity", 0))
        cost = float(rec.get("contract_cost_usd", 0.0))
        fee = float(rec.get("fee_usd", 0.0))
        station = str(rec.get("station_id", "UNKNOWN"))

        total_trades += 1
        total_contracts += qty
        total_contract_cost_usd += cost
        total_fees_usd += fee

        st = station_acc[station]
        st["trades"] = int(st["trades"]) + 1
        st["contracts"] = int(st["contracts"]) + qty
        st["contract_cost_usd"] = round(float(st["contract_cost_usd"]) + cost, 4)
        st["fees_usd"] = round(float(st["fees_usd"]) + fee, 4)

        if rec.get("settled_result") in {"yes", "no"}:
            settled_trades += 1
            if rec.get("won"):
                wins += 1
            else:
                losses += 1
            pnl = float(rec.get("realized_pnl_usd", 0.0))
            realized_pnl_usd += pnl
            station_pnl[station] = round(station_pnl[station] + pnl, 4)

    avg_cost = total_contract_cost_usd / total_contracts if total_contracts > 0 else 0.0
    return TradeLogSummary(
        total_trades=total_trades,
        total_contracts=total_contracts,
        total_contract_cost_usd=round(total_contract_cost_usd, 4),
        total_fees_usd=round(total_fees_usd, 4),
        total_outlay_usd=round(total_contract_cost_usd + total_fees_usd, 4),
        avg_contract_cost=round(avg_cost, 4),
        by_station=dict(station_acc),
        settled_trades=settled_trades,
        wins=wins,
        losses=losses,
        realized_pnl_usd=round(realized_pnl_usd, 4),
        by_station_pnl=dict(station_pnl),
    )
