"""Local JSONL trade ledger for live Kalshi fills."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.schemas import OrderFill, OrderSide


@dataclass(frozen=True)
class TradeLogSummary:
    """Aggregated cost and fill summary from a local JSONL trade log."""

    total_trades: int
    total_contracts: int
    total_contract_cost_usd: float
    total_fees_usd: float
    total_outlay_usd: float
    avg_contract_cost: float
    by_station: dict[str, dict[str, float | int]]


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


def summarize_trade_log(log_path: Path) -> TradeLogSummary:
    """Compute cost and per-station summary from a local JSONL trade log."""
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

    avg_cost = total_contract_cost_usd / total_contracts if total_contracts > 0 else 0.0
    return TradeLogSummary(
        total_trades=total_trades,
        total_contracts=total_contracts,
        total_contract_cost_usd=round(total_contract_cost_usd, 4),
        total_fees_usd=round(total_fees_usd, 4),
        total_outlay_usd=round(total_contract_cost_usd + total_fees_usd, 4),
        avg_contract_cost=round(avg_cost, 4),
        by_station=dict(station_acc),
    )
