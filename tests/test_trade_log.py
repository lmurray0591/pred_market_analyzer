from __future__ import annotations

from pathlib import Path

from src.execution.trade_log import append_trade_fills, summarize_trade_log
from src.schemas import OrderFill, OrderSide, OrderStatus


def test_append_and_summarize_trade_log(tmp_path: Path) -> None:
    log_path = tmp_path / "live_trades.jsonl"
    fills = [
        OrderFill(
            order_id="ord-paper",
            client_order_id="cid-paper",
            event_id="EVT1",
            market_id="MKT-PAPER",
            threshold=65.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.FILLED,
            filled_quantity=2,
            average_price=0.50,
            fee_usd=0.04,
            is_dry_run=True,
        ),
        OrderFill(
            order_id="ord-yes",
            client_order_id="cid-yes",
            event_id="EVT1",
            market_id="MKT-YES",
            threshold=66.0,
            side=OrderSide.BUY_YES,
            status=OrderStatus.FILLED,
            filled_quantity=2,
            average_price=0.40,
            fee_usd=0.04,
            is_dry_run=False,
        ),
        OrderFill(
            order_id="ord-no",
            client_order_id="cid-no",
            event_id="EVT2",
            market_id="MKT-NO",
            threshold=34.0,
            side=OrderSide.SELL_YES,
            status=OrderStatus.FILLED,
            filled_quantity=2,
            average_price=0.45,
            fee_usd=0.04,
            is_dry_run=False,
        ),
    ]

    logged = append_trade_fills(log_path, event_id="EVT1", station_id="KNYC", fills=fills)
    assert logged == 2

    summary = summarize_trade_log(log_path)
    assert summary.total_trades == 2
    assert summary.total_contracts == 4
    # BUY_YES @ 0.40 -> 0.80; SELL_YES (BUY_NO) @ 0.45 YES -> 0.55 * 2 = 1.10; total = 1.90
    assert summary.total_contract_cost_usd == 1.90
    assert summary.total_fees_usd == 0.08
    assert summary.total_outlay_usd == 1.98
    assert summary.avg_contract_cost == 0.475
    assert summary.by_station["KNYC"]["trades"] == 2
