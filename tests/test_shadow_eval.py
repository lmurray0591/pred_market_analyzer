"""Unit tests for automated shadow-audit evaluation (`evaluate-shadow`)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from src.data.historical import IEMHistoricalASOSClient
from src.data.shadow_eval import evaluate_shadow_log_file


@pytest.mark.asyncio
async def test_evaluate_shadow_log_file_computes_pnl_brier_and_disagreement_corr(
    tmp_path: Path,
) -> None:
    t1 = datetime(2026, 8, 9, 15, 0, tzinfo=UTC)
    t2 = datetime(2026, 8, 9, 16, 0, tzinfo=UTC)
    t_future = datetime.now(UTC) + timedelta(hours=3)

    # Event 1 (KLAX, t1): settled at 72.0°F.
    # - T71: model=0.90 vs mid=0.50, BUY_YES @ 0.52 -> wins!
    # - T73: model=0.10 vs mid=0.50, SELL_YES @ 0.48 -> wins!
    # Event 2 (KLAX, t2): settled at 70.0°F.
    # - T71: model=0.15 vs mid=0.55, SELL_YES @ 0.53 -> wins!
    # Event 3 (KLAX, future): pending.
    records = [
        {
            "event_id": "KXTEMPLAXHS-EV1",
            "station_id": "KLAX",
            "target_time": t1.isoformat(),
            "rungs": [
                {
                    "market_id": "EV1-T71",
                    "threshold": 71.0,
                    "contract_type": "at_or_above",
                    "midpoint": 0.50,
                    "model_prob": 0.90,
                    "signal_side": "buy_yes",
                    "signal_price": 0.52,
                },
                {
                    "market_id": "EV1-T73",
                    "threshold": 73.0,
                    "contract_type": "at_or_above",
                    "midpoint": 0.50,
                    "model_prob": 0.10,
                    "signal_side": "sell_yes",
                    "signal_price": 0.48,
                },
            ],
        },
        {
            "event_id": "KXTEMPLAXHS-EV2",
            "station_id": "KLAX",
            "target_time": t2.isoformat(),
            "rungs": [
                {
                    "market_id": "EV2-T71",
                    "threshold": 71.0,
                    "contract_type": "at_or_above",
                    "midpoint": 0.55,
                    "model_prob": 0.15,
                    "signal_side": "sell_yes",
                    "signal_price": 0.53,
                }
            ],
        },
        {
            "event_id": "KXTEMPLAXHS-FUTURE",
            "station_id": "KLAX",
            "target_time": t_future.isoformat(),
            "rungs": [
                {
                    "market_id": "FUT-T71",
                    "threshold": 71.0,
                    "contract_type": "at_or_above",
                    "midpoint": 0.50,
                    "model_prob": 0.80,
                    "signal_side": "buy_yes",
                    "signal_price": 0.52,
                }
            ],
        },
    ]
    log_file = tmp_path / "shadow.jsonl"
    log_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    asos_csv = "\n".join(
        [
            "station,valid,tmpf,dwpf,drct,sknt,alti,mslp,skyc1,skyc2,skyc3,metar",
            "LAX,2026-08-09 14:53,72.0,60.0,250,8,29.92,1013.2,CLR,M,M,M",
            "LAX,2026-08-09 15:53,70.0,60.0,250,8,29.92,1013.2,CLR,M,M,M",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=asos_csv)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await evaluate_shadow_log_file(
            log_path=log_file,
            contracts_per_signal=10,
            asos_client=IEMHistoricalASOSClient(client=client),
        )

    assert report.total_logged_events == 3
    assert report.settled_events == 2
    assert report.pending_events == 1
    assert report.rungs_evaluated == 3
    assert report.signals_evaluated == 3
    assert report.win_rate == pytest.approx(1.0)
    assert report.net_pnl_usd > 0.0
    assert report.model_brier_score is not None
    assert report.market_mid_brier_score is not None
    assert report.model_brier_score < report.market_mid_brier_score
    assert report.bss_vs_market is not None and report.bss_vs_market > 0.8
    assert report.disagreement_corr_pearson is not None and report.disagreement_corr_pearson > 0.9
    assert "KLAX" in report.per_station


@pytest.mark.asyncio
async def test_evaluate_shadow_daily_high_uses_nws_cli_settlements(tmp_path: Path) -> None:
    from src.data.daily_feeds import IEMNWSCLIClient

    daily_rec = {
        "event_id": "KXHIGHLAX-26DEC13",
        "station_id": "KLAX",
        "target_time": "2026-12-14T07:59:00+00:00",
        "extra": {"market_type": "daily_high", "target_date": "2026-12-13"},
        "rungs": [
            {
                "market_id": "KXHIGHLAX-26DEC13-B68.5",
                "threshold": 68.0,
                "upper_threshold": 69.0,
                "contract_type": "between",
                "midpoint": 0.25,
                "model_prob": 0.60,
                "signal_side": "buy_yes",
                "signal_price": 0.27,
            },
            {
                "market_id": "KXHIGHLAX-26DEC13-T70",
                "threshold": 70.0,
                "upper_threshold": None,
                "contract_type": "at_or_above",
                "midpoint": 0.30,
                "model_prob": 0.05,
                "signal_side": "sell_yes",
                "signal_price": 0.28,
            },
        ],
    }
    log_file = tmp_path / "shadow_daily.jsonl"
    log_file.write_text(json.dumps(daily_rec) + "\n", encoding="utf-8")

    def cli_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [{"valid": "2026-12-13", "high": 68, "low": 49}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(cli_handler)) as client:
        report = await evaluate_shadow_log_file(
            log_path=log_file,
            contracts_per_signal=10,
            cli_client=IEMNWSCLIClient(client=client),
        )

    assert report.settled_events == 1
    assert report.signals_evaluated == 2
    assert report.win_rate == pytest.approx(1.0)
    assert report.net_pnl_usd > 0.0
    assert report.model_brier_score is not None and report.market_mid_brier_score is not None
    assert report.model_brier_score < report.market_mid_brier_score
