"""Unit tests for Kalshi API v2 RSA-PSS authentication and live order/cancel/balance transport."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from pydantic import SecretStr

from src.cli import run_live_snipe
from src.execution.adapter import KalshiAdapter, KalshiCredentials
from src.schemas import (
    LIVE_TRADING_CONFIRMATION_PHRASE,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    SniperConfig,
    TradingMode,
)


def _generate_test_rsa_keypair() -> tuple[rsa.RSAPrivateKey, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    return private_key, pem


def test_kalshi_rsa_pss_auth_headers_cryptographically_valid() -> None:
    private_key, pem = _generate_test_rsa_keypair()
    creds = KalshiCredentials(
        api_key_id="test-key-uuid-1234",
        private_key_pem=SecretStr(pem),
    )
    adapter = KalshiAdapter(credentials=creds, dry_run=False)

    ts_ms = 1765740000123
    headers = adapter.build_auth_headers(
        method="POST",
        path="/portfolio/orders?status=resting",
        timestamp_ms=ts_ms,
    )

    assert headers["KALSHI-ACCESS-KEY"] == "test-key-uuid-1234"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == str(ts_ms)

    # Verify signature against the exact Kalshi v2 message (query string stripped)
    expected_msg = f"{ts_ms}POST/trade-api/v2/portfolio/orders".encode()
    sig_bytes = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    private_key.public_key().verify(
        sig_bytes,
        expected_msg,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )


def test_kalshi_credentials_from_env_file_and_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pem = _generate_test_rsa_keypair()
    pem_file = tmp_path / "kalshi.pem"
    pem_file.write_text(pem, encoding="utf-8")

    monkeypatch.setenv("KALSHI_API_KEY_ID", "env-key-1")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", str(pem_file))
    monkeypatch.delenv("KALSHI_PRIVATE_KEY_PEM", raising=False)

    creds = KalshiCredentials.from_env()
    assert creds.is_configured
    assert creds.api_key_id == "env-key-1"
    assert "BEGIN PRIVATE KEY" in creds.private_key_pem.get_secret_value()


@pytest.mark.asyncio
async def test_kalshi_live_submit_order_cancel_and_balance() -> None:
    _, pem = _generate_test_rsa_keypair()
    creds = KalshiCredentials(api_key_id="live-key-id", private_key_pem=SecretStr(pem))

    seen_requests: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path, dict(request.headers)))
        assert "kalshi-access-key" in request.headers
        assert "kalshi-access-signature" in request.headers
        assert "kalshi-access-timestamp" in request.headers

        if request.url.path.endswith("/portfolio/balance") and request.method == "GET":
            return httpx.Response(200, json={"balance": 25450})

        if request.url.path.endswith("/portfolio/events/orders") and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            assert body["self_trade_prevention_type"] == "taker_at_cross"
            if body["side"] == "bid":
                assert body["count"] == "10.00"
                assert body["price"] == "0.4200"
                return httpx.Response(
                    201,
                    json={
                        "order_id": "ord-yes-1",
                        "client_order_id": body["client_order_id"],
                        "fill_count": "10.00",
                        "remaining_count": "0.00",
                        "average_fill_price": "0.4200",
                        "average_fee_paid": "0.0170",
                        "ts_ms": 1765740000123,
                    },
                )
            # SELL_YES -> side == "ask": 5 of 10 filled at YES price 0.40
            assert body["side"] == "ask"
            return httpx.Response(
                201,
                json={
                    "order_id": "ord-no-2",
                    "client_order_id": body["client_order_id"],
                    "fill_count": "5.00",
                    "remaining_count": "0.00",
                    "average_fill_price": "0.4000",
                    "average_fee_paid": "0.0180",
                    "ts_ms": 1765740000124,
                },
            )

        if request.url.path.endswith("/portfolio/orders") and request.method == "GET":
            return httpx.Response(
                200,
                json={"orders": [{"order_id": "rest-1"}, {"order_id": "rest-2"}]},
            )

        if "/portfolio/events/orders/rest-" in request.url.path and request.method == "DELETE":
            return httpx.Response(200, json={"order_id": "rest-1", "reduced_by": "10.00"})

        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        transport=transport,
    ) as client:
        adapter = KalshiAdapter(credentials=creds, dry_run=False, http_client=client)

        balance = await adapter.fetch_balance_usd()
        assert balance == pytest.approx(254.50)

        buy_order = OrderRequest(
            client_order_id="cid-buy-1",
            event_id="KXTEMPNYCHS-26DEC1416",
            market_id="KXTEMPNYCHS-26DEC1416-T44.99",
            threshold=45.0,
            side=OrderSide.BUY_YES,
            limit_price=0.42,
            quantity=10,
            order_type=OrderType.IOC,
            expected_net_edge=0.20,
            model_prob=0.65,
            timestamp=datetime.now(UTC),
        )
        fill_buy = await adapter.submit_order(buy_order)
        assert fill_buy.is_dry_run is False
        assert fill_buy.status == OrderStatus.FILLED
        assert fill_buy.filled_quantity == 10
        assert fill_buy.average_price == pytest.approx(0.42)
        assert fill_buy.fee_usd == pytest.approx(0.17)

        sell_order = OrderRequest(
            client_order_id="cid-sell-2",
            event_id="KXTEMPNYCHS-26DEC1416",
            market_id="KXTEMPNYCHS-26DEC1416-T46.99",
            threshold=47.0,
            side=OrderSide.SELL_YES,
            limit_price=0.40,
            quantity=10,
            order_type=OrderType.IOC,
            expected_net_edge=0.18,
            model_prob=0.20,
            timestamp=datetime.now(UTC),
        )
        fill_sell = await adapter.submit_order(sell_order)
        assert fill_sell.status == OrderStatus.PARTIAL
        assert fill_sell.filled_quantity == 5
        assert fill_sell.average_price == pytest.approx(0.40)
        assert fill_sell.fee_usd == pytest.approx(0.09)

        cancelled_count = await adapter.cancel_all(event_id="KXTEMPNYCHS-26DEC1416")
        assert cancelled_count == 2


@pytest.mark.asyncio
async def test_live_snipe_refuses_without_trained_bundle(tmp_path: Path) -> None:
    _, pem = _generate_test_rsa_keypair()
    creds = KalshiCredentials(api_key_id="live-key-id", private_key_pem=SecretStr(pem))
    cfg = SniperConfig(
        mode=TradingMode.LIVE,
        confirm_live_trading=True,
        live_confirmation_phrase=LIVE_TRADING_CONFIRMATION_PHRASE,
    )
    with pytest.raises(RuntimeError, match="without a trained model bundle"):
        await run_live_snipe(
            series_or_station="KXTEMPNYCHS",
            explicit_event_id="",
            polls=1,
            poll_interval=1.0,
            benchmark_only=False,
            config=cfg,
            model_dir=tmp_path,
            shadow_log_path=None,
            credentials=creds,
        )
