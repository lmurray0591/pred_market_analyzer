"""Unit tests for Kalshi RSA-PSS signing, env credential loading, and live order routing."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from pydantic import SecretStr

from src.execution.adapter import KalshiAdapter, KalshiCredentials
from src.schemas import OrderRequest, OrderSide, OrderStatus, OrderType


def _generate_test_rsa_pem() -> tuple[rsa.RSAPrivateKey, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return private_key, pem_bytes.decode("utf-8")


def test_kalshi_rsa_pss_signature_verifies_with_public_key() -> None:
    private_key, pem = _generate_test_rsa_pem()
    creds = KalshiCredentials(
        api_key_id="test-key-id",
        private_key_pem=SecretStr(pem),
        base_url="https://demo-api.kalshi.co/trade-api/v2",
    )
    adapter = KalshiAdapter(credentials=creds, dry_run=False)

    headers = adapter.sign_request("POST", "/portfolio/orders", timestamp_ms="1700000000000")
    assert headers["KALSHI-ACCESS-KEY"] == "test-key-id"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == "1700000000000"

    sig_bytes = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    expected_msg = b"1700000000000POST/trade-api/v2/portfolio/orders"
    private_key.public_key().verify(
        sig_bytes,
        expected_msg,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )


def test_kalshi_credentials_from_env_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, pem = _generate_test_rsa_pem()
    pem_file = tmp_path / "kalshi_key.pem"
    pem_file.write_text(pem, encoding="utf-8")

    monkeypatch.setenv("KALSHI_API_KEY_ID", "env-key-123")
    monkeypatch.delenv("KALSHI_PRIVATE_KEY_PEM", raising=False)
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", str(pem_file))
    monkeypatch.setenv("KALSHI_BASE_URL", "https://demo-api.kalshi.co/trade-api/v2")

    creds = KalshiCredentials.from_env()
    assert creds.is_configured
    assert creds.api_key_id == "env-key-123"
    assert creds.base_url == "https://demo-api.kalshi.co/trade-api/v2"


@pytest.mark.asyncio
async def test_kalshi_live_submit_balance_and_cancel_with_mock_transport() -> None:
    _, pem = _generate_test_rsa_pem()
    creds = KalshiCredentials(api_key_id="live-key", private_key_pem=SecretStr(pem))
    seen_requests: list[tuple[str, str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path, dict(request.headers)))
        if request.method == "GET" and request.url.path.endswith("/portfolio/balance"):
            return httpx.Response(200, json={"balance": 4250})
        if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["ticker"] == "KXTEMPLAXHS-26DEC0423-T58"
            assert payload["side"] == "bid"
            assert payload["count"] == "5.00"
            return httpx.Response(
                201,
                json={
                    "order_id": "kalshi-live-ord-1",
                    "client_order_id": payload["client_order_id"],
                    "fill_count": "5.00",
                    "remaining_count": "0.00",
                    "average_fill_price": "0.4400",
                    "average_fee_paid": "0.0180",
                },
            )
        if request.method == "DELETE" and "/portfolio/orders/" in request.url.path:
            return httpx.Response(200, json={"reduced_by": 1})
        return httpx.Response(404)

    client = httpx.AsyncClient(
        base_url=creds.base_url,
        transport=httpx.MockTransport(_handler),
    )
    adapter = KalshiAdapter(credentials=creds, dry_run=False, http_client=client)

    balance = await adapter.fetch_balance()
    assert balance == pytest.approx(42.50)

    fill = await adapter.submit_order(
        OrderRequest(
            client_order_id="cid-1",
            event_id="KXTEMPLAXHS-26DEC0423",
            market_id="KXTEMPLAXHS-26DEC0423-T58",
            threshold=58.0,
            side=OrderSide.BUY_YES,
            limit_price=0.45,
            quantity=5,
            order_type=OrderType.IOC,
            expected_net_edge=0.12,
            model_prob=0.60,
        )
    )
    assert fill.is_dry_run is False
    assert fill.order_id == "kalshi-live-ord-1"
    assert fill.status == OrderStatus.FILLED
    assert fill.filled_quantity == 5
    assert fill.average_price == pytest.approx(0.44)
    assert fill.fee_usd == pytest.approx(0.09)

    assert await adapter.cancel_order("kalshi-live-ord-1") is True
    assert all("kalshi-access-signature" in hdrs for _, _, hdrs in seen_requests)
    await client.aclose()


def test_max_net_edge_and_seed_existing_positions() -> None:
    import numpy as np

    from src.execution.edge import EdgeCalculator, KalshiFeeModel
    from src.execution.risk import RiskManager
    from src.models.ensemble import LogOddsEnsemble
    from src.schemas import OrderbookLevel, OrderbookSnapshot, RiskLimits

    limits = RiskLimits(
        max_lots_per_trade=2,
        max_lots_per_rung=2,
        max_lots_per_event=4,
        min_net_edge=0.12,
        max_net_edge=0.45,
    )
    calc = EdgeCalculator(fee_model=KalshiFeeModel(), risk_limits=limits)
    snap = OrderbookSnapshot(
        market_id="MKT-T60",
        event_id="EV-1",
        threshold=60.0,
        bids=[OrderbookLevel(price=0.14, size=10)],
        asks=[OrderbookLevel(price=0.16, size=10)],
    )
    # 0.93 - 0.16 - fee (~0.01) = ~0.76 > max_net_edge=0.45 -> rejected as suspicious
    assert calc.evaluate_rung(snap, model_prob=0.93) is None

    # 0.40 - 0.16 - fee (~0.01) = ~0.23 in [0.12, 0.45] -> accepted
    sig = calc.evaluate_rung(snap, model_prob=0.40)
    assert sig is not None

    rm = RiskManager(limits=limits)
    rm.seed_existing_positions("EV-1", {"MKT-T60": 2})
    res = rm.check_and_size(sig)
    assert res.approved is False
    assert "Per-rung lot cap reached" in (res.reason or "")

    # Temperature calibration softens weights (sum <= original sum)
    ens = LogOddsEnsemble(weights={"a": 0.9, "b": 0.8})
    rng = np.random.default_rng(7)
    deltas = [-1.0, 0.0, 1.0]
    y = rng.choice([-2.0, -0.5, 0.5, 2.0], size=40)
    surv = np.tile(np.array([0.85, 0.55, 0.25]), (40, 1))
    cal = ens.calibrate_temperature({"a": surv, "b": surv}, deltas=deltas, realized_deltas=y)
    assert sum(cal.weights.values()) <= sum(ens.weights.values()) + 1e-9


def test_market_prior_logit_shrinkage_and_prob_clamp() -> None:
    from src.execution.edge import EdgeCalculator, KalshiFeeModel
    from src.schemas import OrderbookLevel, OrderbookSnapshot, RiskLimits

    limits = RiskLimits(
        min_net_edge=0.10,
        max_net_edge=0.45,
        min_executable_price=0.25,
        max_executable_price=0.75,
        market_prior_weight=0.20,
        prob_floor=0.04,
        prob_ceil=0.96,
    )
    calc = EdgeCalculator(fee_model=KalshiFeeModel(), risk_limits=limits)
    snap = OrderbookSnapshot(
        market_id="MKT-T50",
        event_id="EV-2",
        threshold=50.0,
        bids=[OrderbookLevel(price=0.58, size=10)],
        asks=[OrderbookLevel(price=0.60, size=10)],
    )
    sig = calc.evaluate_rung(snap, model_prob=0.998)
    assert sig is not None
    # Clamped to 0.96, then shrunk 20% in logit space toward midpoint 0.59 (< 0.95)
    assert 0.85 < sig.model_prob < 0.95
