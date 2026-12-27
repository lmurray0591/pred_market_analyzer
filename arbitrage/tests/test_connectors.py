"""Unit tests for Kalshi, Polymarket US, The Odds API, and SharpAPI connectors."""

from __future__ import annotations

import base64
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from pydantic import SecretStr

from arbitrage.config import ArbConfig
from arbitrage.connectors.kalshi import KalshiArbConnector
from arbitrage.connectors.polymarket_us import (
    PolymarketStopgapError,
    PolymarketUSConnector,
    PolymarketUSCredentials,
)
from arbitrage.connectors.sportsbooks import (
    CreditBudgetExhausted,
    CreditBudgetTracker,
    SharpAPIConnector,
    TheOddsAPIConnector,
    compute_sharp_consensus_map,
)
from arbitrage.schemas import League, Venue
from src.execution.adapter import KalshiCredentials


@pytest.mark.asyncio
async def test_kalshi_orderbook_fp_and_sports_parsing(tmp_config: ArbConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/markets"):
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "ticker": "KXNFLGAME-26DEC27SFKC-SF",
                            "event_ticker": "KXNFLGAME-26DEC27SFKC",
                            "title": "San Francisco wins",
                            "yes_sub_title": "San Francisco",
                            "yes_bid_dollars": "0.5800",
                            "yes_ask_dollars": "0.5900",
                            "yes_bid_size_fp": "1200.00",
                            "yes_ask_size_fp": "950.00",
                            "occurrence_datetime": "2026-12-27T21:25:00Z",
                            "expected_expiration_time": "2026-12-28T01:25:00Z",
                            "rules_primary": (
                                "If San Francisco wins the San Francisco vs Kansas City "
                                "Pro Football game."
                            ),
                        }
                    ]
                },
            )
        if request.url.path.endswith("/orderbook"):
            return httpx.Response(
                200,
                json={
                    "orderbook_fp": {
                        "yes_dollars": [["0.5800", "400"]],
                        "no_dollars": [["0.4100", "350"]],
                    }
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://external-api-read.kalshi.com/trade-api/v2", transport=transport
    ) as client:
        conn = KalshiArbConnector(
            config=tmp_config,
            credentials=KalshiCredentials(),
            read_client=client,
            write_client=client,
        )
        quotes = await conn.fetch_quotes([League.NFL], include_orderbook=True)
        assert len(quotes) == 1
        q = quotes[0]
        assert q.event_key == "nfl:2026-12-27:SF@KC"
        assert q.outcome_entity_id == "SF"
        assert q.yes_bid == pytest.approx(0.58)
        assert q.yes_ask == pytest.approx(0.59)
        assert q.yes_bid_size == pytest.approx(400.0)
        assert q.yes_ask_size == pytest.approx(350.0)
        assert q.is_maker_fee_series is True


@pytest.mark.asyncio
async def test_polymarket_us_ed25519_signing_and_long_short_mapping(tmp_config: ArbConfig) -> None:
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    raw_seed_b64 = base64.b64encode(priv.private_bytes_raw()).decode("ascii")

    creds = PolymarketUSCredentials(
        api_key="pm-test-key-uuid",
        private_key_raw=SecretStr(raw_seed_b64),
    )

    def gw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/markets" and request.url.params.get("categories") == "sports":
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "slug": "aec-nfl-sf-kc-2026-12-27-v2",
                            "category": "sports",
                            "marketType": "moneyline",
                            "closed": False,
                            "gameStartTime": "2026-12-27T21:25:00Z",
                            "endDate": "2026-12-28T01:25:00Z",
                            "orderPriceMinTickSize": 0.001,
                            "marketSides": [
                                {
                                    "long": True,
                                    "description": "49ers",
                                    "team": {"name": "San Francisco 49ers", "abbreviation": "SF"},
                                },
                                {
                                    "long": False,
                                    "description": "Chiefs",
                                    "team": {"name": "Kansas City Chiefs", "abbreviation": "KC"},
                                },
                            ],
                        }
                    ]
                },
            )
        if request.url.path == "/v1/markets" and request.url.params.get("categories") == "culture":
            return httpx.Response(
                200,
                json={
                    "markets": [
                        {
                            "slug": "tac-oscars-03-14-2027-bestpic-odysse",
                            "question": "Oscar Winner: Best Picture",
                            "description": (
                                "This market will settle to Yes if The Odyssey wins "
                                "Best Picture at the 99th Academy Awards."
                            ),
                            "category": "culture",
                            "marketType": "futures",
                            "closed": False,
                            "gameStartTime": "2027-03-15T03:59:00Z",
                            "orderPriceMinTickSize": 0.01,
                        }
                    ]
                },
            )
        if request.url.path == "/v1/search":
            return httpx.Response(200, json={"events": [], "markets": []})
        if request.url.path.endswith("/book"):
            return httpx.Response(
                200,
                json={
                    "marketData": {
                        "bids": [{"px": {"value": "0.5810", "currency": "USD"}, "qty": "250.0"}],
                        "offers": [{"px": {"value": "0.5820", "currency": "USD"}, "qty": "300.0"}],
                    }
                },
            )
        return httpx.Response(404)

    def api_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/orders/preview":
            return httpx.Response(400, text='{"error": "Order Processing Max Delay Exceeded"}')
        return httpx.Response(200, json={"balances": [{"currentBalance": "420.50"}]})

    async with (
        httpx.AsyncClient(
            base_url="https://gateway.polymarket.us", transport=httpx.MockTransport(gw_handler)
        ) as gw_client,
        httpx.AsyncClient(
            base_url="https://api.polymarket.us", transport=httpx.MockTransport(api_handler)
        ) as api_client,
    ):
        conn = PolymarketUSConnector(
            config=tmp_config,
            credentials=creds,
            gateway_client=gw_client,
            api_client=api_client,
        )

        # Verify Ed25519 signature cryptographically against public key
        headers = conn.build_auth_headers("GET", "/v1/account/balances", timestamp_ms=1766868000000)
        assert headers["X-PM-Access-Key"] == "pm-test-key-uuid"
        sig_bytes = base64.b64decode(headers["X-PM-Signature"])
        pub.verify(sig_bytes, b"1766868000000GET/v1/account/balances")

        # Verify LONG / SHORT complement mapping
        quotes = await conn.fetch_quotes([League.NFL, League.OSCARS], include_orderbook=True)
        nfl_quotes = [q for q in quotes if q.league == League.NFL]
        assert len(nfl_quotes) == 2
        sf_q = next(q for q in nfl_quotes if q.outcome_entity_id == "SF")
        kc_q = next(q for q in nfl_quotes if q.outcome_entity_id == "KC")
        assert sf_q.venue_side_label == "LONG"
        assert sf_q.yes_bid == pytest.approx(0.581)
        assert sf_q.yes_ask == pytest.approx(0.582)
        assert kc_q.venue_side_label == "SHORT"
        assert kc_q.yes_bid == pytest.approx(0.418)  # 1 - 0.582
        assert kc_q.yes_ask == pytest.approx(0.419)  # 1 - 0.581
        assert kc_q.yes_bid_size == pytest.approx(300.0)
        assert kc_q.yes_ask_size == pytest.approx(250.0)

        # Verify culture/Oscars parsing
        oscar_quotes = [q for q in quotes if q.league == League.OSCARS]
        assert len(oscar_quotes) == 1
        assert oscar_quotes[0].event_key == "oscars:2027:best_picture:odyssey"

        # Verify 5s stopgap error detection
        with pytest.raises(PolymarketStopgapError):
            await conn.preview_order(
                market_slug="aec-nfl-sf-kc-2026-12-27-v2",
                side="BUY_YES",
                contracts=10,
                limit_price=0.582,
            )


@pytest.mark.asyncio
async def test_odds_api_credit_budget_guard_and_sharp_consensus(
    tmp_path: Path, tmp_config: ArbConfig
) -> None:
    tracker = CreditBudgetTracker(
        tmp_path / "credits.db",
        max_monthly_credits=450,
        daily_credit_budget=4,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"x-requests-remaining": "490", "x-requests-last": "2"},
            json=[
                {
                    "id": "evt-1",
                    "commence_time": "2026-12-27T21:25:00Z",
                    "home_team": "Kansas City Chiefs",
                    "away_team": "San Francisco 49ers",
                    "bookmakers": [
                        {
                            "key": "pinnacle",
                            "markets": [
                                {
                                    "key": "h2h",
                                    "outcomes": [
                                        {"name": "San Francisco 49ers", "price": 1.80},
                                        {"name": "Kansas City Chiefs", "price": 2.15},
                                    ],
                                }
                            ],
                        },
                        {
                            "key": "draftkings",
                            "markets": [
                                {
                                    "key": "h2h",
                                    "outcomes": [
                                        {"name": "San Francisco 49ers", "price": 1.85},
                                        {"name": "Kansas City Chiefs", "price": 2.05},
                                    ],
                                }
                            ],
                        },
                    ],
                }
            ],
        )

    async with httpx.AsyncClient(
        base_url="https://api.the-odds-api.com/v4", transport=httpx.MockTransport(handler)
    ) as client:
        conn = TheOddsAPIConnector(
            config=tmp_config,
            api_key="test-key",
            http_client=client,
            credit_tracker=tracker,
        )
        quotes = await conn.fetch_quotes([League.NFL])
        assert len(quotes) == 4
        consensus = compute_sharp_consensus_map(quotes, devig_method="power")
        sf_fair, sources = consensus[("nfl:2026-12-27:SF@KC", "SF")]
        kc_fair, _ = consensus[("nfl:2026-12-27:SF@KC", "KC")]
        assert sources == (Venue.PINNACLE,)
        assert sf_fair + kc_fair == pytest.approx(1.0, abs=1e-6)

        # Second call succeeds (total 4/4 daily); third call blocked by daily budget
        await conn.fetch_quotes([League.NFL])
        with pytest.raises(CreditBudgetExhausted):
            await conn.fetch_quotes([League.NFL])


@pytest.mark.asyncio
async def test_unconfigured_sportsbook_connectors_skip_gracefully(tmp_config: ArbConfig) -> None:
    odds = TheOddsAPIConnector(config=tmp_config, api_key="")
    sharp = SharpAPIConnector(config=tmp_config, api_key="")
    assert await odds.fetch_quotes([League.NFL]) == []
    assert await sharp.fetch_quotes([League.NFL]) == []
    assert (await odds.verify_auth()).ok is True
    assert (await sharp.verify_auth()).ok is True
