"""Event-driven backtester replaying historical orderbooks against OOS model forecasts."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from src.execution.edge import EdgeCalculator, FeeModel, KalshiFeeModel
from src.execution.risk import RiskManager
from src.models.ensemble import brier_score, crps_discrete, edge_realized_correlation
from src.schemas import (
    BacktestReport,
    BacktestTrade,
    DailyPnL,
    ForecastDistribution,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderFill,
    OrderSide,
    OrderStatus,
    RiskLimits,
    contract_resolves_yes,
)


class HistoricalEventReplay(BaseModel):
    """Single historical ladder event with OOS forecast, orderbook snapshots, and settlement."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(..., min_length=1)
    open_time: datetime
    settlement_time: datetime
    realized_value: float
    forecast: ForecastDistribution
    orderbook_snapshots: list[OrderbookSnapshot] = Field(default_factory=list)


class EventDrivenBacktester:
    """Replays chronological historical orderbook snapshots against OOS ensemble forecasts.

    Applies the exact executable-ask/bid EdgeCalculator, exchange taker fees, available
    top-of-book liquidity constraints, per-trade/rung/event lot caps, opening snipe
    windows, and daily max-loss kill switch.
    """

    def __init__(
        self,
        fee_model: FeeModel | None = None,
        risk_limits: RiskLimits | None = None,
        annualization_days: float = 365.0,
    ) -> None:
        self.fee_model = fee_model or KalshiFeeModel()
        self.risk_limits = risk_limits or RiskLimits()
        self.edge_calculator = EdgeCalculator(
            fee_model=self.fee_model,
            risk_limits=self.risk_limits,
        )
        self.annualization_days = float(annualization_days)

    def run(self, events: list[HistoricalEventReplay]) -> BacktestReport:
        """Execute chronological replay and return full P&L, Sharpe, win rate, and calibration report."""
        ordered_events = sorted(events, key=lambda e: e.open_time)
        risk_manager = RiskManager(limits=self.risk_limits)

        trades: list[BacktestTrade] = []
        markets_traded: set[str] = set()
        kill_switch_dates: set[date] = set()

        # Track OOS calibration arrays (when all events share the same delta grid)
        model_surv_rows: list[list[float]] = []
        model_pmf_rows: list[list[float]] = []
        realized_delta_rows: list[float] = []
        market_mid_rows: list[list[float]] = []
        shared_deltas: list[float] | None = (
            list(ordered_events[0].forecast.deltas) if ordered_events else None
        )
        grids_compatible = bool(ordered_events)

        for event in ordered_events:
            forecast = event.forecast
            if shared_deltas is not None and (
                len(forecast.deltas) != len(shared_deltas)
                or not np.allclose(forecast.deltas, shared_deltas, atol=1e-8)
            ):
                grids_compatible = False

            # Replay snapshots chronologically within the event
            event_snaps = sorted(event.orderbook_snapshots, key=lambda s: s.timestamp)
            opening_mid_by_threshold: dict[float, float] = {}
            event_trades: list[BacktestTrade] = []

            for snap in event_snaps:
                if snap.threshold not in opening_mid_by_threshold and snap.midpoint is not None:
                    opening_mid_by_threshold[snap.threshold] = snap.midpoint

                signal = self.edge_calculator.evaluate_rung_contract(snap, forecast)
                if signal is None:
                    continue

                risk_check = risk_manager.check_and_size(
                    signal=signal,
                    market_open_time=event.open_time,
                    now=snap.timestamp,
                    distribution=forecast,
                )
                if not risk_check.approved:
                    if risk_manager.kill_switch_triggered:
                        kill_switch_dates.add(snap.timestamp.date())
                    continue

                qty = risk_check.approved_quantity
                entry_price = signal.executable_price
                fee_usd = self.fee_model.total_fee_usd(entry_price, qty, signal.side)

                fill = OrderFill(
                    order_id=f"bt-{len(trades) + len(event_trades) + 1}",
                    client_order_id=f"bt-cid-{len(trades) + len(event_trades) + 1}",
                    event_id=event.event_id,
                    market_id=snap.market_id,
                    threshold=snap.threshold,
                    contract_type=snap.contract_type,
                    upper_threshold=snap.upper_threshold,
                    side=signal.side,
                    status=OrderStatus.FILLED,
                    filled_quantity=qty,
                    average_price=entry_price,
                    fee_usd=fee_usd,
                    is_dry_run=True,
                    timestamp=snap.timestamp,
                )
                risk_manager.record_fill(fill)

                settled_yes = contract_resolves_yes(
                    contract_type=snap.contract_type,
                    threshold=snap.threshold,
                    realized_value=event.realized_value,
                    upper_threshold=snap.upper_threshold,
                )
                payout = 1.0 if settled_yes else 0.0
                if signal.side == OrderSide.BUY_YES:
                    gross_pnl_per_contract = payout - entry_price
                else:
                    gross_pnl_per_contract = entry_price - payout

                gross_pnl_usd = gross_pnl_per_contract * qty
                net_pnl_usd = gross_pnl_usd - fee_usd
                realized_ret_per_contract = net_pnl_usd / qty

                trade = BacktestTrade(
                    event_id=event.event_id,
                    market_id=snap.market_id,
                    threshold=snap.threshold,
                    trade_date=event.settlement_time.date(),
                    timestamp=snap.timestamp,
                    side=signal.side,
                    quantity=qty,
                    entry_price=entry_price,
                    model_prob=signal.model_prob,
                    perceived_net_edge=signal.net_edge,
                    fee_usd=fee_usd,
                    realized_value=event.realized_value,
                    settled_yes=settled_yes,
                    gross_pnl_usd=gross_pnl_usd,
                    net_pnl_usd=net_pnl_usd,
                    realized_return_per_contract=realized_ret_per_contract,
                )
                event_trades.append(trade)
                markets_traded.add(snap.market_id)

            # Settle event P&L into RiskManager so intra-day kill switch engages realistically
            event_net_pnl = sum(t.net_pnl_usd for t in event_trades)
            if event_trades:
                tripped = risk_manager.record_realized_pnl(
                    event_net_pnl,
                    trade_date=event.settlement_time.date(),
                )
                if tripped:
                    kill_switch_dates.add(event.settlement_time.date())
                trades.extend(event_trades)

            if grids_compatible and shared_deltas is not None:
                model_surv_rows.append(list(forecast.survival_probs))
                model_pmf_rows.append(list(forecast.pmf_probs))
                realized_delta_rows.append(event.realized_value - forecast.reference_value)
                event_thresholds = forecast.thresholds
                if all(
                    any(abs(t - obs_t) < 1e-6 for obs_t in opening_mid_by_threshold)
                    for t in event_thresholds
                ):
                    row_mids = []
                    for t in event_thresholds:
                        match_key = next(
                            obs_t for obs_t in opening_mid_by_threshold if abs(t - obs_t) < 1e-6
                        )
                        row_mids.append(opening_mid_by_threshold[match_key])
                    market_mid_rows.append(row_mids)

        return self._compile_report(
            total_events=len(ordered_events),
            markets_traded=len(markets_traded),
            trades=trades,
            kill_switch_days=len(kill_switch_dates),
            shared_deltas=shared_deltas if grids_compatible else None,
            model_surv_rows=model_surv_rows,
            model_pmf_rows=model_pmf_rows,
            realized_delta_rows=realized_delta_rows,
            market_mid_rows=market_mid_rows,
        )

    def _compile_report(
        self,
        total_events: int,
        markets_traded: int,
        trades: list[BacktestTrade],
        kill_switch_days: int,
        shared_deltas: list[float] | None,
        model_surv_rows: list[list[float]],
        model_pmf_rows: list[list[float]],
        realized_delta_rows: list[float],
        market_mid_rows: list[list[float]],
    ) -> BacktestReport:
        # Aggregate daily P&L
        by_day: dict[date, list[BacktestTrade]] = defaultdict(list)
        for tr in trades:
            by_day[tr.trade_date].append(tr)

        daily_records: list[DailyPnL] = []
        for day in sorted(by_day.keys()):
            day_trades = by_day[day]
            daily_records.append(
                DailyPnL(
                    trade_date=day,
                    trades=len(day_trades),
                    contracts=sum(t.quantity for t in day_trades),
                    gross_pnl_usd=sum(t.gross_pnl_usd for t in day_trades),
                    fees_usd=sum(t.fee_usd for t in day_trades),
                    net_pnl_usd=sum(t.net_pnl_usd for t in day_trades),
                )
            )

        total_trades = len(trades)
        total_contracts = sum(t.quantity for t in trades)
        gross_pnl = sum(t.gross_pnl_usd for t in trades)
        total_fees = sum(t.fee_usd for t in trades)
        net_pnl = sum(t.net_pnl_usd for t in trades)

        win_rate = (
            sum(1 for t in trades if t.net_pnl_usd > 0.0) / total_trades if total_trades > 0 else 0.0
        )

        if daily_records:
            daily_net = np.array([d.net_pnl_usd for d in daily_records], dtype=np.float64)
            profitable_day_rate = float(np.mean(daily_net > 0.0))
            avg_daily = float(np.mean(daily_net))
            median_daily = float(np.median(daily_net))
            best_day = float(np.max(daily_net))
            worst_day = float(np.min(daily_net))

            if len(daily_net) >= 2 and float(np.std(daily_net, ddof=1)) > 1e-12:
                daily_sharpe = avg_daily / float(np.std(daily_net, ddof=1))
            else:
                daily_sharpe = 0.0
            annualized_sharpe = daily_sharpe * math.sqrt(self.annualization_days)

            equity = np.cumsum(daily_net)
            running_peak = np.maximum.accumulate(np.concatenate(([0.0], equity)))[1:]
            max_drawdown = float(np.max(np.maximum(0.0, running_peak - equity)))
        else:
            profitable_day_rate = 0.0
            avg_daily = 0.0
            median_daily = 0.0
            best_day = 0.0
            worst_day = 0.0
            daily_sharpe = 0.0
            annualized_sharpe = 0.0
            max_drawdown = 0.0

        perceived_edges = [t.perceived_net_edge for t in trades]
        realized_returns = [t.realized_return_per_contract for t in trades]
        corr_pearson, corr_spearman = edge_realized_correlation(perceived_edges, realized_returns)

        model_brier: float | None = None
        model_crps: float | None = None
        market_brier: float | None = None

        if shared_deltas is not None and model_surv_rows:
            surv_mat = np.asarray(model_surv_rows, dtype=np.float64)
            pmf_mat = np.asarray(model_pmf_rows, dtype=np.float64)
            y_deltas = np.asarray(realized_delta_rows, dtype=np.float64)
            model_brier, _ = brier_score(surv_mat, shared_deltas, y_deltas)
            model_crps = crps_discrete(pmf_mat, shared_deltas, y_deltas)
            if len(market_mid_rows) == len(realized_delta_rows):
                mkt_mat = np.asarray(market_mid_rows, dtype=np.float64)
                market_brier, _ = brier_score(mkt_mat, shared_deltas, y_deltas)

        return BacktestReport(
            total_events=total_events,
            markets_traded=markets_traded,
            total_trades=total_trades,
            total_contracts=total_contracts,
            gross_pnl_usd=round(gross_pnl, 4),
            total_fees_usd=round(total_fees, 4),
            net_pnl_usd=round(net_pnl, 4),
            win_rate=win_rate,
            profitable_day_rate=profitable_day_rate,
            avg_daily_pnl_usd=round(avg_daily, 4),
            median_daily_pnl_usd=round(median_daily, 4),
            best_day_pnl_usd=round(best_day, 4),
            worst_day_pnl_usd=round(worst_day, 4),
            daily_sharpe=daily_sharpe,
            annualized_sharpe=annualized_sharpe,
            max_drawdown_usd=round(max_drawdown, 4),
            edge_realized_corr_pearson=corr_pearson,
            edge_realized_corr_spearman=corr_spearman,
            model_brier_score=model_brier,
            model_crps=model_crps,
            market_brier_score=market_brier,
            kill_switch_days=kill_switch_days,
            daily_pnl=daily_records,
            trades=trades,
        )


def build_synthetic_opening_books(
    event_id: str,
    open_time: datetime,
    reference_value: float,
    deltas: list[float],
    mm_mean: float,
    mm_std: float = 1.0,
    half_spread: float = 0.02,
    lot_depth: int = 100,
    quote_delay_seconds: float = 1.0,
) -> list[OrderbookSnapshot]:
    """Generate opening L2 snapshots from a naive symmetric Gaussian market maker."""
    snapshots: list[OrderbookSnapshot] = []
    quote_ts = open_time + timedelta(seconds=quote_delay_seconds)

    for k in deltas:
        threshold = reference_value + k
        fair_mm = float(norm.sf((threshold - 0.5 - mm_mean) / max(mm_std, 0.25)))
        bid_p = round(min(max(fair_mm - half_spread, 0.01), 0.98), 2)
        ask_p = round(min(max(fair_mm + half_spread, bid_p + 0.01), 0.99), 2)
        if bid_p >= ask_p:
            continue
        market_id = f"{event_id}-T{int(round(threshold))}"
        snapshots.append(
            OrderbookSnapshot(
                market_id=market_id,
                event_id=event_id,
                threshold=threshold,
                timestamp=quote_ts,
                bids=[OrderbookLevel(price=bid_p, size=lot_depth)],
                asks=[OrderbookLevel(price=ask_p, size=lot_depth)],
                sequence=1,
            )
        )
    return snapshots
