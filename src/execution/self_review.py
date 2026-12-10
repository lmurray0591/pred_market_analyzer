"""Online self-review, residual bias calibration, and auto-circuit-breaker engine.

Evaluates settled live trades and archived forecasts per `(station_id, side, regime)` using
Empirical-Bayes shrinkage toward the portfolio baseline so small buckets do not overreact to
noise, while persistently losing slices are automatically paused and cold/hot bias is shifted.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.schemas import OrderSide

WeatherRegime = Literal["warming_fast", "cooling_fast", "steady"]


def classify_weather_regime(
    hrrr_delta: float,
    lag_1_change: float = 0.0,
    threshold_f_per_hr: float = 1.5,
) -> WeatherRegime:
    """Classify current hourly temperature dynamics into warming_fast, cooling_fast, or steady."""
    if hrrr_delta >= threshold_f_per_hr or (
        hrrr_delta >= 0.75 and lag_1_change >= threshold_f_per_hr
    ):
        return "warming_fast"
    if hrrr_delta <= -threshold_f_per_hr or (
        hrrr_delta <= -0.75 and lag_1_change <= -threshold_f_per_hr
    ):
        return "cooling_fast"
    return "steady"


def is_fast_change_blocked(regime: WeatherRegime, side: OrderSide) -> bool:
    """Symmetric fast-change guard against stale-observation lag.

    - During rapid warming (`warming_fast`), stale readings are too cold -> block SELL_YES.
    - During rapid cooling (`cooling_fast`), stale readings are too warm -> block BUY_YES.
    """
    if regime == "warming_fast" and side == OrderSide.SELL_YES:
        return True
    return regime == "cooling_fast" and side == OrderSide.BUY_YES


@dataclass(frozen=True)
class SliceStats:
    """Rolling performance statistics for one `(station_id, side, regime)` slice."""

    station_id: str
    side: str
    regime: str
    n_trades: int
    wins: int
    losses: int
    raw_win_rate: float
    shrunk_win_rate: float
    rolling_pnl_usd: float
    paused: bool
    pause_reason: str | None = None


class OnlineSelfReviewEngine:
    """Continuously reviews settled trades to auto-pause losing slices and calibrate bias."""

    def __init__(
        self,
        *,
        min_trades_to_pause: int = 5,
        min_shrunk_win_rate: float = 0.38,
        max_slice_loss_usd: float = 6.0,
        shrinkage_prior_n: float = 5.0,
        bias_prior_n: float = 4.0,
        max_bias_shift_f: float = 2.0,
        rolling_window: int = 30,
    ) -> None:
        self.min_trades_to_pause = min_trades_to_pause
        self.min_shrunk_win_rate = min_shrunk_win_rate
        self.max_slice_loss_usd = max_slice_loss_usd
        self.shrinkage_prior_n = shrinkage_prior_n
        self.bias_prior_n = bias_prior_n
        self.max_bias_shift_f = max_bias_shift_f
        self.rolling_window = rolling_window

        self._slice_stats: dict[tuple[str, str, str], SliceStats] = {}
        self._bias_by_station_regime: dict[tuple[str, str], float] = {}
        self._overall_win_rate: float = 0.50
        self._total_settled: int = 0

    @property
    def overall_win_rate(self) -> float:
        return self._overall_win_rate

    @property
    def slice_stats(self) -> dict[tuple[str, str, str], SliceStats]:
        return dict(self._slice_stats)

    def refresh(
        self,
        trade_log_path: Path,
        archive_path: Path | None = None,
    ) -> None:
        """Recompute slice stats, auto-pause flags, and residual bias from settled logs."""
        self._slice_stats.clear()
        self._bias_by_station_regime.clear()

        if not trade_log_path.exists():
            return

        settled: list[dict[str, object]] = []
        for raw in trade_log_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if rec.get("settled_result") in {"yes", "no"}:
                settled.append(rec)

        self._total_settled = len(settled)
        if not settled:
            return

        total_wins = sum(1 for r in settled if r.get("won"))
        self._overall_win_rate = total_wins / len(settled)

        grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
        for rec in settled:
            st = str(rec.get("station_id", "UNKNOWN")).upper()
            side = str(rec.get("side", ""))
            # Keep pre-regime legacy rows separate so old unguarded trades don't poison 'steady'
            raw_regime = rec.get("regime")
            regime = str(raw_regime) if isinstance(raw_regime, str) and raw_regime else "legacy"
            grouped[(st, side, regime)].append(rec)

        k = self.shrinkage_prior_n
        for (st, side, regime), items in grouped.items():
            recent = items[-self.rolling_window :]
            n = len(recent)
            w = sum(1 for r in recent if r.get("won"))
            losses = n - w
            raw_wr = w / n if n else 0.5
            shrunk_wr = (w + k * self._overall_win_rate) / (n + k)
            pnl = sum(float(str(r.get("realized_pnl_usd", 0.0))) for r in recent)

            paused = False
            reason: str | None = None
            if n >= self.min_trades_to_pause:
                if pnl <= -self.max_slice_loss_usd:
                    paused = True
                    reason = (
                        f"rolling P&L ${pnl:+.2f} <= -${self.max_slice_loss_usd:.2f} "
                        f"({w}W/{losses}L)"
                    )
                elif shrunk_wr < self.min_shrunk_win_rate:
                    paused = True
                    reason = (
                        f"shrunk win rate {shrunk_wr:.1%} < {self.min_shrunk_win_rate:.0%} "
                        f"({w}W/{losses}L)"
                    )

            self._slice_stats[(st, side, regime)] = SliceStats(
                station_id=st,
                side=side,
                regime=regime,
                n_trades=n,
                wins=w,
                losses=losses,
                raw_win_rate=round(raw_wr, 4),
                shrunk_win_rate=round(shrunk_wr, 4),
                rolling_pnl_usd=round(pnl, 4),
                paused=paused,
                pause_reason=reason,
            )

        # Compute online residual bias (actual_expiration - raw_nbm_mean) per (station, regime),
        # deduplicated to one archived forecast per event_id.
        if archive_path is not None and archive_path.exists():
            exp_by_event: dict[str, float] = {}
            for rec in settled:
                ev = str(rec.get("event_id", ""))
                exp_raw = rec.get("expiration_value")
                if ev and exp_raw is not None:
                    try:
                        exp_by_event[ev] = float(str(exp_raw))
                    except ValueError:
                        continue

            latest_arch_by_event: dict[str, dict[str, object]] = {}
            for raw in archive_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    arch = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                ev = str(arch.get("event_id", ""))
                if ev in exp_by_event:
                    latest_arch_by_event[ev] = arch

            residuals: dict[tuple[str, str], list[float]] = defaultdict(list)
            for ev, arch in latest_arch_by_event.items():
                st = str(arch.get("station_id", "")).upper()
                nbm_mean = arch.get("nbm_mean")
                if not st or nbm_mean is None:
                    continue
                snap = arch.get("feature_snapshot") or {}
                if not isinstance(snap, dict):
                    continue
                base = snap.get("baseline") or {}
                live = snap.get("live") or {}
                hrrr_delta = float(base.get("target_value_forecast", 0.0)) - float(
                    base.get("current_value_forecast", 0.0)
                )
                recent_vals = live.get("recent_values") or []
                lag_1 = (
                    float(live.get("actual_value", 0.0)) - float(recent_vals[-1])
                    if recent_vals
                    else 0.0
                )
                regime = classify_weather_regime(hrrr_delta, lag_1)
                err = exp_by_event[ev] - float(str(nbm_mean))
                if abs(err) <= 10.0:
                    residuals[(st, regime)].append(err)

            bk = self.bias_prior_n
            for key, errs in residuals.items():
                recent_errs = errs[-20:]
                raw_bias = sum(recent_errs) / (len(recent_errs) + bk)
                clamped = max(-self.max_bias_shift_f, min(self.max_bias_shift_f, raw_bias))
                self._bias_by_station_regime[key] = round(clamped, 3)

    def bias_shift_f(self, station_id: str, regime: WeatherRegime) -> float:
        """Return shrunk online residual bias correction in °F for `(station_id, regime)`."""
        return self._bias_by_station_regime.get((station_id.upper(), regime), 0.0)

    def blocked_sides_for(
        self,
        station_id: str,
        regime: WeatherRegime,
        *,
        enforce_fast_change_guard: bool = True,
    ) -> dict[OrderSide, str]:
        """Return mapping of blocked OrderSide -> reason from fast-change guard + auto-pauses."""
        blocked: dict[OrderSide, str] = {}
        st = station_id.upper()
        for side in (OrderSide.BUY_YES, OrderSide.SELL_YES):
            if enforce_fast_change_guard and is_fast_change_blocked(regime, side):
                blocked[side] = f"Fast-change guard ({regime} blocks {side.value})"
                continue
            stat = self._slice_stats.get((st, side.value, regime))
            if stat is not None and stat.paused:
                blocked[side] = f"Auto-paused slice: {stat.pause_reason}"
        return blocked

    def format_digest(self) -> str:
        """Format a compact one-line/multi-line summary of paused slices and active bias shifts."""
        paused = [s for s in self._slice_stats.values() if s.paused]
        parts: list[str] = []
        if paused:
            p_str = ", ".join(
                f"{s.station_id}/{s.side}/{s.regime} ({s.pause_reason})" for s in paused
            )
            parts.append(f"Auto-Paused Slices: {p_str}")
        active_biases = {k: v for k, v in self._bias_by_station_regime.items() if abs(v) >= 0.1}
        if active_biases:
            b_str = ", ".join(
                f"{st}/{reg}={val:+.2f}°F" for (st, reg), val in active_biases.items()
            )
            parts.append(f"Online Bias Shifts: {b_str}")
        return " | ".join(parts) if parts else "Self-Review: all slices active, no bias shifts yet."
