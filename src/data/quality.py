"""Pre-inference data quality guards and JSONL shadow logger for live OOS auditing."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.data.features import FeatureSnapshot
from src.schemas import EdgeSignal, ForecastDistribution, OrderbookSnapshot


class DataQualityConfig(BaseModel):
    """Thresholds for rejecting stale or physically implausible live weather inputs."""

    model_config = ConfigDict(frozen=True)

    max_metar_age_minutes: float = Field(
        default=75.0,
        gt=0.0,
        description="Reject live METAR readings older than this many minutes.",
    )
    max_hourly_temp_jump_f: float = Field(
        default=15.0,
        gt=0.0,
        description="Flag/reject implausible single-step sensor jumps |T_t - T_{t-1}| > threshold.",
    )
    max_live_vs_baseline_disagreement_f: float = Field(
        default=20.0,
        gt=0.0,
        description="Flag/reject extreme live-vs-HRRR divergence indicating bad sensor/grid align.",
    )
    min_valid_temp_f: float = Field(default=-60.0)
    max_valid_temp_f: float = Field(default=135.0)


class DataQualityResult(BaseModel):
    """Structured outcome of pre-inference weather data sanity checks."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    issues: list[str] = Field(default_factory=list)


def validate_feature_snapshot(
    snapshot: FeatureSnapshot,
    now: datetime | None = None,
    config: DataQualityConfig | None = None,
    max_observation_age_minutes: float | None = None,
) -> DataQualityResult:
    """Validate live METAR freshness, physical temperature bounds, and jump sanity."""
    cfg = config or DataQualityConfig()
    if max_observation_age_minutes is not None:
        cfg = cfg.model_copy(update={"max_metar_age_minutes": float(max_observation_age_minutes)})
    ref_now = now or datetime.now(UTC)
    issues: list[str] = []

    live = snapshot.live
    base = snapshot.baseline

    # 1. METAR staleness check
    obs_utc = (
        live.observed_at.replace(tzinfo=UTC)
        if live.observed_at.tzinfo is None
        else live.observed_at.astimezone(UTC)
    )
    now_utc = ref_now.replace(tzinfo=UTC) if ref_now.tzinfo is None else ref_now.astimezone(UTC)
    age_min = (now_utc - obs_utc).total_seconds() / 60.0
    if age_min > cfg.max_metar_age_minutes:
        issues.append(
            f"Stale METAR observation ({age_min:.1f} min > {cfg.max_metar_age_minutes:.1f} min)"
        )

    # 2. Physical temperature range check
    for label, val in (
        ("live_actual", live.actual_value),
        ("baseline_current_forecast", base.current_value_forecast),
        ("baseline_target_forecast", base.target_value_forecast),
    ):
        if not (cfg.min_valid_temp_f <= val <= cfg.max_valid_temp_f):
            issues.append(
                f"{label}={val:.2f}°F outside valid range "
                f"[{cfg.min_valid_temp_f:.1f}, {cfg.max_valid_temp_f:.1f}]"
            )

    # 3. Implausible single-step sensor jump check
    if live.recent_values:
        jump = abs(live.actual_value - live.recent_values[-1])
        if jump > cfg.max_hourly_temp_jump_f:
            issues.append(
                f"Implausible temperature jump ({jump:.2f}°F > {cfg.max_hourly_temp_jump_f:.1f}°F "
                f"from {live.recent_values[-1]:.2f}°F to {live.actual_value:.2f}°F)"
            )

    # 4. Extreme live-vs-baseline disagreement (e.g. wrong station or corrupted grid)
    disagreement = abs(live.actual_value - base.current_value_forecast)
    if disagreement > cfg.max_live_vs_baseline_disagreement_f:
        issues.append(
            f"Extreme live-vs-HRRR disagreement ({disagreement:.2f}°F > "
            f"{cfg.max_live_vs_baseline_disagreement_f:.1f}°F)"
        )

    # 5. Forecast issuance causality check (baseline should not be issued after target_time)
    issued_utc = (
        base.issued_at.replace(tzinfo=UTC)
        if base.issued_at.tzinfo is None
        else base.issued_at.astimezone(UTC)
    )
    target_utc = (
        snapshot.target_time.replace(tzinfo=UTC)
        if snapshot.target_time.tzinfo is None
        else snapshot.target_time.astimezone(UTC)
    )
    if issued_utc > target_utc:
        issues.append(
            f"Baseline forecast issued_at ({issued_utc.isoformat()}) is after "
            f"target_time ({target_utc.isoformat()})"
        )

    return DataQualityResult(passed=(len(issues) == 0), issues=issues)


class ShadowAuditLogger:
    """Appends structured JSONL records of live forecasts, Kalshi L2 quotes, and edge signals.

    Collecting real out-of-sample `(model_prob, best_bid, best_ask, realized_settlement)`
    tuples in shadow mode is essential for measuring true market-disagreement alpha before
    allocating live capital.
    """

    def __init__(self, log_path: str | Path = "logs/shadow_audit.jsonl") -> None:
        self.log_path = Path(log_path)

    def log_event_snapshot(
        self,
        snapshot: FeatureSnapshot,
        distribution: ForecastDistribution,
        orderbooks: list[OrderbookSnapshot],
        signals: list[EdgeSignal],
        mode_label: str,
        quality_result: DataQualityResult | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write one JSONL line capturing live inputs, model CDF, Kalshi L2 book, and signals."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        signal_by_market = {s.market_id: s for s in signals}

        rung_rows: list[dict[str, Any]] = []
        for book in orderbooks:
            p_model = distribution.prob_for_contract(
                contract_type=book.contract_type,
                threshold=book.threshold,
                upper_threshold=book.upper_threshold,
            )
            sig = signal_by_market.get(book.market_id)
            rung_rows.append(
                {
                    "market_id": book.market_id,
                    "threshold": book.threshold,
                    "contract_type": book.contract_type.value,
                    "upper_threshold": book.upper_threshold,
                    "best_bid": book.best_bid,
                    "best_bid_size": book.best_bid_size,
                    "best_ask": book.best_ask,
                    "best_ask_size": book.best_ask_size,
                    "spread": book.spread,
                    "midpoint": book.midpoint,
                    "model_prob": p_model,
                    "signal_side": sig.side.value if sig else None,
                    "signal_net_edge": sig.net_edge if sig else None,
                    "signal_price": sig.executable_price if sig else None,
                }
            )

        record: dict[str, Any] = {
            "logged_at": datetime.now(UTC).isoformat(),
            "mode": mode_label,
            "event_id": snapshot.event_id,
            "station_id": snapshot.station_id,
            "target_time": snapshot.target_time.isoformat(),
            "live_observed_at": snapshot.live.observed_at.isoformat(),
            "live_actual_f": snapshot.live.actual_value,
            "hrrr_current_f": snapshot.baseline.current_value_forecast,
            "hrrr_target_f": snapshot.baseline.target_value_forecast,
            "reference_value": distribution.reference_value,
            "distribution_source": distribution.source,
            "distribution_metadata": distribution.metadata,
            "data_quality": (
                {"passed": quality_result.passed, "issues": quality_result.issues}
                if quality_result is not None
                else None
            ),
            "rungs": rung_rows,
            "extra": extra or {},
        }

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
