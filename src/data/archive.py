"""Point-in-time live forecast and observation archiver to eliminate reanalysis lookahead."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.data.features import FeatureSnapshot
from src.schemas import ForecastDistribution


def append_live_forecast_archive(
    archive_path: Path,
    *,
    event_id: str,
    station_id: str,
    snapshot: FeatureSnapshot,
    nbm_mean: float,
    nbm_std: float,
    distribution: ForecastDistribution,
) -> None:
    """Append a point-in-time live FeatureSnapshot and blended forecast distribution to JSONL."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "archived_at": datetime.now(UTC).isoformat(),
        "event_id": event_id,
        "station_id": station_id,
        "target_time": snapshot.target_time.isoformat(),
        "nbm_mean": round(float(nbm_mean), 3),
        "nbm_std": round(float(nbm_std), 3),
        "feature_snapshot": snapshot.model_dump(mode="json"),
        "distribution": {
            "reference_value": distribution.reference_value,
            "deltas": distribution.deltas,
            "survival_probs": [round(float(p), 5) for p in distribution.survival_probs],
        },
    }
    with archive_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def load_settled_archive_samples(
    archive_path: Path,
    *,
    station_id: str,
    settled_by_hour: dict[datetime, float],
) -> tuple[list[FeatureSnapshot], list[float], list[float]]:
    """Join archived live FeatureSnapshots with real settled Kalshi `expiration_value` outcomes."""
    if not archive_path.exists() or not settled_by_hour:
        return [], [], []

    target_st = station_id.upper()
    seen_events: set[str] = set()
    snapshots: list[FeatureSnapshot] = []
    realized_deltas: list[float] = []
    nbm_means: list[float] = []

    for raw in archive_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if str(rec.get("station_id", "")).upper() != target_st:
            continue
        ev = str(rec.get("event_id", ""))
        if not ev or ev in seen_events:
            continue
        ts_raw = rec.get("target_time")
        if not isinstance(ts_raw, str):
            continue
        try:
            dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(UTC)
            hr = dt.replace(minute=0, second=0, microsecond=0)
        except ValueError:
            continue
        if hr not in settled_by_hour:
            continue
        try:
            snap = FeatureSnapshot.model_validate(rec["feature_snapshot"])
            nbm_m = float(rec["nbm_mean"])
        except Exception:
            continue
        seen_events.add(ev)
        snapshots.append(snap)
        realized_deltas.append(round(settled_by_hour[hr] - snap.live.actual_value, 3))
        nbm_means.append(nbm_m)

    return snapshots, realized_deltas, nbm_means

