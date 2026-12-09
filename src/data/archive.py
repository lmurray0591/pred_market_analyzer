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
