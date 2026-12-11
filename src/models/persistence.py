"""Per-station model training, persistence, and live inference helpers."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.features import DisagreementFeatureBuilder, FeatureSnapshot
from src.models.base import (
    DEFAULT_DELTAS,
    enforce_monotone_survival,
    survival_to_pmf,
)
from src.models.benchmark_feed import BenchmarkDistributionAdapter, NBMStationBulletinParser
from src.models.ensemble import (
    LogOddsEnsemble,
    evaluate_calibration,
    randomized_pit_diagnostics,
    reliability_curve,
)
from src.models.ladder_xgb import LadderXGBModel
from src.models.nn_model import LadderMLPModel
from src.models.parametric_normal import HeteroscedasticNormalModel
from src.schemas import ForecastDistribution


def compute_recency_weights(
    timestamps: list[datetime],
    half_life_days: float = 365.0,
) -> np.ndarray:
    """Compute normalized exponential recency weights exp(-ln(2) * age_days / half_life_days).

    Preserves multi-year seasonal coverage while giving higher weight to recent NWP model
    versions (e.g., HRRR v4 / NBM v4.2 bias shifts).
    """
    if not timestamps:
        return np.empty(0, dtype=np.float64)
    if half_life_days <= 0.0:
        raise ValueError("half_life_days must be strictly positive")
    ts_sec = np.array([dt.timestamp() for dt in timestamps], dtype=np.float64)
    latest = float(np.max(ts_sec))
    age_days = np.maximum(0.0, (latest - ts_sec) / 86400.0)
    raw = np.exp(-np.log(2.0) * age_days / float(half_life_days))
    mean_w = float(np.mean(raw))
    return raw / mean_w if mean_w > 1e-12 else np.ones_like(raw)


def interpolate_survival_to_deltas(
    source_deltas: tuple[float, ...] | list[float],
    source_survival: np.ndarray,
    target_deltas: list[float],
) -> np.ndarray:
    """Monotonically interpolate a survival curve onto arbitrary fractional target deltas.

    Preserves exact T-group live reference precision when mapping a model trained on fixed
    integer deltas (e.g. -4..+5) onto live Kalshi strikes `threshold - actual_value`.
    """
    src_d = np.asarray(source_deltas, dtype=np.float64)
    src_s = enforce_monotone_survival(np.asarray(source_survival, dtype=np.float64))
    tgt_d = np.asarray(target_deltas, dtype=np.float64)
    interp = np.interp(tgt_d, src_d, src_s, left=1.0, right=0.0)
    return enforce_monotone_survival(interp)


@dataclass
class StationModelBundle:
    """Trained per-station model ensemble (XGB + MLP + optional Parametric Normal + LogOdds)."""

    station_id: str
    deltas: tuple[float, ...]
    feature_names: list[str]
    ladder_model: LadderXGBModel
    nn_model: LadderMLPModel
    ensemble: LogOddsEnsemble
    parametric_model: HeteroscedasticNormalModel | None = None
    trained_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_for_snapshot(
        self,
        snapshot: FeatureSnapshot,
        target_deltas: list[float],
        benchmark_adapter: BenchmarkDistributionAdapter,
        builder: DisagreementFeatureBuilder | None = None,
    ) -> tuple[
        ForecastDistribution, ForecastDistribution, ForecastDistribution, ForecastDistribution
    ]:
        """Run per-station inference without rounding `snapshot.live.actual_value`.

        Returns `(blended_dist, ladder_dist, nn_dist, benchmark_dist)` aligned to `target_deltas`
        around the exact unrounded `reference_value = snapshot.live.actual_value`, applying the
        active `"day"` or `"night"` regime weights when fitted.
        """
        feat_builder = builder or DisagreementFeatureBuilder()
        feat_vec = feat_builder.transform_one(snapshot)
        feat_dict = feat_builder.to_feature_dict(snapshot)
        regime = "day" if feat_dict.get("is_daytime", 0.0) >= 0.5 else "night"

        ref_val = float(snapshot.live.actual_value)
        now = datetime.now(UTC)

        raw_xgb = self.ladder_model.predict_survival(feat_vec)[0]
        raw_nn = self.nn_model.predict_survival(feat_vec)[0]

        surv_xgb = interpolate_survival_to_deltas(self.deltas, raw_xgb, target_deltas)
        surv_nn = interpolate_survival_to_deltas(self.deltas, raw_nn, target_deltas)

        dist_ladder = ForecastDistribution(
            event_id=snapshot.event_id,
            source=self.ladder_model.source_name,
            reference_value=ref_val,
            deltas=list(target_deltas),
            survival_probs=surv_xgb.tolist(),
            pmf_probs=survival_to_pmf(surv_xgb, enforce_monotone=False).tolist(),
            generated_at=now,
        )
        dist_nn = ForecastDistribution(
            event_id=snapshot.event_id,
            source=self.nn_model.source_name,
            reference_value=ref_val,
            deltas=list(target_deltas),
            survival_probs=surv_nn.tolist(),
            pmf_probs=survival_to_pmf(surv_nn, enforce_monotone=False).tolist(),
            generated_at=now,
        )
        dist_nbm = benchmark_adapter.to_distribution(
            event_id=snapshot.event_id,
            reference_value=ref_val,
            deltas=target_deltas,
            generated_at=now,
        )

        components: dict[str, ForecastDistribution] = {
            "ladder": dist_ladder,
            "nn": dist_nn,
            "benchmark": dist_nbm,
        }
        if self.parametric_model is not None and "parametric" in self.ensemble.weights_for_regime(
            regime
        ):
            raw_param = self.parametric_model.predict_survival(feat_vec)[0]
            surv_param = interpolate_survival_to_deltas(self.deltas, raw_param, target_deltas)
            components["parametric"] = ForecastDistribution(
                event_id=snapshot.event_id,
                source=self.parametric_model.source_name,
                reference_value=ref_val,
                deltas=list(target_deltas),
                survival_probs=surv_param.tolist(),
                pmf_probs=survival_to_pmf(surv_param, enforce_monotone=False).tolist(),
                generated_at=now,
            )

        blended = self.ensemble.blend_distributions(
            components,
            generated_at=now,
            regime=regime,
        )
        return blended, dist_ladder, dist_nn, dist_nbm


def train_station_bundle(
    station_id: str,
    snapshots: list[FeatureSnapshot],
    realized_deltas: np.ndarray,
    benchmark_means: np.ndarray,
    benchmark_stds: np.ndarray,
    deltas: tuple[float, ...] | list[float] = DEFAULT_DELTAS,
    xgb_params: dict[str, Any] | None = None,
    mlp_epochs: int = 60,
    mlp_patience: int = 10,
    calibration_splits: int = 4,
    walk_forward_splits: int = 3,
    include_parametric: bool = True,
    recency_half_life_days: float | None = 365.0,
    ensemble_objective: str = "crps",
    random_state: int = 42,
) -> StationModelBundle:
    """Train a calibrated per-station bundle with expanding walk-forward CV weight fitting."""
    n = len(snapshots)
    if n < 60:
        raise ValueError(f"Need at least 60 historical events to train station bundle, got {n}")

    builder = DisagreementFeatureBuilder()
    X = builder.transform_batch(snapshots)
    y = np.asarray(realized_deltas, dtype=np.float64)
    refs = np.array([s.live.actual_value for s in snapshots], dtype=np.float64)
    day_col = builder.feature_names.index("is_daytime")
    regimes = np.where(X[:, day_col] >= 0.5, "day", "night")
    timestamps = [s.target_time for s in snapshots]

    # Multi-fold expanding walk-forward CV: train on [0:cut], validate strictly on future [cut:end]
    n_wf = max(1, min(int(walk_forward_splits), max(1, (n - 40) // 20)))
    initial_train = max(30, int(0.50 * n))
    val_block = max(10, (n - initial_train) // n_wf)

    oof_indices: list[np.ndarray] = []
    oof_xgb_list: list[np.ndarray] = []
    oof_mlp_list: list[np.ndarray] = []
    oof_param_list: list[np.ndarray] = []
    last_xgb_temp = 1.0

    for fold_idx in range(n_wf):
        tr_end = initial_train + fold_idx * val_block
        va_end = n if fold_idx == n_wf - 1 else min(n, tr_end + val_block)
        if tr_end >= n or va_end <= tr_end:
            break

        X_tr, y_tr = X[:tr_end], y[:tr_end]
        X_va = X[tr_end:va_end]
        w_tr = (
            compute_recency_weights(timestamps[:tr_end], half_life_days=recency_half_life_days)
            if recency_half_life_days is not None
            else None
        )

        fold_xgb = LadderXGBModel(
            deltas=deltas,
            xgb_params=xgb_params,
            random_state=random_state + fold_idx,
        )
        fold_xgb.fit(
            X_tr,
            y_tr,
            calibrate_temperature=(len(X_tr) >= calibration_splits * 4),
            calibration_splits=calibration_splits,
            sample_weight=w_tr,
        )
        last_xgb_temp = fold_xgb.temperature

        fold_mlp = LadderMLPModel(
            deltas=deltas,
            epochs=mlp_epochs,
            patience=mlp_patience,
            random_state=random_state + fold_idx,
        ).fit(X_tr, y_tr, sample_weight=w_tr)

        oof_indices.append(np.arange(tr_end, va_end))
        oof_xgb_list.append(fold_xgb.predict_survival(X_va))
        oof_mlp_list.append(fold_mlp.predict_survival(X_va))

        if include_parametric:
            fold_param = HeteroscedasticNormalModel(
                deltas=deltas,
                mean_xgb_params=xgb_params,
                random_state=random_state + fold_idx,
            ).fit(X_tr, y_tr, sample_weight=w_tr)
            oof_param_list.append(fold_param.predict_survival(X_va))

    oof_idx = np.concatenate(oof_indices)
    y_oof = y[oof_idx]
    regimes_oof = regimes[oof_idx]
    surv_xgb_oof = np.vstack(oof_xgb_list)
    surv_mlp_oof = np.vstack(oof_mlp_list)
    surv_nbm_oof = NBMStationBulletinParser.batch_survival_from_normal(
        means=benchmark_means[oof_idx],
        stds=benchmark_stds[oof_idx],
        reference_values=refs[oof_idx],
        deltas=deltas,
    )

    oof_components: dict[str, np.ndarray] = {
        "ladder": surv_xgb_oof,
        "nn": surv_mlp_oof,
        "benchmark": surv_nbm_oof,
    }
    if include_parametric and oof_param_list:
        oof_components["parametric"] = np.vstack(oof_param_list)

    ensemble = LogOddsEnsemble.fit_weights(
        oof_components,
        deltas=deltas,
        realized_deltas=y_oof,
        objective=ensemble_objective,
        regimes=regimes_oof,
        min_regime_samples=15,
    )

    surv_blend_oof, pmf_blend_oof = ensemble.blend_survival_arrays(
        oof_components, regimes=regimes_oof
    )
    cal_oof = evaluate_calibration(surv_blend_oof, deltas, y_oof)
    cal_nbm = evaluate_calibration(surv_nbm_oof, deltas, y_oof)
    rel_diag = reliability_curve(surv_blend_oof, deltas, y_oof)
    pit_diag = randomized_pit_diagnostics(pmf_blend_oof, deltas, y_oof, seed=random_state)

    regime_metrics: dict[str, dict[str, float]] = {}
    for label in ("day", "night"):
        mask = regimes_oof == label
        if int(np.sum(mask)) >= 5:
            rc = evaluate_calibration(surv_blend_oof[mask], deltas, y_oof[mask])
            regime_metrics[label] = {
                "n": int(np.sum(mask)),
                "brier": round(rc.brier_score, 4),
                "crps": round(rc.crps, 4),
            }

    # Refit final production models on 100% of available historical data with recency weights
    w_full = (
        compute_recency_weights(timestamps, half_life_days=recency_half_life_days)
        if recency_half_life_days is not None
        else None
    )
    final_xgb = LadderXGBModel(
        deltas=deltas,
        xgb_params=xgb_params,
        temperature=last_xgb_temp,
        random_state=random_state,
    ).fit(X, y, sample_weight=w_full)
    final_mlp = LadderMLPModel(
        deltas=deltas,
        epochs=mlp_epochs,
        patience=mlp_patience,
        random_state=random_state,
    ).fit(X, y, sample_weight=w_full)
    final_param: HeteroscedasticNormalModel | None = None
    if include_parametric:
        final_param = HeteroscedasticNormalModel(
            deltas=deltas,
            mean_xgb_params=xgb_params,
            random_state=random_state,
        ).fit(X, y, sample_weight=w_full)

    bss_vs_nbm = (
        1.0 - (cal_oof.brier_score / cal_nbm.brier_score)
        if cal_nbm.brier_score > 1e-12
        else 0.0
    )

    return StationModelBundle(
        station_id=station_id.upper(),
        deltas=tuple(float(k) for k in deltas),
        feature_names=builder.feature_names,
        ladder_model=final_xgb,
        nn_model=final_mlp,
        parametric_model=final_param,
        ensemble=ensemble,
        trained_at=datetime.now(UTC),
        metadata={
            "n_samples": n,
            "walk_forward_splits": len(oof_indices),
            "oof_samples": int(len(oof_idx)),
            "recency_half_life_days": recency_half_life_days,
            "xgb_temperature": final_xgb.temperature,
            "parametric_sigma_scale": final_param.sigma_scale_ if final_param else None,
            "mlp_best_epoch": final_mlp.best_epoch_,
            "mlp_best_val_loss": final_mlp.best_val_loss_,
            "oof_brier": cal_oof.brier_score,
            "oof_nbm_brier": cal_nbm.brier_score,
            "oof_bss_vs_nbm": round(bss_vs_nbm, 4),
            "oof_crps": cal_oof.crps,
            "oof_log_loss": cal_oof.log_loss,
            "oof_ece": rel_diag["ece"],
            "oof_pit": pit_diag,
            "oof_regime_metrics": regime_metrics,
            "ensemble_weights": dict(ensemble.weights),
            "ensemble_regime_weights": dict(ensemble.regime_weights),
        },
    )


def station_bundle_dir(station_id: str, model_dir: str | Path) -> Path:
    return Path(model_dir) / station_id.strip().upper()


def save_station_bundle(bundle: StationModelBundle, model_dir: str | Path) -> Path:
    """Persist a trained StationModelBundle to `<model_dir>/<STATION_ID>/`."""
    out_dir = station_bundle_dir(bundle.station_id, model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema_version": 2,
        "station_id": bundle.station_id,
        "deltas": list(bundle.deltas),
        "feature_names": list(bundle.feature_names),
        "trained_at": bundle.trained_at.isoformat(),
        "has_parametric_model": bundle.parametric_model is not None,
        "ensemble": {
            "weights": dict(bundle.ensemble.weights),
            "regime_weights": dict(bundle.ensemble.regime_weights),
            "eps": bundle.ensemble.eps,
        },
        "metadata": bundle.metadata,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with (out_dir / "ladder_xgb.pkl").open("wb") as f:
        pickle.dump(bundle.ladder_model, f)

    if bundle.parametric_model is not None:
        with (out_dir / "parametric_normal.pkl").open("wb") as f:
            pickle.dump(bundle.parametric_model, f)

    torch.save(bundle.nn_model.state_bundle(), out_dir / "nn_mlp.pt")
    return out_dir


def load_station_bundle(
    station_id: str,
    model_dir: str | Path,
    device: str | None = None,
) -> StationModelBundle:
    """Load a persisted StationModelBundle from `<model_dir>/<STATION_ID>/`."""
    in_dir = station_bundle_dir(station_id, model_dir)
    manifest_path = in_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No trained model bundle found for {station_id} in {in_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with (in_dir / "ladder_xgb.pkl").open("rb") as f:
        ladder_model = pickle.load(f)

    param_path = in_dir / "parametric_normal.pkl"
    parametric_model: HeteroscedasticNormalModel | None = None
    if param_path.exists():
        with param_path.open("rb") as f:
            parametric_model = pickle.load(f)

    nn_state = torch.load(in_dir / "nn_mlp.pt", map_location=device or "cpu", weights_only=False)
    nn_model = LadderMLPModel.from_state_bundle(nn_state, device=device)

    ens_cfg = manifest["ensemble"]
    ensemble = LogOddsEnsemble(
        weights=ens_cfg["weights"],
        eps=float(ens_cfg.get("eps", 1e-6)),
        regime_weights=ens_cfg.get("regime_weights") or None,
    )

    return StationModelBundle(
        station_id=str(manifest["station_id"]),
        deltas=tuple(float(k) for k in manifest["deltas"]),
        feature_names=list(manifest["feature_names"]),
        ladder_model=ladder_model,
        nn_model=nn_model,
        parametric_model=parametric_model,
        ensemble=ensemble,
        trained_at=datetime.fromisoformat(manifest["trained_at"]),
        metadata=dict(manifest.get("metadata", {})),
    )
