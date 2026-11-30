"""Unit tests for LogOddsEnsemble, PAVA monotonicity, Brier Score, CRPS, and benchmark feeds."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit, logit

from src.models.base import (
    DEFAULT_DELTAS,
    enforce_monotone_survival,
    pmf_to_survival,
    survival_to_pmf,
)
from src.models.benchmark_feed import (
    GaussianBenchmarkAdapter,
    ImpliedVolBenchmarkAdapter,
    NBMStationBulletinParser,
)
from src.models.ensemble import (
    DEFAULT_ENSEMBLE_WEIGHTS,
    LogOddsEnsemble,
    brier_score,
    crps_discrete,
    evaluate_calibration,
)


def test_pava_enforces_l2_optimal_non_increasing_survival() -> None:
    raw = np.array([0.95, 0.50, 0.70, 0.60, 0.10])
    monotone = enforce_monotone_survival(raw)
    # Blocks: [0.95], avg([0.50, 0.70, 0.60]) = 0.60, [0.10]
    np.testing.assert_allclose(monotone, [0.95, 0.60, 0.60, 0.60, 0.10], atol=1e-12)
    assert np.all(np.diff(monotone) <= 1e-12)


def test_survival_pmf_exact_roundtrip() -> None:
    surv = np.array([0.98, 0.85, 0.60, 0.25, 0.05])
    pmf = survival_to_pmf(surv)
    assert pmf.shape == (6,)
    assert np.sum(pmf) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(pmf, [0.02, 0.13, 0.25, 0.35, 0.20, 0.05], atol=1e-12)
    recovered = pmf_to_survival(pmf)
    np.testing.assert_allclose(recovered, surv, atol=1e-12)


def test_log_odds_ensemble_matches_exact_formula_and_normalizes() -> None:
    p_ladder = np.array([0.05, 0.25, 0.50, 0.15, 0.05])
    p_nn = np.array([0.04, 0.20, 0.55, 0.16, 0.05])
    p_nbm = np.array([0.10, 0.30, 0.35, 0.20, 0.05])

    weights = DEFAULT_ENSEMBLE_WEIGHTS
    ens = LogOddsEnsemble(weights=weights)
    blended = ens.blend_pmfs({"ladder": p_ladder, "nn": p_nn, "benchmark": p_nbm})

    # Manual exact formula: p_blend(x) = prod_m p_m(x)^{w_m} / Z
    unnorm = (
        (p_ladder ** weights["ladder"])
        * (p_nn ** weights["nn"])
        * (p_nbm ** weights["benchmark"])
    )
    expected = unnorm / np.sum(unnorm)

    assert np.sum(blended) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(blended, expected, atol=1e-12)


def test_log_odds_veto_property_vs_linear_pool() -> None:
    """When NBM flags a tail outcome as a ~2-sigma event, log-odds suppresses it far harder than linear avg."""
    # Bin 2 is the controversial warm-tail outcome
    p_ladder = np.array([0.10, 0.30, 0.60])
    p_nbm = np.array([0.495, 0.50, 0.005])

    ens = LogOddsEnsemble(weights={"ladder": 0.75, "benchmark": 0.23})
    log_pool = ens.blend_pmfs({"ladder": p_ladder, "benchmark": p_nbm})

    linear_pool = (0.75 * p_ladder + 0.23 * p_nbm) / (0.75 + 0.23)

    assert np.sum(log_pool) == pytest.approx(1.0, abs=1e-12)
    # Log-odds pool vetoes bin 2 significantly more aggressively than linear pooling
    assert log_pool[2] < linear_pool[2] - 0.10
    assert log_pool[2] < 0.35


def test_log_odds_blend_distributions_produces_monotone_normalized_forecast() -> None:
    deltas = list(DEFAULT_DELTAS)
    d_ladder = GaussianBenchmarkAdapter(mean=72.0, std=0.9, source_name="ladder_xgb").to_distribution(
        event_id="KXTEMP-LAX-08", reference_value=70.0, deltas=deltas
    )
    d_nn = GaussianBenchmarkAdapter(mean=71.8, std=1.0, source_name="nn_mlp").to_distribution(
        event_id="KXTEMP-LAX-08", reference_value=70.0, deltas=deltas
    )
    d_nbm = GaussianBenchmarkAdapter(mean=70.8, std=1.6, source_name="nbm_benchmark").to_distribution(
        event_id="KXTEMP-LAX-08", reference_value=70.0, deltas=deltas
    )

    ens = LogOddsEnsemble(weights=DEFAULT_ENSEMBLE_WEIGHTS)
    blended = ens.blend_distributions({"ladder": d_ladder, "nn": d_nn, "benchmark": d_nbm})

    assert sum(blended.pmf_probs) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(blended.survival_probs) <= 1e-12)
    # At >=72°F (delta=+2), NBM skepticism pulls blended survival below ladder's survival
    p_72_ladder = d_ladder.prob_at_or_above(72.0)
    p_72_nbm = d_nbm.prob_at_or_above(72.0)
    p_72_blend = blended.prob_at_or_above(72.0)
    assert p_72_ladder is not None and p_72_nbm is not None and p_72_blend is not None
    assert p_72_nbm < p_72_blend < p_72_ladder


def test_binary_log_odds_helper_matches_logit_formula() -> None:
    probs = {"ladder": 0.70, "nn": 0.65, "benchmark": 0.30}
    weights = {"ladder": 0.375, "nn": 0.50, "benchmark": 0.115}
    got = LogOddsEnsemble.blend_binary_log_odds(probs, weights)
    expected = float(
        expit(
            0.375 * logit(0.70)
            + 0.50 * logit(0.65)
            + 0.115 * logit(0.30)
        )
    )
    assert got == pytest.approx(expected, abs=1e-12)


def test_brier_and_crps_exact_values_and_strict_propriety() -> None:
    # Single-rung binary check: deltas=[1.0], support=[-0.0, 1.0] -> {0, 1}
    deltas = [1.0]
    surv = np.array([[0.8], [0.2]])
    pmf = survival_to_pmf(surv)
    realized = np.array([1.0, 0.0])

    bs, per_rung = brier_score(surv, deltas, realized)
    # Errors: (0.8 - 1)^2 = 0.04 and (0.2 - 0)^2 = 0.04 -> mean = 0.04
    assert bs == pytest.approx(0.04, abs=1e-12)
    assert per_rung[1.0] == pytest.approx(0.04, abs=1e-12)

    # For unit-step 2-state discrete distribution {0, 1}, CRPS equals Brier score!
    crps_val = crps_discrete(pmf, deltas, realized)
    assert crps_val == pytest.approx(0.04, abs=1e-12)

    # Strict propriety check on multi-rung distribution: true distribution beats shifted forecast
    rng = np.random.default_rng(123)
    true_deltas = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    true_pmf = np.array([0.05, 0.10, 0.25, 0.30, 0.15, 0.10, 0.05])
    support = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    draws = rng.choice(support, size=4000, p=true_pmf)

    true_pmf_mat = np.tile(true_pmf, (len(draws), 1))
    bad_pmf = np.array([0.25, 0.25, 0.20, 0.15, 0.08, 0.05, 0.02])
    bad_pmf_mat = np.tile(bad_pmf, (len(draws), 1))

    crps_true = crps_discrete(true_pmf_mat, true_deltas, draws)
    crps_bad = crps_discrete(bad_pmf_mat, true_deltas, draws)
    assert crps_true < crps_bad

    # Verify evaluate_calibration returns consistent metrics and positive edge correlation
    true_surv = pmf_to_survival(true_pmf_mat)
    mkt_surv = pmf_to_survival(bad_pmf_mat)
    metrics = evaluate_calibration(true_surv, true_deltas, draws, market_survival_probs=mkt_surv)
    assert metrics.crps == pytest.approx(crps_true, abs=1e-12)
    assert metrics.edge_realized_corr_pearson is not None
    assert metrics.edge_realized_corr_pearson > 0.15


def test_fit_weights_improves_over_bad_model() -> None:
    rng = np.random.default_rng(7)
    n = 400
    deltas = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    true_mu = rng.normal(0.5, 1.0, size=n)
    y = np.clip(np.round(true_mu + rng.normal(0.0, 0.8, size=n)), -3.0, 3.0)

    # Good model tracks true_mu closely; noisy model has large bias and error
    surv_good = NBMStationBulletinParser.batch_survival_from_normal(
        means=true_mu, stds=np.full(n, 0.9), reference_values=np.zeros(n), deltas=deltas
    )
    surv_noisy = NBMStationBulletinParser.batch_survival_from_normal(
        means=true_mu + rng.normal(1.5, 1.5, size=n),
        stds=np.full(n, 1.5),
        reference_values=np.zeros(n),
        deltas=deltas,
    )

    fitted = LogOddsEnsemble.fit_weights(
        {"good": surv_good, "noisy": surv_noisy},
        deltas=deltas,
        realized_deltas=y,
        objective="crps",
    )
    assert fitted.weights["good"] > fitted.weights["noisy"]


def test_nbm_station_bulletin_parser_and_iv_adapter() -> None:
    bulletin = """
    KLAX   NBM V4.2 NBH GUIDANCE   08/10/2026  1200 UTC
    UTC   13  14  15  16
    TMP   71  73  75  76
    TSD  1.4 1.5 1.7 1.8
    """
    entries = NBMStationBulletinParser.parse_text_bulletin(bulletin)
    assert len(entries) == 4
    assert entries[2].station_id == "KLAX"
    assert entries[2].valid_hour_utc == 15
    assert entries[2].mean_temp_f == 75.0
    assert entries[2].std_temp_f == 1.7

    nbm_dist = NBMStationBulletinParser.entry_to_adapter(entries[2]).to_distribution(
        event_id="KXTEMP-LAX-15",
        reference_value=74.0,
        deltas=DEFAULT_DELTAS,
    )
    assert sum(nbm_dist.pmf_probs) == pytest.approx(1.0, abs=1e-12)
    p_75 = nbm_dist.prob_at_or_above(75.0)
    assert p_75 is not None
    assert 0.50 < p_75 < 0.70

    # Black-Scholes IV adapter for financial/crypto threshold ladder
    iv_dist = ImpliedVolBenchmarkAdapter(
        spot_price=100_000.0,
        annualized_iv=0.60,
        time_to_expiry_years=1.0 / 365.0,
    ).to_distribution(
        event_id="KXBTC-100K",
        reference_value=100_000.0,
        deltas=[-3000.0, -1000.0, 0.0, 1000.0, 3000.0],
    )
    assert sum(iv_dist.pmf_probs) == pytest.approx(1.0, abs=1e-12)
    p_atm = iv_dist.prob_at_or_above(100_000.0)
    assert p_atm is not None
    assert 0.48 <= p_atm <= 0.51
