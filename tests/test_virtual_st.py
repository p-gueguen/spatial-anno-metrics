"""Tests for virtual_st.py — partial Spearman, sparsification, PIT, RSC, G, and control ladder."""
from __future__ import annotations

import numpy as np
import pytest

from spatial_anno_metrics.virtual_st import (
    heldout_gene_control_ladder,
    marginal_baseline_pit,
    nonrandomized_pit_calibration,
    normalized_pairwise_accuracy,
    partial_spearman_uncertainty,
    per_group_sparsification,
    reproducible_signal_correlation,
)


def test_partial_spearman_collapses_mean_redundant_uncertainty():
    """Positive control for uncertainty-vst-2026: u == mu has huge raw rho, ~0 partial rho."""
    rng = np.random.default_rng(0)
    n_spots, n_genes = 200, 40
    # Log-scale predicted means mimicking real ST dynamic range across genes & spots
    mu = np.exp(rng.uniform(-1.0, 4.0, size=(n_spots, n_genes)))
    noise = rng.normal(0.0, 1.0, size=(n_spots, n_genes)) * np.sqrt(mu)
    y = np.maximum(0.0, mu + noise)
    # Exact monotone u = sqrt(mu) -> r(u, mu) == 1 -> collinearity yields NaN (never bogus 0.0)
    u_exact = np.sqrt(mu)
    res_exact = partial_spearman_uncertainty(
        y, mu, u_exact, slide_ids=["s0"] * 100 + ["s1"] * 100, donor_ids=["d0"] * 100 + ["d1"] * 100
    )
    assert res_exact["status"] == "ok"
    assert res_exact["spot_axis_raw_all"] > 0.5
    assert np.isnan(res_exact["spot_axis_partial_all"])
    assert np.isnan(res_exact["gene_axis_partial_all"])

    # Noisy mean-redundant u = sqrt(mu) * jitter -> huge raw rho collapses to ~0 partial rho
    u_noisy = np.sqrt(mu) * np.exp(rng.normal(0.0, 0.25, size=mu.shape))
    res = partial_spearman_uncertainty(
        y, mu, u_noisy, slide_ids=["s0"] * 100 + ["s1"] * 100, donor_ids=["d0"] * 100 + ["d1"] * 100
    )
    assert res["status"] == "ok"
    assert res["spot_axis_raw_all"] > 0.5
    assert abs(res["spot_axis_partial_all"]) < 0.15
    assert res["gene_axis_raw_all"] > 0.5
    assert abs(res["gene_axis_partial_all"]) < 0.15
    assert len(res["spot_axis_partial_all_ci95"]) == 2

    # Homoscedastic constant std returns NaN on gene axis, never 0.0
    res_const = partial_spearman_uncertainty(y, mu, np.ones_like(mu), min_n=30)
    assert np.isnan(res_const["gene_axis_partial_all"])


def test_per_group_sparsification_vs_mu_and_oracle():
    rng = np.random.default_rng(1)
    mu = rng.uniform(1.0, 8.0, size=(120, 10))
    extra_sd = rng.uniform(0.1, 3.0, size=(120, 10))
    y = mu + rng.normal(0.0, extra_sd)
    # True heteroscedastic std recovers substantial oracle reduction above mu_high/mu_low
    res_true = per_group_sparsification(y, mu, extra_sd, n_mu_bins=3)
    assert res_true["status"] == "ok"
    assert res_true["oracle_reduction_recovered"]["pred"] > 0.3
    assert res_true["gain_over_best_mu"] > 0.1
    assert res_true["curves"]["pred"][0] == pytest.approx(1.0)


def test_nonrandomized_pit_and_marginal_baseline():
    rng = np.random.default_rng(2)
    y_train = rng.poisson(3.0, size=(400, 12)).astype(float)
    y_test = rng.poisson(3.0, size=(200, 12)).astype(float)
    res_p = marginal_baseline_pit(y_train, y_test, family="poisson")
    res_nb = marginal_baseline_pit(y_train, y_test, family="nb")
    assert res_p["status"] == "ok" and res_p["ece_pit"] < 0.05
    assert res_nb["status"] == "ok" and res_nb["ece_pit"] < 0.06
    # Degenerate overconfident CDF jumps yield large positive disp_signed
    y0 = np.ones(100)
    over = nonrandomized_pit_calibration(y0, np.full(100, 0.99), np.full(100, 0.99))
    assert over["ece_pit"] > 0.4


@pytest.mark.parametrize("mode", ["laplacian", "diffusion", "fourier"])
def test_rsc_ideal_rate_and_integer_guard(mode):
    rng = np.random.default_rng(3)
    if mode == "fourier":
        gx, gy = np.meshgrid(np.arange(0, 16) * 32.0, np.arange(0, 16) * 32.0, indexing="ij")
        coords = np.column_stack([gx.ravel(), gy.ravel()])
    else:
        coords = rng.uniform(0.0, 500.0, size=(120, 2))
    # Smooth spatial signal across genes
    signal = np.column_stack([
        np.exp(1.2 + 0.8 * np.sin(coords[:, 0] / 80.0)),
        np.exp(1.2 + 0.8 * np.cos(coords[:, 1] / 80.0)),
        np.exp(1.2 + 0.8 * np.sin((coords[:, 0] + coords[:, 1]) / 100.0)),
    ])
    counts = rng.poisson(signal).astype(float)
    y_pred_good = np.log1p(signal)
    res_good = reproducible_signal_correlation(
        counts, y_pred_good, coords, mode=mode, n_splits=3, seed=0,
        fourier_edges_um=(64.0, 128.0, 256.0, 512.0),
    )
    assert res_good["status"] == "ok"
    assert res_good["rsc_coarse"] > 0.70

    # Shuffled prediction collapses RSC near 0
    y_pred_shuf = y_pred_good[rng.permutation(y_pred_good.shape[0])]
    res_bad = reproducible_signal_correlation(
        counts, y_pred_shuf, coords, mode=mode, n_splits=3, seed=0,
        fourier_edges_um=(64.0, 128.0, 256.0, 512.0),
    )
    assert abs(res_bad["rsc_coarse"]) < 0.35

    # Non-integer normalized counts MUST be rejected when check_integer_counts=True
    sk = reproducible_signal_correlation(counts + 0.25, y_pred_good, coords, mode=mode)
    assert sk["status"] == "skipped" and "integer" in sk["reason"]


def test_normalized_pairwise_accuracy_and_control_ladder():
    rng = np.random.default_rng(4)
    n_obs, n_genes = 80, 16
    signal = rng.uniform(0.5, 10.0, size=(n_obs, n_genes))
    counts = rng.poisson(signal).astype(float)
    regions = np.where(np.arange(n_obs) < 40, "A", "B")
    res_g = normalized_pairwise_accuracy(counts, np.log1p(signal), regions=regions, n_splits=2, seed=0)
    assert res_g["status"] == "ok" and res_g["g_unmatched"] > 0.5

    # Control ladder: mean-only predictor shows high mean_dominance_frac & ~1.0 gain retained
    emb = rng.normal(0, 1, size=(n_genes, 6))
    true_gene_means = np.clip(emb @ rng.normal(0, 2, size=6) + 5.0, 0.2, 20.0)
    Y_tr = true_gene_means[None, :] + rng.normal(0, 0.5, size=(100, n_genes))
    Y_te = true_gene_means[None, :] + rng.normal(0, 0.5, size=(60, n_genes))
    Y_pred_mean_only = np.tile(np.mean(Y_tr, axis=0)[None, :], (60, 1))
    lad = heldout_gene_control_ladder(
        Y_tr, Y_te, Y_pred_mean_only, emb, gene_covariates=rng.normal(0, 1, size=(n_genes, 3)),
        test_sections=["s0"] * 30 + ["s1"] * 30, seed=0,
    )
    assert lad["status"] == "ok"
    assert lad["mean_dominance_frac"] > 0.90
    assert abs(lad["mse_delta_reduction_frac"]) < 0.05
    assert "mse_total_genomic_covariate_ridge" in lad
