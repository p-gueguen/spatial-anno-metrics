"""Tests for spatial_stats.py — COZI, residual Moran gate, ctSVG, anti-copy, buffer, reliability, geometry."""
from __future__ import annotations

import numpy as np
import pytest

from spatial_anno_metrics.spatial_stats import (
    aggreg_mass_prior_diagnostic,
    buffered_spatial_holdout_split,
    compute_witness_hmac,
    conditional_neighbor_preference_cozi,
    ctsvg_evaluation,
    energy_distance,
    reliability_gated_pearson_delta,
    residual_moran_pseudoreplication_gate,
    sampling_geometry_metrics,
    spatial_grid_antireplication,
    verify_witness_hmac,
)


def test_cozi_recovers_directional_clustering():
    xs, ys = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    ct = np.where(xy[:, 0] < 5, "A", "B")
    res = conditional_neighbor_preference_cozi(xy, ct, k=4, n_perm=100, seed=0)
    assert res["status"] == "ok"
    assert res["cozi"].loc["A", "A"] > 2.0
    assert res["cozi"].loc["A", "B"] < -1.0
    assert 0.0 <= res["ccr"].loc["A", "B"] <= 1.0


def test_residual_moran_gate_flags_smooth_null():
    xs, ys = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    tum = np.repeat("T1", 144)
    comp = np.repeat("C1", 144)
    # Strongly spatially autocorrelated field -> high residual Moran's I & T1E warning
    smooth = np.sin(xy[:, 0] / 2.0) + np.cos(xy[:, 1] / 2.0)
    r_hi = residual_moran_pseudoreplication_gate(smooth, xy, tum, comp, k=6)
    assert r_hi["pseudoreplication_risk"] is True
    assert r_hi["estimated_mixedlm_t1e"] >= 0.25
    assert r_hi["estimated_agg_sign_t1e"] <= 0.05

    rng = np.random.default_rng(0)
    r_lo = residual_moran_pseudoreplication_gate(rng.normal(size=144), xy, tum, comp, k=6)
    assert r_lo["median_residual_moran"] < 0.20


def test_ctsvg_filtered_pair_padj1_penalty():
    # Aggressive filter drops half of true ctSVGs (still penalized as p_adj = 1.0!)
    is_true = np.array([True] * 10 + [False] * 90)
    p_adj = np.concatenate([np.full(5, 0.001), np.full(5, 0.001), np.linspace(0.1, 1.0, 90)])
    tested = np.ones(100, dtype=bool)
    tested[5:10] = False  # 5 true ctSVGs silently filtered out
    res = ctsvg_evaluation(p_adj, is_true, p_raw=p_adj, tested_mask=tested, fdr=0.05)
    assert res["early_precision"] == pytest.approx(0.5)
    assert res["power"] == pytest.approx(0.5)
    assert res["filtered_true_ctsvg_frac"] == pytest.approx(0.5)
    assert res["fdp"] == pytest.approx(0.0)


def test_spatial_grid_antireplication_catches_trivial_copy():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, size=(300, 2))
    feat = np.column_stack([xy[:, 0] / 100.0, xy[:, 1] / 100.0, np.sin(xy[:, 0] / 10.0) + 1.5])
    same = spatial_grid_antireplication(xy, feat, xy, feat)
    assert same["local_similarity"] > 0.99
    assert same["trivial_copy_flag"] is True
    novel = spatial_grid_antireplication(xy, feat, xy, feat[rng.permutation(300)])
    assert novel["local_similarity"] < same["local_similarity"]


def test_buffered_holdout_reliability_gate_energy_and_hmac():
    xs, ys = np.meshgrid(np.linspace(0, 1000, 20), np.linspace(0, 1000, 20))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    target = (xy[:, 0] > 450) & (xy[:, 0] < 550) & (xy[:, 1] > 450) & (xy[:, 1] < 550)
    buf = buffered_spatial_holdout_split(xy, target, buffer_um=200.0)
    assert buf["buffer_excluded_count"] > 0
    assert not np.any(buf["keep_train_mask"] & target)
    assert not np.any(buf["keep_train_mask"] & buf["buffer_mask"])

    rng = np.random.default_rng(1)
    # High-reliability signal passes gate; pure noise gets gated out
    sig = rng.normal(0, 5.0, size=20)
    va = np.tile(sig, (400, 1)) + rng.normal(0, 0.2, size=(400, 20))
    vb = np.tile(sig, (400, 1)) + rng.normal(0, 0.2, size=(400, 20))
    ba = np.zeros(20)
    r_ok = reliability_gated_pearson_delta(
        xy, va, vb, va, baseline_a=ba, baseline_b=ba, tile_size_um=250.0, min_reliability=0.8, seed=0
    )
    assert r_ok["gated_out"] is False and r_ok["pearson_delta"] > 0.9

    na = rng.normal(0, 1.0, size=(400, 20))
    nb = rng.normal(0, 1.0, size=(400, 20))
    r_gate = reliability_gated_pearson_delta(
        xy, na, nb, na, baseline_a=ba, baseline_b=ba, tile_size_um=250.0, min_reliability=0.8, seed=0
    )
    assert r_gate["gated_out"] is True and np.isnan(r_gate["pearson_delta"])

    assert energy_distance(na[:20, :3], na[:20, :3]) == pytest.approx(0.0, abs=1e-6)
    assert energy_distance(na[:20, :3], na[:20, :3] + 5.0) > 1.0

    key = b"secret_key"
    payload = b"spatial_witness_payload"
    mac = compute_witness_hmac(payload, key)
    assert verify_witness_hmac(payload, key, mac) is True
    assert verify_witness_hmac(b"tampered", key, mac) is False


def test_sampling_geometry_metrics():
    xs, ys = np.meshgrid(np.arange(0, 100, 10, dtype=float), np.arange(0, 100, 10, dtype=float))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    sdist = np.random.default_rng(0).normal(loc=5.0, scale=8.0, size=100)
    res = sampling_geometry_metrics(
        xy, unit_area_um2=4.0, eval_radii_um=(0.0, 2.0, 5.0), boundary_signed_dist_um=sdist
    )
    assert res["status"] == "ok"
    assert res["local_sampling_diameter_p95_um"] == pytest.approx(2.0 * np.sqrt(100.0 / np.pi), rel=0.05)
    assert "d_2um" in res["spatial_coverage_pct"]
    assert "boundary_kde_peak_um" in res


def test_aggreg_mass_prior_diagnostic_and_collapse_gate():
    r = aggreg_mass_prior_diagnostic(
        ntre_uniform=0.8,
        ntre_oracle=0.4,
        ntre_same_res=0.3,
        ntre_estimated=0.692,
        mapped_xy=np.column_stack([np.repeat(0.0, 20), np.repeat(0.0, 20)]),
    )
    assert r["status"] == "ok"
    assert r["q1_oracle_gap_recovery"] == pytest.approx(0.8)
    assert r["q2_est_gap_recovery"] == pytest.approx(0.27)
    assert r["unique_target_frac"] == pytest.approx(0.05)
    assert r["collapse_flag"] is True

    r_ok = aggreg_mass_prior_diagnostic(
        ntre_uniform=0.5,
        ntre_oracle=0.5,
        ntre_same_res=0.5,
        mapped_xy=np.column_stack([np.arange(10, dtype=float), np.zeros(10)]),
    )
    assert np.isnan(r_ok["q1_oracle_gap_recovery"])
    assert r_ok["collapse_flag"] is False
