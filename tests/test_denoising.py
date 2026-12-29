"""Tests for denoising.py — calibration slopes, boundary leakage, bg MCV, 3-view audit."""
from __future__ import annotations

import numpy as np
import pytest

from spatial_anno_metrics.denoising import (
    background_aware_mcv,
    boundary_marker_leakage,
    cellspa_coverage_adjusted_score,
    cross_split_contrast_slopes,
    three_view_selection_audit,
)


def test_cross_split_contrast_slopes_ideal_vs_oversmoothed_vs_zero():
    rng = np.random.default_rng(0)
    n, g = 120, 10
    xy = rng.uniform(0, 100, size=(n, 2))
    ct = np.where(xy[:, 0] < 50, "A", "B")
    true_mu = rng.uniform(2.0, 20.0, size=(n, g))
    true_mu[xy[:, 0] < 50, :5] += 15.0
    true_mu[xy[:, 0] >= 50, 5:] += 15.0
    # Independent binomial split halves
    tr = rng.poisson(0.9 * true_mu).astype(float)
    ho = rng.poisson(0.1 * true_mu).astype(float)
    # Near-oracle prediction should have beta close to 1.0 (low distance)
    good = cross_split_contrast_slopes(tr, ho, true_mu, xy, cell_types=ct)
    assert good["status"] == "ok"
    assert 0.6 <= good["spatial_contrast_slope"] <= 1.5
    assert good["spatial_contrast_distance"] < 0.6
    # Flat constant prediction (zero contrast) gets capped distance log(1000)
    flat = np.full_like(true_mu, 10.0)
    bad = cross_split_contrast_slopes(tr, ho, flat, xy, cell_types=ct)
    assert bad["spatial_contrast_distance"] == pytest.approx(np.log(1000.0))
    # Inverted contrast gives negative slope and capped distance
    inv = np.max(true_mu) - true_mu + 1.0
    neg = cross_split_contrast_slopes(tr, ho, inv, xy, cell_types=ct)
    assert neg["spatial_contrast_slope"] < 0.0
    assert neg["spatial_contrast_distance"] == pytest.approx(np.log(1000.0))


def test_boundary_marker_leakage_anti_wipe_guard():
    rng = np.random.default_rng(1)
    xs, ys = np.meshgrid(np.linspace(0, 100, 10), np.linspace(0, 100, 10))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    ct = np.where(xy[:, 0] < 50, "A", "B")
    # Type A markers: genes 0,1; Type B markers: genes 2,3; housekeeping: 4,5
    Tr = rng.poisson(1.0, size=(100, 6)).astype(float)
    Tr[ct == "A", :2] += 12.0
    Tr[ct == "B", 2:4] += 12.0
    # Inject foreign marker spillover on boundary
    Tr[(ct == "A") & (xy[:, 0] >= 35), 2:4] += 3.0
    Tr[(ct == "B") & (xy[:, 0] <= 65), :2] += 3.0

    # Clean denoiser removes foreign markers while preserving own markers
    Pr_clean = Tr.copy()
    Pr_clean[(ct == "A") & (xy[:, 0] >= 35), 2:4] = 0.0
    Pr_clean[(ct == "B") & (xy[:, 0] <= 65), :2] = 0.0
    r_clean = boundary_marker_leakage(Tr, Pr_clean, xy, ct)
    assert r_clean["status"] == "ok"
    assert r_clean["marker_leakage_rel"] > 0.7
    assert r_clean["own_marker_retention_rel"] == pytest.approx(0.0, abs=1e-6)
    assert r_clean["anti_wipe_pass"] is True

    # Wiping everything fails anti_wipe_pass
    r_wipe = boundary_marker_leakage(Tr, np.zeros_like(Tr), xy, ct)
    assert r_wipe["own_marker_retention_rel"] == pytest.approx(-1.0)
    assert r_wipe["anti_wipe_pass"] is False


def test_background_aware_mcv_penalizes_double_counted_background():
    rng = np.random.default_rng(2)
    xy = rng.uniform(0, 50, size=(60, 2))
    true_bio = rng.uniform(0.5, 4.0, size=(60, 8))
    bg = np.full(60, 0.5)
    ho = rng.poisson(0.1 * (true_bio + bg[:, None])).astype(float)
    clean_pred = 0.1 * true_bio
    dirty_pred = 0.1 * (true_bio + 5.0 * bg[:, None])
    rc = background_aware_mcv(ho, clean_pred, bg, xy=xy, heldout_frac=0.1)
    rd = background_aware_mcv(ho, dirty_pred, bg, xy=xy, heldout_frac=0.1)
    assert rc["status"] == "ok" and np.isfinite(rc["mcv_background_knn"])
    assert rc["mcv_background"] < rd["mcv_background"]


def test_three_view_selection_audit_catches_cell_dropping():
    vendor = [f"c{i}" for i in range(100)]
    # Method A keeps all 100 cells; Method B drops the 40 hardest cells (score 0.2) to inflate native mean
    sc_all = np.concatenate([np.full(60, 0.6), np.full(40, 0.2)])
    res = three_view_selection_audit(
        vendor,
        {"keep_all": vendor, "drop_hard": vendor[:60]},
        {"keep_all": sc_all, "drop_hard": np.full(60, 0.55)},
        heldout_scores={"keep_all": 0.50, "drop_hard": 0.45},
    )
    assert res["status"] == "ok"
    assert res["n_matched_cells"] == 60
    assert res["per_method"]["drop_hard"]["cell_retention_frac"] == pytest.approx(0.6)
    assert res["per_method"]["keep_all"]["matched_mean"] > res["per_method"]["drop_hard"]["matched_mean"]
    assert res["per_method"]["keep_all"]["selection_bias_delta"] < 0.0


def test_cellspa_coverage_adjusted_score_and_m16():
    # 7 of 10 cells pass HQ filter (20 <= tx <= 2000, genes > 20) against n_ref_cells=14 -> mult=0.5
    tx = np.array([10, 50, 100, 500, 1500, 2500, 80, 90, 200, 300], dtype=float)
    ng = np.array([15, 25, 30, 40, 50, 60, 10, 25, 35, 45], dtype=float)
    regs = ["r1", "r1", "r1", "r2", "r2", "r2", "r3", "r3", "r3", "r3"]
    r = cellspa_coverage_adjusted_score(0.58, tx, ng, n_ref_cells=14, region_labels=regs)
    assert r["status"] == "ok"
    assert r["n_hq_seg_cells"] == 7
    assert r["coverage_multiplier"] == pytest.approx(0.5)
    assert r["overall_adjusted"] == pytest.approx(0.29)
    assert np.isfinite(r["m16_entropy_tx_cv_corr"])
