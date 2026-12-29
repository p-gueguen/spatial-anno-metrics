"""Tests for metric_registry.py — directionality guards, dual _qc_pass, and proteomics QC."""
from __future__ import annotations

import numpy as np
import pytest

from spatial_anno_metrics.metric_registry import (
    MetricDirection,
    MetricInfo,
    MetricStrength,
    evaluate_with_qc_pass,
    is_rankable_direction,
    protein_qc_metrics,
)


def test_is_rankable_direction_refuses_none_and_ambiguous():
    assert is_rankable_direction(MetricDirection.MAXIMIZE) is True
    assert is_rankable_direction(MetricDirection.MINIMIZE) is True
    assert is_rankable_direction(MetricDirection.NONE) is False
    assert is_rankable_direction(MetricDirection.AMBIGUOUS) is False
    assert is_rankable_direction("none") is False
    assert is_rankable_direction("ambiguous") is False
    info = MetricInfo(
        name="n_cells",
        direction=MetricDirection.NONE,
        strength=MetricStrength.DESCRIPTIVE,
        range_str="[0, inf)",
        paired_guard=None,
        description="descriptive count",
    )
    assert not is_rankable_direction(info.direction)


def test_evaluate_with_qc_pass_dual_reporting_and_empty_skip():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.1, 2.0, size=(60, 4))
    ct = np.array(["A"] * 30 + ["B"] * 30)
    xy = rng.uniform(0, 100, size=(60, 2))
    qc = np.zeros(60, dtype=bool)
    qc[:40] = True
    res = evaluate_with_qc_pass(protein_qc_metrics, X, ct, xy, qc_mask=qc)
    assert res["status"] == "ok"
    assert res["qc_pass_rate"] == pytest.approx(40 / 60)
    assert res["qc_pass_status"] == "ok"
    assert "marker_variance_evenness_qc_pass" in res
    assert res["directions"]["n_cells"] == "none"

    empty_res = evaluate_with_qc_pass(protein_qc_metrics, X, ct, xy, qc_mask=np.zeros(60, dtype=bool))
    assert empty_res["status"] == "skipped"


def test_protein_qc_anti_goodhart_whole_image_mask_and_zscore_cv_guard():
    rng = np.random.default_rng(42)
    n = 120
    xs, ys = np.meshgrid(np.linspace(0, 100, 12), np.linspace(0, 100, 10))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    ct = np.where(xy[:, 0] < 50, "T", "B")
    # Marker 0 high on left, Marker 1 high on right, Marker 2 uniform noise
    X = rng.uniform(0.05, 0.2, size=(n, 3))
    X[xy[:, 0] < 50, 0] += 5.0
    X[xy[:, 0] >= 50, 1] += 5.0
    # Add boundary spillover into negative cells adjacent to positive region
    X_bleed = X.copy()
    X_bleed[(xy[:, 0] >= 50) & (xy[:, 0] < 65), 0] += 2.0
    X_bleed[(xy[:, 0] < 50) & (xy[:, 0] >= 35), 1] += 2.0

    area = rng.uniform(10, 100, size=n)
    clean = protein_qc_metrics(X, ct, xy, cell_area=area, nuclear_intensity=X * 0.9)
    bleed = protein_qc_metrics(X_bleed, ct, xy, cell_area=area, nuclear_intensity=X_bleed * 1.0)
    assert clean["status"] == "ok"
    # Whole-image/over-expanded mask games nuclear_signal_containment -> 1.0, caught by spillover_ratio!
    assert bleed["nuclear_signal_containment"] > clean["nuclear_signal_containment"]
    assert bleed["spillover_ratio"] > clean["spillover_ratio"] * 2.0

    # Zero-centered z-score table triggers CV anti-explosion guard instead of returning ~1e12
    X_z = (X - X.mean(axis=0)) / X.std(axis=0)
    z_res = protein_qc_metrics(X_z, ct, xy)
    assert z_res["cv_near_zero_mean_guard"] is True
    assert np.isnan(z_res["normalized_total_cv"])


def test_protein_qc_area_confounding_detected():
    rng = np.random.default_rng(7)
    n = 80
    area = np.linspace(10, 200, n)
    xy = rng.uniform(0, 50, size=(n, 2))
    ct = np.array(["A"] * 40 + ["B"] * 40)
    X = np.column_stack([area * 0.5, area * 1.2 + rng.normal(0, 0.1, n), rng.uniform(1, 2, n)])
    res = protein_qc_metrics(X, ct, xy, cell_area=area)
    assert res["max_marker_variance_explained_by_covariate"] > 0.99
