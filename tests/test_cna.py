"""Tests for cna.py — ST-CNABench segment matching, MCC inversion, dual-view subclones, diploid RMSE."""
from __future__ import annotations

import numpy as np
import pytest

from spatial_anno_metrics.cna import (
    cna_dual_view_subclone_eval,
    cna_segment_matching,
    cna_signal_and_specificity,
    cna_tumor_classification_audit,
)


def test_cna_segment_matching_exact_and_partial_overlap():
    gt = [("chr1", 100, 199, "amp"), ("chr7", 500, 699, "del")]
    pred = [("chr1", 100, 199, "amp"), ("chr7", 500, 549, "del")]  # chr7 only 25% overlap
    res = cna_segment_matching(gt, pred, min_reciprocal_overlap=0.5)
    assert res["status"] == "ok"
    assert res["matching_rate"] == pytest.approx(0.5)
    assert res["boundary_error_norm"] == pytest.approx(0.0)
    assert 0.0 < res["altered_iou"] < 1.0


def test_cna_tumor_classification_catches_label_inversion_and_call_rate():
    rng = np.random.default_rng(0)
    y_true = np.array([True] * 50 + [False] * 50)
    y_inv = ~y_true
    xy = rng.uniform(0, 100, size=(100, 2))
    vm = np.ones(100, dtype=bool)
    vm[80:] = False
    res = cna_tumor_classification_audit(y_true, y_inv, xy=xy, valid_mask=vm)
    assert res["mcc"] < -0.9
    assert res["label_inversion_flag"] is True
    assert res["call_rate"] == pytest.approx(0.8)
    assert np.isfinite(res["spatial_coherence"])


def test_cna_dual_view_subclone_catches_diploid_fake_clusters():
    tc = ["A"] * 20 + ["B"] * 20
    pc = ["c1"] * 20 + ["c2"] * 20
    t_prof = {"A": np.array([1, 1, 0, -1, 0, 0]), "B": np.array([1, 0, 1, 0, -1, 0])}
    # Fake neutral diploid profiles despite perfect ARI=1.0!
    p_prof_flat = {"c1": np.zeros(6), "c2": np.zeros(6)}
    fake = cna_dual_view_subclone_eval(tc, pc, t_prof, p_prof_flat)
    assert fake["ari"] == pytest.approx(1.0)
    assert fake["clone_max_pcc"] == pytest.approx(0.0)
    assert fake["clone_max_f1"] == pytest.approx(0.0)

    good = cna_dual_view_subclone_eval(tc, pc, t_prof, {"c1": t_prof["A"], "c2": t_prof["B"]})
    assert good["clone_max_pcc"] == pytest.approx(1.0)
    assert good["clone_max_f1"] == pytest.approx(1.0)


def test_cna_signal_focal_diploid_and_cnloh():
    gt = np.array([-1, -1, 0, 0, 0, 0, 1, 1, 2, 0], dtype=float)
    pred = gt + np.array([0.1, -0.1, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1, 0.0, 0.0])
    focal = np.array([False] * 8 + [True, False])
    diploid_bad = np.full(10, 0.5)
    cnloh_gt = np.array([False] * 7 + [True, True, True])
    cnloh_sc = np.array([0.1] * 7 + [0.9, 0.8, 0.95])
    res = cna_signal_and_specificity(
        gt, pred, focal_mask=focal, diploid_pred_bins=diploid_bad, cnloh_gt=cnloh_gt, cnloh_score=cnloh_sc
    )
    assert res["gain_auroc"] == pytest.approx(1.0)
    assert res["loss_auroc"] == pytest.approx(1.0)
    assert res["focal_recall"] == pytest.approx(1.0)
    assert res["diploid_rmse"] == pytest.approx(0.5)
    assert res["cnloh_prauc"] == pytest.approx(1.0)
