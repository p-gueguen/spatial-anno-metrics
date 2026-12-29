"""Tests for domains_audit.py — SE, CME, SCS sign convention, rare/boundary F1, halo, seeds, ranking."""
from __future__ import annotations

import numpy as np
import pytest

from spatial_anno_metrics.domains_audit import (
    cross_method_entropy,
    domain_construct_validity,
    halo_edge_retention,
    integration_coverage_ranking,
    seed_reproducibility_audit,
    smoothness_entropy,
    spatial_coherence_score_scs,
)


def _grid_xy(nx=10, ny=10):
    xs, ys = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    return np.column_stack([xs.ravel(), ys.ravel()])


def test_se_cme_and_scs_sign_convention():
    rng = np.random.default_rng(0)
    xy = _grid_xy(10, 10)
    smooth = np.where(xy[:, 0] < 5, "A", "B")
    noisy = rng.choice(["A", "B"], size=100)
    se_s = smoothness_entropy(xy, smooth, k=6)
    se_n = smoothness_entropy(xy, noisy, k=6)
    assert se_s["se_mean"] < se_n["se_mean"]

    # Permuted cluster IDs give CME == 0.0 (Hungarian aligned)
    permuted = np.where(smooth == "A", "clust_9", "clust_1")
    cme_eq = cross_method_entropy([smooth, permuted])
    assert cme_eq["status"] == "ok" and cme_eq["cme_mean"] == pytest.approx(0.0)
    cme_diff = cross_method_entropy([smooth, noisy])
    assert cme_diff["cme_mean"] > 0.3
    assert cross_method_entropy([smooth, np.repeat(["X", "Y", "Z"], 34)[:100]])["status"] == "skipped"

    # SCS: more negative = stronger spatial coherence
    scs_s = spatial_coherence_score_scs(xy, smooth, k=6, n_perm=50, seed=0)
    scs_n = spatial_coherence_score_scs(xy, noisy, k=6, n_perm=50, seed=0)
    assert scs_s["direction"] == "minimize"
    assert scs_s["scs"] < -3.0
    assert scs_s["scs"] < scs_n["scs"] - 2.0


def test_domain_construct_validity_rare_f1_boundary_f1_and_churn():
    xy = _grid_xy(10, 10)
    y_true = np.where(xy[:, 0] < 5, "A", "B").astype(object)
    y_true[:4] = "RARE"  # 4/100 <= 5%
    y_pred_good = y_true.copy()
    good = domain_construct_validity(xy, y_true, y_pred_good, y_init=y_true, k=4, rare_frac=0.05)
    assert good["rare_f1"] == pytest.approx(1.0)
    assert good["boundary_f1"] == pytest.approx(1.0)
    assert good["churn"] == pytest.approx(0.0)
    assert good["rare_attainable"] is True

    # Over-merged prediction pins rare-F1 == 0 and flags rare_attainable == False
    y_merged = np.where(xy[:, 0] < 5, "A", "B")
    bad = domain_construct_validity(xy, y_true, y_merged, y_init=y_true, k=4, rare_frac=0.05)
    assert bad["rare_f1"] == 0.0
    assert bad["rare_attainable"] is False
    assert bad["boundary_f1"] < 1.0


def test_halo_edge_retention_contiguous_vs_shuffled():
    rng = np.random.default_rng(1)
    xy = _grid_xy(10, 10)
    contig = np.where(xy[:, 0] < 5, "b0", "b1")
    shuf = contig[rng.permutation(100)]
    rc = halo_edge_retention(xy, contig, core_masks=[contig == "b0", contig == "b1"], k=4)
    rs = halo_edge_retention(xy, shuf, core_masks=[shuf == "b0", shuf == "b1"], k=4)
    assert rc["intra_batch_edge_retention"] > rs["intra_batch_edge_retention"] + 0.3


def test_seed_reproducibility_decoupling_and_coverage_ranking():
    rng = np.random.default_rng(2)
    y_true = np.array(["A"] * 30 + ["B"] * 30 + ["C"] * 30)
    # 4 seeds with same ref ARI (~0.3) yet wildly different partitions (score_map_decoupling!)
    seeds = {}
    for s in range(4):
        arr = np.repeat(["0", "1", "2"], 30)
        # Keep first 10 of each class exact, scramble the remaining 20 differently per seed
        perm = rng.permutation(90)
        idx = np.r_[np.arange(10, 30), np.arange(40, 60), np.arange(70, 90)]
        arr[idx] = arr[idx][rng.permutation(idx.size)]
        seeds[s] = arr
    _ = perm
    rep = seed_reproducibility_audit(seeds, y_true=y_true, iso_tol=0.10, decouple_instability=0.20)
    assert rep["status"] == "ok"
    assert rep["score_map_decoupling"] is True
    assert np.isfinite(rep["split_half_consensus_ari"])

    # Coverage ranking exposes rank_batch/rank_bio/coverage separately; exact closed-form check:
    # complete: overall_rank=2.0 -> perf=0.5, cov=1.0 -> final=0.7*0.5+0.3*1.0=0.65 (wait: avg rank across t1=2, t2=1 -> 1.5 -> perf=0.75 -> final=0.825)
    # partial:  overall_rank=1.0 -> perf=1.0, cov=0.5 -> final=0.7*1.0+0.3*0.5=0.85
    scores = {
        "complete": {"t1": {"batch": 0.9, "bio": 0.8}, "t2": {"batch": 0.8, "bio": 0.8}},
        "partial": {"t1": {"batch": 0.95, "bio": 0.85}},
    }
    rk = integration_coverage_ranking(scores)
    assert rk["per_method"]["complete"]["coverage_ratio"] == pytest.approx(1.0)
    assert rk["per_method"]["partial"]["coverage_ratio"] == pytest.approx(0.5)
    assert rk["per_method"]["complete"]["final_score"] == pytest.approx(0.825)
    assert rk["per_method"]["partial"]["final_score"] == pytest.approx(0.85)

    # Equal performance on shared task: coverage strictly breaks the tie in favor of complete
    scores_tie = {
        "complete": {"t1": {"batch": 0.9, "bio": 0.8}, "t2": {"batch": 0.8, "bio": 0.8}},
        "partial": {"t1": {"batch": 0.9, "bio": 0.8}},
    }
    rk_tie = integration_coverage_ranking(scores_tie)
    assert rk_tie["per_method"]["complete"]["final_score"] > rk_tie["per_method"]["partial"]["final_score"]
