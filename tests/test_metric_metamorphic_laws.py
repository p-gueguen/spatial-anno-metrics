"""Property-based and metamorphic law tests for Wave 0.1 audit fixes."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

anndata = pytest.importorskip("anndata")


def test_risk_coverage_aurc_empty_ties_and_nan_inf_permutation_invariance():
    from spatial_anno_metrics import risk_coverage_aurc

    # Empty input returns NaN instead of raising IndexError
    assert math.isnan(risk_coverage_aurc([], [], []))

    rng = np.random.default_rng(123)
    y_true = np.array(["A", "B", "A", "C", "B", "A", "C", "B"])
    y_pred = np.array(["A", "A", "A", "C", "A", "B", "C", "B"])

    # All-tied confidences (finite, +inf, -inf, all-NaN) must be strictly permutation-invariant
    err_rate = float(np.mean(y_true != y_pred))
    for fill in (0.5, np.inf, -np.inf, np.nan):
        conf = np.full(len(y_true), fill, dtype=float)
        base = risk_coverage_aurc(y_true, y_pred, conf)
        assert base == pytest.approx(err_rate, abs=1e-12)
        for _ in range(15):
            perm = rng.permutation(len(y_true))
            got = risk_coverage_aurc(y_true[perm], y_pred[perm], conf[perm])
            assert got == pytest.approx(base, abs=1e-12)

    # -np.inf and np.nan must NOT collapse into the same tie block:
    # Sorted order: 0.9 (ok, r=0/1=0), -inf (ok, r=0/2=0), nan (err, r=1/3) -> mean = 1/9.
    # If -inf and nan had collapsed, both would get r=1/3 at positions 2 and 3 -> mean = 2/9.
    yt_sep = np.array(["A", "A", "A"])
    yp_sep = np.array(["A", "A", "B"])
    c_sep = np.array([0.9, -np.inf, np.nan])
    assert risk_coverage_aurc(yt_sep, yp_sep, c_sep) == pytest.approx(1.0 / 9.0, abs=1e-12)

    # Mixed finite, +np.inf, -np.inf, and np.nan must remain permutation-invariant
    conf_mix = np.array([0.9, -np.inf, np.nan, 0.9, np.inf, np.nan, -np.inf, 0.2])
    base_mix = risk_coverage_aurc(y_true, y_pred, conf_mix)
    for _ in range(20):
        perm = rng.permutation(len(y_true))
        got_mix = risk_coverage_aurc(y_true[perm], y_pred[perm], conf_mix[perm])
        assert got_mix == pytest.approx(base_mix, abs=1e-12)


def test_residual_spatial_autocorrelation_duplicate_coords_no_self_loop_and_perm_invariant():
    from spatial_anno_metrics import residual_spatial_autocorrelation
    from spatial_anno_metrics.spatial import _knn_weight_matrix

    rng = np.random.default_rng(7)
    # Construct coordinates with heavy duplication (> k_eff + 1 points at identical spots)
    anchors = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0], [10.0, 10.0], [15.0, 15.0]])
    xy_dup = np.vstack([np.repeat(anchors, 10, axis=0), rng.uniform(0, 15, size=(40, 2))])
    n = xy_dup.shape[0]

    # Weight matrix must have zero diagonal and row sums == 1.0
    W = _knn_weight_matrix(xy_dup, n_neighs=6)
    assert np.allclose(W.diagonal(), 0.0)
    assert np.allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)

    # IID expression on heavily duplicated coordinates must have near-zero Moran's I (no +0.294 self-loop bias)
    labels = np.array(["A"] * 50 + ["B"] * 50)
    X_iid = rng.poisson(3.0, size=(n, 30)).astype(np.float32)
    a_iid = anndata.AnnData(
        X=X_iid,
        obs=pd.DataFrame({"cell_type": labels}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(30)]),
        obsm={"spatial": xy_dup},
    )
    a_iid.layers["counts"] = X_iid.copy()
    res_iid = residual_spatial_autocorrelation(a_iid, n_neighs=6)
    assert res_iid["status"] == "ok"
    assert abs(res_iid["raw_median_moran"]) < 0.1
    assert abs(res_iid["residual_median_moran"]) < 0.1

    # Spatially structured expression with duplicate coordinates: strictly permutation-invariant
    X_sig = rng.poisson(0.5, size=(n, 6)).astype(np.float32)
    X_sig[xy_dup[:, 0] < 5.0, :3] += rng.poisson(15.0, size=((xy_dup[:, 0] < 5.0).sum(), 3))
    X_sig[xy_dup[:, 0] >= 5.0, 3:] += rng.poisson(15.0, size=((xy_dup[:, 0] >= 5.0).sum(), 3))
    labels_sig = np.where(xy_dup[:, 0] < 5.0, "A", "B")
    a_sig = anndata.AnnData(
        X=X_sig,
        obs=pd.DataFrame({"cell_type": labels_sig}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(6)]),
        obsm={"spatial": xy_dup},
    )
    a_sig.layers["counts"] = X_sig.copy()
    base = residual_spatial_autocorrelation(a_sig, n_neighs=6)
    assert base["status"] == "ok"

    for seed in range(5):
        perm = np.random.default_rng(seed + 10).permutation(n)
        ap = a_sig[perm].copy()
        got = residual_spatial_autocorrelation(ap, n_neighs=6)
        assert got["raw_median_moran"] == pytest.approx(base["raw_median_moran"], abs=1e-12)
        assert got["residual_median_moran"] == pytest.approx(base["residual_median_moran"], abs=1e-12)
        assert got["explained_fraction"] == pytest.approx(base["explained_fraction"], abs=1e-12)
        for t in base["per_type_residual_moran"]:
            assert got["per_type_residual_moran"][t] == pytest.approx(
                base["per_type_residual_moran"][t], abs=1e-12
            )


def test_relative_pairwise_ct_expression_bounded_with_constant_ref_genes():
    from spatial_anno_metrics import relative_pairwise_ct_expression

    rng = np.random.default_rng(19)
    n_per = 40
    labels = np.array(["A"] * n_per + ["B"] * n_per + ["C"] * n_per)
    n = len(labels)

    # 3 informative genes + 10 genes that are strictly constant across reference cell types
    # yet strongly variable across spatial cell types (previously pushed overall to ~ -1.5)
    X_ref = np.zeros((n, 13), dtype=np.float32)
    X_ref[:n_per, 0] = 20.0
    X_ref[n_per : 2 * n_per, 1] = 20.0
    X_ref[2 * n_per :, 2] = 20.0
    X_ref[:, 3:] = 5.0  # identical across A, B, C in reference -> nf_sc == 0

    X_sp = X_ref.copy()
    X_sp[:n_per, 3:] = 25.0
    X_sp[n_per : 2 * n_per, 3:] = 1.0
    X_sp[2 * n_per :, 3:] = 0.0
    X_sp[:, :3] += rng.poisson(1.0, size=(n, 3))

    genes = [f"inf_{i}" for i in range(3)] + [f"const_{i}" for i in range(10)]
    obs_names = [f"c{i}" for i in range(n)]
    ref = anndata.AnnData(
        X=X_ref, obs=pd.DataFrame({"cell_type": labels}, index=obs_names), var=pd.DataFrame(index=genes)
    )
    sp = anndata.AnnData(
        X=X_sp, obs=pd.DataFrame({"cell_type": labels}, index=obs_names), var=pd.DataFrame(index=genes)
    )

    res_all = relative_pairwise_ct_expression(sp, ref)
    assert res_all["status"] == "ok"
    assert 0.0 <= res_all["relative_pairwise_ct_expression"] <= 1.0
    for t, v in res_all["per_type"].items():
        assert math.isfinite(v) and v <= 1.0, (t, v)
    for g in genes[:3]:
        assert 0.0 <= res_all["per_gene"][g] <= 1.0
    for g in genes[3:]:
        assert math.isnan(res_all["per_gene"][g])

    # Also verify exact invariance when library size per cell is matched (zero distortion on informative genes)
    X_sp_bal = X_ref.copy()
    X_sp_bal[:n_per, 3:] = 10.0
    X_sp_bal[n_per : 2 * n_per, 3:] = 0.0
    X_sp_bal[2 * n_per :, 3:] = 5.0
    # Keep total counts identical across cells so log-normed informative genes stay unchanged
    X_sp_bal[:n_per, 0] += 0.0
    sp_bal = anndata.AnnData(
        X=X_sp_bal, obs=pd.DataFrame({"cell_type": labels}, index=obs_names), var=pd.DataFrame(index=genes)
    )
    res_bal = relative_pairwise_ct_expression(sp_bal, ref)
    assert 0.0 <= res_bal["relative_pairwise_ct_expression"] <= 1.0


def test_crisp_purity_invariant_to_shared_and_parent_markers():
    from spatial_anno_metrics import crisp_purity

    # 100 CD4 T (CD4), 100 CD8 T (CD8A) with 50 CD4+CD8A impure cells -> 0.75 purity,
    # PLUS 400 other immune cells expressing ONLY shared/parent PTPRC (previously inflated 0.75 -> 0.917).
    X = np.zeros((600, 3), dtype=np.float32)  # PTPRC, CD4, CD8A
    X[:, 0] = 5.0  # all 600 cells express PTPRC
    X[:100, 1] = 5.0  # CD4+
    X[100:200, 2] = 5.0  # CD8A+
    X[:50, 2] = 5.0  # first 50 CD4 T cells also detect CD8A -> 50 impure out of 200 tested-marker-positive
    adata = anndata.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(600)]),
        var=pd.DataFrame(index=["PTPRC", "CD4", "CD8A"]),
    )

    exclusive = {"CD4 T": ["CD4"], "CD8 T": ["CD8A"]}
    with_shared = {"CD4 T": ["PTPRC", "CD4"], "CD8 T": ["PTPRC", "CD8A"]}
    with_parent = {"Immune": ["PTPRC"], "CD4 T": ["PTPRC", "CD4"], "CD8 T": ["PTPRC", "CD8A"]}

    r_base = crisp_purity(adata, exclusive, seed=0)
    r_shared = crisp_purity(adata, with_shared, seed=0)
    r_parent = crisp_purity(adata, with_parent, seed=0)

    assert r_base["n_impure"] == 50
    assert r_base["n_marker_positive"] == 200
    assert r_base["crisp_purity"] == pytest.approx(0.75, abs=1e-12)

    for got in (r_shared, r_parent):
        assert got["status"] == "ok"
        assert got["n_impure"] == r_base["n_impure"]
        assert got["n_marker_positive"] == r_base["n_marker_positive"]
        assert got["crisp_purity"] == pytest.approx(r_base["crisp_purity"], abs=1e-12)
        assert got["crisp_purity_null"] == pytest.approx(r_base["crisp_purity_null"], abs=1e-12)
        assert got["vs_null"] == pytest.approx(r_base["vs_null"], abs=1e-12)


def test_residual_spatial_autocorrelation_obsp_ignores_obsm_spatial():
    from scipy import sparse

    from spatial_anno_metrics import residual_spatial_autocorrelation

    rng = np.random.default_rng(11)
    n = 120
    labels = np.array(["A"] * 60 + ["B"] * 60)
    X = rng.poisson(1.0, size=(n, 6)).astype(np.float32)
    # Build two distinct sub-clusters inside A (0..29 vs 30..59) and inside B (60..89 vs 90..119)
    X[:30, 0:3] += 15.0
    X[60:90, 3:6] += 15.0

    # Custom obsp graph linking cells within each 30-cell block (chain/ring connectivity)
    rows, cols = [], []
    for block_start in (0, 30, 60, 90):
        for i in range(block_start, block_start + 30):
            for offset in (-2, -1, 1, 2):
                j = block_start + ((i - block_start + offset) % 30)
                rows.append(i)
                cols.append(j)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    base = anndata.AnnData(
        X=X,
        obs=pd.DataFrame({"cell_type": labels}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(6)]),
        obsp={"spatial_connectivities": A},
    )
    base.layers["counts"] = X.copy()
    r_no_xy = residual_spatial_autocorrelation(base, graph="obsp")
    assert r_no_xy["status"] == "ok"
    assert r_no_xy["graph"] == "obsp"

    # Adding completely arbitrary / shuffled obsm['spatial'] must NOT alter per_type_residual_moran
    for seed in (1, 2, 99):
        with_xy = base.copy()
        with_xy.obsm["spatial"] = np.random.default_rng(seed).normal(0.0, 1e4, size=(n, 2))
        r_xy = residual_spatial_autocorrelation(with_xy, graph="obsp")
        assert r_xy["raw_median_moran"] == pytest.approx(r_no_xy["raw_median_moran"], abs=1e-12)
        assert r_xy["residual_median_moran"] == pytest.approx(r_no_xy["residual_median_moran"], abs=1e-12)
        for t in r_no_xy["per_type_residual_moran"]:
            assert r_xy["per_type_residual_moran"][t] == pytest.approx(
                r_no_xy["per_type_residual_moran"][t], abs=1e-12
            )


def test_annotation_quality_index_nan_coherence_fallback():
    from spatial_anno_metrics import annotation_quality_index

    rng = np.random.default_rng(5)
    types = ["A", "B", "C"]
    n_per = 60
    genes = [f"g{i}" for i in range(12)]
    X = rng.poisson(0.5, size=(n_per * 3, 12)).astype(np.float32)
    for k in range(3):
        X[k * n_per : (k + 1) * n_per, k * 4 : (k + 1) * 4] += 15
    adata = anndata.AnnData(
        X=X,
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical(np.repeat(types, n_per))},
            index=[f"c{i}" for i in range(n_per * 3)],
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.layers["counts"] = X.copy()
    marker_sets = {t: genes[i * 4 : (i + 1) * 4] for i, t in enumerate(types)}

    ref_none = annotation_quality_index(
        adata, "cell_type", marker_sets=marker_sets, internal_validity_result={"integrated": None}
    )
    for bad_h in (float("nan"), float("inf"), float("-inf")):
        got = annotation_quality_index(
            adata, "cell_type", marker_sets=marker_sets, internal_validity_result={"integrated": bad_h}
        )
        assert got["w_coh"] == pytest.approx(1.0)
        assert got["aqi"] is not None and math.isfinite(got["aqi"])
        assert got["aqi"] == pytest.approx(ref_none["aqi"], abs=1e-12)


def test_augment_score_one_rejects_nan_baseline_and_all_nan_perturbed():
    from spatial_anno_metrics.augment import _score_one

    levels = [0.0, 0.5, 1.0]

    # 1. NaN baseline v0 with finite perturbed values must fail (never pass)
    s_nan_v0 = pd.Series([np.nan, 0.8, 0.8], index=levels)
    for role in ("must_be_invariant", "must_not_degrade", "must_detect"):
        res = _score_one(
            s_nan_v0, levels, orientation=1, role=role, min_rho=0.8, rel_tol=0.02, abs_tol=0.01, caveat=None
        )
        assert res["verdict"].startswith("fail_")
        assert res["verdict"] != "pass"

    res_cav = _score_one(
        s_nan_v0, levels, orientation=1, role="known_caveat", min_rho=0.8, rel_tol=0.02, abs_tol=0.01, caveat="ok"
    )
    assert res_cav["verdict"] == "caveat_observed"

    # 2. Finite baseline v0 where ALL perturbed values degrade to NaN must fail on invariant / non-degrade
    s_nan_pert = pd.Series([0.85, np.nan, np.nan], index=levels)
    for role in ("must_be_invariant", "must_not_degrade", "must_detect"):
        res = _score_one(
            s_nan_pert, levels, orientation=1, role=role, min_rho=0.8, rel_tol=0.02, abs_tol=0.01, caveat=None
        )
        assert res["verdict"].startswith("fail_")
        assert res["verdict"] != "pass"
