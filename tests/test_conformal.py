"""Tests for conformal.py - conformal prediction sets: coverage, Mondrian (class-conditional), hierarchy
collapse."""
from __future__ import annotations

import numpy as np
import pytest

anndata = pytest.importorskip("anndata")


def _peaked_proba(y, classes, peak=0.9, seed=0):
    """Confident-classifier probabilities: peak mass on the true class + Dirichlet-ish noise."""
    rng = np.random.default_rng(seed)
    K = len(classes)
    ci = {c: j for j, c in enumerate(classes)}
    P = np.full((len(y), K), (1 - peak) / (K - 1))
    for i, c in enumerate(y):
        P[i, ci[c]] = peak
    P = np.clip(P + rng.normal(0, 0.02, P.shape), 1e-3, None)
    return P / P.sum(1, keepdims=True)


def test_conformal_coverage_guarantee_and_singletons():
    """Split-conformal must (a) hit ~1-alpha coverage on an exchangeable cal/test split and
    (b) mostly return singletons for a confident classifier."""
    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(0)
    classes = np.array(["A", "B", "C", "D"])
    y = rng.choice(classes, 1200)
    P = _peaked_proba(y, classes, peak=0.9)
    cal, te = slice(0, 800), slice(800, 1200)
    r = em.conformal_prediction_sets(P[te], classes, P[cal], y[cal], alpha=0.1, y_query=y[te])
    assert r["status"] == "ok"
    assert r["coverage"] >= 0.85                      # ~>= 1-alpha (finite-sample slack)
    assert r["summary"]["pct_singleton"] > 0.8        # confident classifier -> mostly singletons
    assert r["summary"]["mean_set_size"] < len(classes)   # not everything is in every set


def test_conformal_class_conditional_lifts_rare_type_coverage():
    """Marginal conformal under-covers a hard rare class; class-conditional restores it."""
    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(1)
    classes = np.array(["maj", "rare"])
    # majority is easy (peak 0.95); the rare class is hard (peak 0.55 -> often under-covered marginally)
    y = np.array(["maj"] * 1000 + ["rare"] * 120)
    P = np.zeros((len(y), 2))
    for i, c in enumerate(y):
        peak = 0.95 if c == "maj" else 0.55
        P[i, 0 if c == "maj" else 1] = peak
        P[i, 1 if c == "maj" else 0] = 1 - peak
    P = np.clip(P + rng.normal(0, 0.03, P.shape), 1e-3, None)
    P /= P.sum(1, keepdims=True)
    idx = rng.permutation(len(y))
    cal, te = idx[:700], idx[700:]
    rm = em.conformal_prediction_sets(P[te], classes, P[cal], y[cal], alpha=0.1, y_query=y[te])
    rc = em.conformal_prediction_sets(P[te], classes, P[cal], y[cal], alpha=0.1,
                                      class_conditional=True, y_query=y[te])
    # class-conditional coverage of the rare type is at least as good as marginal (usually higher)
    assert rc["per_type_coverage"]["rare"] >= rm["per_type_coverage"]["rare"]


def test_conformal_hierarchy_collapse():
    """An ambiguous set over two subtypes of the same lineage collapses to a single parent."""
    from spatial_anno_metrics import conformal as em

    classes = np.array(["CD4", "CD8", "Bcell"])
    hierarchy = {"CD4": "T", "CD8": "T", "Bcell": "B"}
    # cal moderately confident (peak 0.5) -> inclusion threshold ~0.5, so a 0.5/0.5 query cell is a
    # 2-set while a 0.9 cell stays a singleton.
    y_cal = np.array(["CD4", "CD8", "Bcell"] * 20)
    P_cal = _peaked_proba(y_cal, classes, peak=0.5)
    P_q = np.array([[0.5, 0.5, 0.0],         # ambiguous within the T lineage
                    [0.9, 0.05, 0.05]])       # confident CD4
    r = em.conformal_prediction_sets(P_q, classes, P_cal, y_cal, alpha=0.2, hierarchy=hierarchy)
    assert len(r["sets"][0]) >= 2                              # the first cell is ambiguous
    assert r["collapsed_sets"][0] == ["T"]                     # ...but resolves to ONE lineage
    assert r["pct_ambiguous_one_parent"] == 1.0


def test_conformal_empty_calibration_is_skipped_not_all_inclusive():
    """No calibration cell -> no threshold: a skip, not qhat = 1 (which put every class in every set)."""
    from spatial_anno_metrics import conformal as em

    classes = np.array(["A", "B"])
    P = np.array([[0.9, 0.1], [0.2, 0.8]])
    out = em.conformal_prediction_sets(P, classes, np.empty((0, 2)), np.array([], dtype=str))
    assert out["status"] == "skipped" and "calibration" in out["reason"]


# --------------------------------------------------------------------------- #
# calibration error (ECE / class-wise ECE), CovGap, clustered Mondrian (ROADMAP #24)
# --------------------------------------------------------------------------- #
def test_ece_hand_computed():
    """Top-label ECE on 4 cells, two sharing the (0.9, 1.0] bin: 0.5*|0.5-0.935| + 0.25*0.35 + 0.25*0.25."""
    from spatial_anno_metrics import conformal as em

    P = np.array([[0.95, 0.05], [0.92, 0.08], [0.65, 0.35], [0.25, 0.75]])
    y = np.array(["A", "B", "A", "B"])
    r = em.calibration_error(P, ["A", "B"], y, n_bins=10)
    assert r["status"] == "ok"
    assert r["ece"] == pytest.approx(0.3675)
    assert r["accuracy"] == pytest.approx(0.75)


def test_calibration_error_bin_edges_are_left_open_right_closed():
    """Bins are (lo, hi] (searchsorted side='left'): a 0.5 confidence sits in bin 0 of n_bins=2, not bin 1."""
    from spatial_anno_metrics import conformal as em

    # Cell 0: conf=0.5 (on the interior edge), hit=1; Cell 1: conf=0.9, hit=0.
    # Under (0, 0.5] and (0.5, 1.0]: bin 0 gap |1 - 0.5| = 0.5, bin 1 gap |0 - 0.9| = 0.9 -> ECE = 0.70.
    # Under [0, 0.5) and [0.5, 1.0] (side='right'): both land in bin 1 -> |0.5 - 0.7| = 0.20.
    P = np.array([[0.5, 0.5], [0.9, 0.1]])
    r = em.calibration_error(P, ["A", "B"], np.array(["A", "B"]), n_bins=2)
    assert r["ece"] == pytest.approx(0.70)


def test_classwise_ece_matches_sklearn_calibration_curve():
    """Class-wise ECE = mean over classes of the count-weighted |freq - mean p| per bin; sklearn's
    calibration_curve gives the per-bin values independently (positive control for the binning)."""
    from sklearn.calibration import calibration_curve

    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(3)
    classes = np.array(["A", "B", "C"])
    P = rng.dirichlet([1, 1, 1], 3000)
    y = np.array([rng.choice(classes, p=p ** 2 / (p ** 2).sum()) for p in P])     # miscalibrated on purpose
    r = em.calibration_error(P, classes, y, n_bins=15)
    want = []
    for k, c in enumerate(classes):
        frac, mean_p = calibration_curve(y == c, P[:, k], n_bins=15, strategy="uniform")
        n_b = np.histogram(P[:, k], bins=np.linspace(0, 1, 16))[0]
        n_b = n_b[n_b > 0]
        want.append(float(np.sum(n_b / len(y) * np.abs(frac - mean_p))))
    assert r["classwise_ece"] == pytest.approx(np.mean(want), abs=1e-12)
    assert r["per_class_ece"] == pytest.approx(dict(zip(classes, want)), abs=1e-12)


def test_ece_separates_calibrated_from_overconfident():
    """Labels drawn from p: ECE ~ 0. Same labels, probabilities sharpened (p^4): ECE large."""
    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(0)
    classes = np.array(["A", "B", "C", "D"])
    P = rng.dirichlet([1, 1, 1, 1], 20000)
    y = classes[(rng.random(len(P))[:, None] > P.cumsum(1)).sum(1)]
    sharp = P ** 4 / (P ** 4).sum(1, keepdims=True)
    good, bad = em.calibration_error(P, classes, y), em.calibration_error(sharp, classes, y)
    assert good["ece"] < 0.02 and good["classwise_ece"] < 0.02
    assert bad["ece"] > 0.1 and bad["classwise_ece"] > good["classwise_ece"] + 0.02


def test_calibration_error_refuses_bad_input():
    from spatial_anno_metrics import conformal as em

    with pytest.raises(ValueError, match="not in classes"):
        em.calibration_error(np.array([[0.6, 0.4]]), ["A", "B"], ["C"])
    with pytest.raises(ValueError, match="missing"):
        em.calibration_error(np.array([[0.6, 0.4]]), ["A", "B"], np.array([None], dtype=object))
    assert em.calibration_error(np.empty((0, 2)), ["A", "B"], np.array([], dtype=str))["status"] == "skipped"


def test_covgap_is_mean_absolute_per_type_coverage_gap():
    """Ding et al. 2023 CovGap = mean_y |coverage_y - (1 - alpha)|."""
    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(0)
    classes = np.array(["A", "B", "C", "D"])
    y = rng.choice(classes, 1200)
    P = _peaked_proba(y, classes, peak=0.7)
    r = em.conformal_prediction_sets(P[800:], classes, P[:800], y[:800], alpha=0.1, y_query=y[800:])
    want = np.mean([abs(v - 0.9) for v in r["per_type_coverage"].values()])
    assert r["covgap"] == pytest.approx(want)


def _two_difficulty_world(n_per_class, seed, K=40):
    """K classes; the first half easy (true-class p ~ Beta(8, 2)), the second half hard (Beta(2, 3))."""
    rng = np.random.default_rng(seed)
    classes = np.array([f"c{k:02d}" for k in range(K)])
    y = np.repeat(classes, n_per_class)
    hard = np.isin(y, classes[K // 2:])
    pt = np.where(hard, rng.beta(2, 3, len(y)), rng.beta(8, 2, len(y)))
    P = np.repeat(((1 - pt) / (K - 1))[:, None], K, axis=1)
    P[np.arange(len(y)), np.searchsorted(classes, y)] = pt
    return classes, y, P


def test_clustered_mondrian_lowers_covgap_and_finds_the_difficulty_groups():
    """Few calibration cells per class: marginal over-covers easy and under-covers hard classes; clustered
    Mondrian (Ding et al. 2023) pools similar classes and lowers CovGap."""
    from spatial_anno_metrics import conformal as em

    classes, y_cal, P_cal = _two_difficulty_world(30, seed=0)
    _, y_q, P_q = _two_difficulty_world(200, seed=1)
    kw = dict(alpha=0.1, y_query=y_q)
    rm = em.conformal_prediction_sets(P_q, classes, P_cal, y_cal, **kw)
    rk = em.conformal_prediction_sets(P_q, classes, P_cal, y_cal, class_conditional="clustered", **kw)
    assert rk["summary"]["class_conditional"] == "clustered"
    assert rk["covgap"] < rm["covgap"] - 0.03
    hard = [c for c in classes[20:] if rk["clusters"][c] >= 0]
    easy = [c for c in classes[:20] if rk["clusters"][c] >= 0]
    assert len(hard) >= 10 and len(easy) >= 10
    assert not ({rk["clusters"][c] for c in hard} & {rk["clusters"][c] for c in easy})   # never pooled together
    assert np.mean([rk["per_type_coverage"][c] for c in classes[20:]]) >= 0.85


def test_clustered_mondrian_rare_class_goes_to_the_null_cluster():
    """A class with too few calibration cells to embed falls back to the marginal threshold (cluster -1)."""
    from spatial_anno_metrics import conformal as em

    classes, y_cal, P_cal = _two_difficulty_world(30, seed=0, K=10)
    keep = (y_cal != "c09") | (np.cumsum(y_cal == "c09") <= 3)                # c09: 3 calibration cells
    r = em.conformal_prediction_sets(P_cal, classes, P_cal[keep], y_cal[keep], class_conditional="clustered")
    assert r["clusters"]["c09"] == -1
    with pytest.raises(ValueError, match="class_conditional"):
        em.conformal_prediction_sets(P_cal, classes, P_cal, y_cal, class_conditional="kmeans")


# --------------------------------------------------------------------------- #
# conformal novelty p-values (ROADMAP #20)
# --------------------------------------------------------------------------- #
def test_conformal_pvalues_and_bh_hand_and_scipy():
    """p_j = (1 + #{cal >= s_j}) / (n_cal + 1); BH matches scipy's false_discovery_control."""
    from scipy.stats import false_discovery_control

    from spatial_anno_metrics.conformal import _bh, _conformal_pvalues

    p = _conformal_pvalues(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, 2.0, 5.0]))
    assert p == pytest.approx([5 / 5, 4 / 5, 1 / 5])
    rng = np.random.default_rng(0)
    pv = np.concatenate([rng.uniform(size=200), rng.uniform(0, 1e-3, 20)])
    assert _bh(pv) == pytest.approx(false_discovery_control(pv, method="bh"))


@pytest.mark.parametrize("method", ["pca", "iforest"])
def test_conformal_novelty_flags_novel_and_controls_fdr(method):
    """Inliers from the reference distribution vs a shifted novel population: novel cells get small p-values,
    and the BH-flagged set keeps the inlier share near the FDR level; an all-inlier query flags (almost) none."""
    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(0)
    d = 30
    W = rng.normal(size=(5, d))                              # inliers live near a 5-dim subspace
    ref = rng.normal(size=(1000, 5)) @ W + 0.3 * rng.normal(size=(1000, d))
    inl = rng.normal(size=(500, 5)) @ W + 0.3 * rng.normal(size=(500, d))
    nov = rng.normal(size=(100, 5)) @ W + 0.3 * rng.normal(size=(100, d)) + 6.0 * rng.normal(size=(1, d))
    q = np.vstack([inl, nov])
    is_nov = np.r_[np.zeros(500, bool), np.ones(100, bool)]
    r = em.conformal_novelty(q, ref, method=method, fdr=0.1, seed=0)
    assert r["status"] == "ok" and r["summary"]["method"] == method
    assert np.median(r["pvalues"][is_nov]) < 0.01 < np.median(r["pvalues"][~is_nov])
    flagged = r["novel"]
    assert flagged[is_nov].mean() > 0.8
    assert (~is_nov[flagged]).mean() <= 0.15                      # false-discovery proportion
    null = em.conformal_novelty(inl, ref, method=method, fdr=0.1, seed=0)
    assert null["novel"].mean() <= 0.02


def test_conformal_novelty_input_checks():
    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="features"):
        em.conformal_novelty(rng.normal(size=(5, 4)), rng.normal(size=(50, 3)))
    with pytest.raises(ValueError, match="method"):
        em.conformal_novelty(rng.normal(size=(5, 3)), rng.normal(size=(50, 3)), method="lof")
    bad = rng.normal(size=(5, 3))
    bad[2, 1] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        em.conformal_novelty(bad, rng.normal(size=(50, 3)))
    assert em.conformal_novelty(rng.normal(size=(5, 3)), rng.normal(size=(2, 3)))["status"] == "skipped"


@pytest.mark.parametrize("method", ["pca", "iforest"])
def test_conformal_novelty_sparse_inputs_do_not_densify(monkeypatch, method):
    """Sparse CSR query and reference run without calling _dense, and PCA residuals match dense to 1e-10."""
    import scipy.sparse as sp

    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(7)
    ref = rng.poisson(0.5, size=(120, 40)).astype(float)
    q = rng.poisson(0.5, size=(30, 40)).astype(float)
    q[-5:] += 6.0
    dense_res = em.conformal_novelty(q, ref, method=method, n_components=5, seed=0)

    monkeypatch.setattr(em, "_dense", lambda *a, **k: (_ for _ in ()).throw(AssertionError("densified")))
    sparse_res = em.conformal_novelty(sp.csr_matrix(q), sp.csr_matrix(ref), method=method, n_components=5, seed=0)
    assert sparse_res["status"] == "ok"
    if method == "pca":
        np.testing.assert_allclose(sparse_res["score"], dense_res["score"], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(sparse_res["pvalues"], dense_res["pvalues"], rtol=0, atol=1e-12)


def test_conformal_parameter_and_input_validations():
    from spatial_anno_metrics import conformal as em

    P = np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.1, 0.9]])
    cls = ["A", "B"]
    y = np.array(["A", "B", "A", "B"])
    with pytest.raises(ValueError, match="alpha"):
        em.conformal_prediction_sets(P, cls, P, y, alpha=0.0)
    with pytest.raises(ValueError, match="not in classes"):
        em.conformal_prediction_sets(P, cls, P, np.array(["A", "C", "A", "B"]))
    with pytest.raises(ValueError, match="y_query"):
        em.conformal_prediction_sets(P, cls, P, y, y_query=np.array(["A"]))
    with pytest.raises(ValueError, match="n_bins"):
        em.calibration_error(P, cls, y, n_bins=0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        em.calibration_error(P * 2.0, cls, y)
    # Empty query to conformal_novelty returns 0-length arrays cleanly
    ref = np.random.default_rng(0).normal(size=(30, 4))
    empty_q = em.conformal_novelty(np.empty((0, 4)), ref)
    assert empty_q["status"] == "ok" and len(empty_q["pvalues"]) == 0 and empty_q["summary"]["n_novel"] == 0


def test_conformal_novelty_k_min_bh_and_ranking_diagnostics():
    import math

    from spatial_anno_metrics import conformal as em

    rng = np.random.default_rng(11)
    d = 20
    W = rng.normal(size=(4, d))
    ref = rng.normal(size=(400, 4)) @ W + 0.3 * rng.normal(size=(400, d))
    inl = rng.normal(size=(200, 4)) @ W + 0.3 * rng.normal(size=(200, d))
    nov = rng.normal(size=(40, 4)) @ W + 0.3 * rng.normal(size=(40, d)) + 4.0 * rng.normal(size=(1, d))
    q = np.vstack([inl, nov])
    y_nov = np.r_[np.zeros(200, bool), np.ones(40, bool)]

    r = em.conformal_novelty(q, ref, method="pca", fdr=0.1, seed=0, is_novel=y_nov)
    s = r["summary"]
    assert s["n_query"] == 240
    assert s["k_min_bh"] == math.ceil(240 / (0.1 * (s["n_calibration"] + 1)))
    assert s["ranking_auroc"] > 0.95
    assert s["ranking_auprc"] > 0.85

    with pytest.raises(ValueError, match="is_novel"):
        em.conformal_novelty(q, ref, is_novel=np.zeros(5, bool))


def test_multiclass_and_binary_brier_scores():
    """X-11/HEA-09: canonical multiclass Brier scale ([0,1] normalized vs [0,2] raw), explicit
    binary_top1_brier separation, and strict validation on None probs or misaligned classes."""
    import pandas as pd

    import spatial_anno_metrics as sam
    from spatial_anno_metrics import conformal as cm

    assert sam.multiclass_brier_score is cm.multiclass_brier_score
    assert sam.binary_top1_brier is cm.binary_top1_brier

    # 3-class maximally wrong prediction: raw = 2.0, normalized = 1.0
    P_wrong = np.array([[0.0, 1.0, 0.0]])
    y = np.array(["A"])
    cls = ["A", "B", "C"]
    assert cm.multiclass_brier_score(y, P_wrong, cls, normalize=False) == pytest.approx(2.0)
    assert cm.multiclass_brier_score(y, P_wrong, cls, normalize=True) == pytest.approx(1.0)

    # Binary K=2 normalized multiclass Brier matches binary_top1_brier when pred=argmax
    P_bin = np.array([[0.8, 0.2], [0.4, 0.6], [0.9, 0.1]])
    y_bin = np.array(["A", "A", "A"])
    pred_bin = np.array(["A", "B", "A"])
    conf_bin = np.array([0.8, 0.6, 0.9])
    assert cm.multiclass_brier_score(y_bin, P_bin, ["A", "B"], normalize=True) == pytest.approx(
        cm.binary_top1_brier(y_bin, pred_bin, conf_bin)
    )

    # DataFrame probs without explicit classes & integer y_true without explicit classes both work
    df_p = pd.DataFrame(P_bin, columns=["A", "B"])
    assert cm.multiclass_brier_score(y_bin, df_p) == pytest.approx(
        cm.multiclass_brier_score(np.array([0, 0, 0]), P_bin)
    )

    # probs=None raises loudly rather than falling back to binary top-1 Brier
    with pytest.raises(ValueError, match="probs must not be None"):
        cm.multiclass_brier_score(y, None, cls)
    # Misaligned classes (truth absent from classes or DataFrame column mismatch) raises cleanly
    with pytest.raises(ValueError, match="not in classes"):
        cm.multiclass_brier_score(np.array(["D"]), P_wrong, cls)
    with pytest.raises(ValueError, match="do not match classes"):
        cm.multiclass_brier_score(y_bin, df_p, classes=["B", "A"])
    with pytest.raises(ValueError, match="classes must be provided"):
        cm.multiclass_brier_score(y_bin, P_bin)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cm.binary_top1_brier(y_bin, pred_bin, np.array([0.8, np.nan, 0.9]))


def test_risk_coverage_aurc_n1_tie_invariance_and_nan_last():
    """X-12/HEA-10: n=1 returns float(error), tie blocks are strictly order-invariant, and NaNs rank last."""
    import spatial_anno_metrics as sam
    from spatial_anno_metrics import conformal as cm

    assert sam.risk_coverage_aurc is cm.risk_coverage_aurc

    # n=1 must return float(error): 1.0 when wrong, 0.0 when right (never 0.0 for all n=1)
    assert cm.risk_coverage_aurc(["A"], ["B"], [0.9]) == pytest.approx(1.0)
    assert cm.risk_coverage_aurc(["A"], ["A"], [0.9]) == pytest.approx(0.0)
    assert cm.risk_coverage_aurc(["A"], ["B"], [np.nan]) == pytest.approx(1.0)

    # Tie-order invariance: permuting errors within an equal-confidence tie block cannot change AURC
    y_t = np.array(["A", "A", "A", "A", "A"])
    y_p1 = np.array(["A", "B", "A", "A", "B"])
    y_p2 = np.array(["B", "A", "A", "B", "A"])
    conf_ties = np.array([0.9, 0.9, 0.9, 0.5, 0.5])
    a1 = cm.risk_coverage_aurc(y_t, y_p1, conf_ties)
    a2 = cm.risk_coverage_aurc(y_t, y_p2, conf_ties)
    # Block 1 (len 3, 1 error -> risk 1/3 at k=1,2,3); block 2 (len 2, 1 more error -> risk 2/5 at k=4,5)
    expected = (3 * (1 / 3) + 2 * (2 / 5)) / 5
    assert a1 == pytest.approx(expected)
    assert a2 == pytest.approx(expected)

    # NaN confidence ranks last (-inf): wrong call with NaN conf ranks after confident right calls
    y_t_nan = np.array(["A", "A", "A"])
    y_p_nan = np.array(["A", "B", "A"])
    aurc_nan = cm.risk_coverage_aurc(y_t_nan, y_p_nan, np.array([0.9, np.nan, 0.8]))
    # Sorted: 0.9 (ok, r=0), 0.8 (ok, r=0), NaN (err, r=1/3) -> mean = 1/9
    assert aurc_nan == pytest.approx(1 / 9)


def test_smooth_ece_properties_and_edge_cases():
    """smECE is exported, zero for calibrated predictions, maximal on complete error, and catches Kahneman miscalibration."""
    import spatial_anno_metrics as sam
    from spatial_anno_metrics import conformal as cm

    assert sam.smooth_ece is cm.smooth_ece

    # Perfect calibration at identical confidence & opposite extremes
    assert cm.smooth_ece(["A", "A"], ["A", "B"], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-6)
    assert cm.smooth_ece(["A", "B"], ["A", "C"], [1.0, 0.0]) == pytest.approx(0.0, abs=1e-6)

    # Complete overconfidence / complete underconfidence
    assert cm.smooth_ece(["A", "A", "A"], ["B", "B", "B"], [1.0, 1.0, 1.0]) == pytest.approx(1.0, abs=1e-5)
    assert cm.smooth_ece(["A", "A", "A"], ["A", "A", "A"], [0.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-5)

    # Kahneman-style systematic 0.6/0.4 inversion -> nonzero smECE (small fixed bw captures ~0.4; adaptive solves fixed point)
    y_t = np.array(["A"] * 100)
    y_p = np.array(["A"] * 50 + ["B"] * 50)
    conf = np.array([0.6] * 50 + [0.4] * 50)
    val = cm.smooth_ece(y_t, y_p, conf)
    assert 0.15 <= val <= 0.41
    # Uniformly overconfident case converges cleanly to |conf - acc| = 0.40
    assert cm.smooth_ece(y_t, y_p, np.full(100, 0.9)) == pytest.approx(0.4, abs=1e-4)
    # Small fixed bandwidth avoids smoothing away 0.4 vs 0.6 gap
    val_bw = cm.smooth_ece(y_t, y_p, conf, bandwidth=0.01)
    assert val_bw == pytest.approx(0.4, abs=0.02)
    with pytest.raises(ValueError, match="n_grid"):
        cm.smooth_ece(y_t, y_p, conf, n_grid=1)
    with pytest.raises(ValueError, match="bandwidth"):
        cm.smooth_ece(y_t, y_p, conf, bandwidth=0.0)


def test_signed_calibration_bias():
    """Signed calibration bias separates overconfidence (>0), underconfidence (<0), and calibrated (=0)."""
    import spatial_anno_metrics as sam
    from spatial_anno_metrics import conformal as cm

    assert sam.signed_calibration_bias is cm.signed_calibration_bias

    y_t = np.array(["A", "A", "A", "A"])
    y_p = np.array(["A", "A", "B", "B"])  # accuracy = 0.5
    assert cm.signed_calibration_bias(y_t, y_p, [0.9, 0.9, 0.9, 0.9]) == pytest.approx(0.4)
    assert cm.signed_calibration_bias(y_t, y_p, [0.2, 0.2, 0.2, 0.2]) == pytest.approx(-0.3)
    assert cm.signed_calibration_bias(y_t, y_p, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="0 distinct label"):
        cm.signed_calibration_bias([], [], [])


def test_top1_brier_skill_score_controls_and_collapse():
    """Top-1 BSS assigns +1.0 to calibrated oracle, <=0.0 to constant confidence, <0 to collapsed overconfidence, and NaN at degenerate acc."""
    import spatial_anno_metrics as sam
    from spatial_anno_metrics import conformal as cm

    assert sam.top1_brier_skill_score is cm.top1_brier_skill_score

    y_t = np.array(["A", "A", "B", "B"])
    y_p = np.array(["A", "B", "B", "A"])  # acc = 0.5, ref_bs = 0.25
    assert cm.top1_brier_skill_score(y_t, y_p, [1.0, 0.0, 1.0, 0.0]) == pytest.approx(1.0)
    assert cm.top1_brier_skill_score(y_t, y_p, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)
    assert cm.top1_brier_skill_score(y_t, y_p, [0.9, 0.9, 0.9, 0.9]) < 0.0
    # Maximally wrong at 50% accuracy -> BS=1.0, ref_bs=0.25 -> BSS = -3.0
    assert cm.top1_brier_skill_score(y_t, y_p, [0.0, 1.0, 0.0, 1.0]) == pytest.approx(-3.0)
    # Degenerate zero-accuracy collapse cannot game +1.0 with conf=0
    assert np.isnan(cm.top1_brier_skill_score(["A", "A"], ["B", "B"], [0.0, 0.0]))
    assert np.isnan(cm.top1_brier_skill_score(["A", "A"], ["A", "A"], [1.0, 1.0]))


def test_multiclass_brier_skill_score_controls_and_oracle():
    """Multiclass BSS assigns +1.0 to oracle, 0.0 to empirical marginal frequencies, <0 to overconfident wrong probs."""
    import spatial_anno_metrics as sam
    from spatial_anno_metrics import conformal as cm

    assert sam.multiclass_brier_skill_score is cm.multiclass_brier_skill_score

    cls = ["A", "B", "C"]
    y = np.array(["A", "B", "C", "A"])
    P_oracle = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    P_marginal = np.tile(np.array([0.5, 0.25, 0.25]), (4, 1))
    P_wrong = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    assert cm.multiclass_brier_skill_score(y, P_oracle, cls) == pytest.approx(1.0)
    assert cm.multiclass_brier_skill_score(y, P_marginal, cls) == pytest.approx(0.0)
    assert cm.multiclass_brier_skill_score(y, P_marginal, cls, normalize=False) == pytest.approx(0.0)
    assert cm.multiclass_brier_skill_score(y, P_wrong, cls) < 0.0
    # Degenerate single ground-truth class -> ref_bs=0 -> NaN
    assert np.isnan(cm.multiclass_brier_skill_score(["A", "A"], np.array([[1.0, 0.0], [1.0, 0.0]]), ["A", "B"]))


def test_ontology_fallback_conformal_closure_and_donor_overlap_warning():
    """CellBridge COF module on cl_tiny.obo: hits nominal coverage, enforces disjoint branches,
    applies ontology closure, and warns when donor_cal overlaps donor_query."""
    from pathlib import Path

    from spatial_anno_metrics import conformal as cm

    obo = str(Path(__file__).resolve().parent / "data" / "cl_tiny.obo")
    classes = ["T", "B", "Mono", "Macro"]
    onto_map = {"T": "CL:0000084", "B": "CL:0000236", "Mono": "CL:0000576", "Macro": "CL:0000235"}
    branch_map = {"T": "lymphoid", "B": "lymphoid", "Mono": "myeloid", "Macro": "myeloid"}

    y_cal = np.repeat(classes, 40)
    P_cal = _peaked_proba(y_cal, np.array(classes), peak=0.75, seed=1)
    y_q = np.repeat(classes, 50)
    P_q = _peaked_proba(y_q, np.array(classes), peak=0.75, seed=2)

    res = cm.ontology_fallback_conformal(
        P_q, classes, P_cal, y_cal, obo, onto_map, branch_map, alpha=0.1, y_query=y_q,
        donor_cal=["d1"] * len(y_cal), donor_query=["d2"] * len(y_q),
    )
    assert res["status"] == "ok"
    assert res["coverage"] >= 0.85
    assert res["donor_overlap_warning"] is False
    assert "covgap" in res and np.isfinite(res["summary"]["singleton_rate"])

    # Same-donor calibration triggers donor_overlap_warning
    res_ov = cm.ontology_fallback_conformal(
        P_q, classes, P_cal, y_cal, obo, onto_map, branch_map, alpha=0.1,
        donor_cal=["d1"] * len(y_cal), donor_query=["d1"] * len(y_q),
    )
    assert res_ov["donor_overlap_warning"] is True
    assert res_ov["overlapping_donors"] == ["d1"]

    # Non-disjoint / invalid branch assignment raises ValueError
    with pytest.raises(ValueError, match="branch_map"):
        cm.ontology_fallback_conformal(
            P_q, classes, P_cal, y_cal, obo, onto_map, {**branch_map, "T": ""}
        )


def test_cof_nested_scores_uncertain_sibling_vs_confident_cell():
    """CellBridge COF uses m(a_{k-1}) (step threshold entering a_k), not m(a_k).

    An uncertain sibling pair [0.45, 0.45, 0.05, 0.05] assigns a strictly smaller COF score to the
    runner-up sibling (0.45) than a confident prediction [0.90, 0.05, 0.03, 0.02] (0.90).
    Note: in cl_tiny.obo, macrophage (CL:0000235) has a second is_a parent via CL:0000145 ->
    leukocyte (CL:0000738), so leukocyte covers {T, B, Macro} before hematopoietic cell (CL:0000988)
    covers Mono.
    """
    from pathlib import Path

    from spatial_anno_metrics import conformal as cm
    from spatial_anno_metrics.ontology import _read_obo

    obo = str(Path(__file__).resolve().parent / "data" / "cl_tiny.obo")
    classes = ["T", "B", "Mono", "Macro"]
    onto_map = {"T": "CL:0000084", "B": "CL:0000236", "Mono": "CL:0000576", "Macro": "CL:0000235"}
    branch_map = {"T": "lymphoid", "B": "lymphoid", "Mono": "myeloid", "Macro": "myeloid"}

    cl_to_classes = {cl_id: [c] for c, cl_id in onto_map.items()}
    pruned_parents, desc_leaves = cm._cof_prune_dag(sorted(cl_to_classes), _read_obo(obo))

    s_conf = cm._cof_nested_scores(
        np.array([0.90, 0.05, 0.03, 0.02]), classes, onto_map, cl_to_classes, pruned_parents, desc_leaves
    )
    assert s_conf[0] == pytest.approx(0.0)
    assert s_conf[1] == pytest.approx(0.90)
    assert s_conf[3] == pytest.approx(0.95)  # Macro joins via CL:0000738 after lymphocyte (0.95)
    assert s_conf[2] == pytest.approx(0.97)  # Mono joins via CL:0000988 after leukocyte (0.97)

    s_amb = cm._cof_nested_scores(
        np.array([0.45, 0.45, 0.05, 0.05]), classes, onto_map, cl_to_classes, pruned_parents, desc_leaves
    )
    assert s_amb[0] == pytest.approx(0.0)
    assert s_amb[1] == pytest.approx(0.45)
    assert s_amb[1] < s_conf[1]
    assert s_amb[3] == pytest.approx(0.90)
    assert s_amb[2] == pytest.approx(0.95)

    # End-to-end COF: 40 lymphoid calibration cells with 4 sibling-confused errors (score 0.80)
    # and 36 correct predictions (score 0.0) gives rank=ceil(41*0.9)=37 -> qhat=0.80.
    # Confident query cell stays singleton ["T"]; uncertain sibling cell returns ["B", "T"].
    y_cal = np.repeat(classes, 20)
    P_cal = np.zeros((len(y_cal), len(classes)), dtype=np.float64)
    for idx, lbl in enumerate(y_cal):
        ci = classes.index(lbl)
        P_cal[idx] = 0.2 / 3.0
        P_cal[idx, ci] = 0.80
    # Inject 4 lymphoid sibling swaps (T predicted as B at 0.80, B predicted as T at 0.80)
    for idx in (0, 1, 20, 21):
        true_i = classes.index(y_cal[idx])
        sib_i = 1 - true_i
        P_cal[idx] = 0.05
        P_cal[idx, sib_i] = 0.80
        P_cal[idx, true_i] = 0.10
    P_q = np.array([
        [0.90, 0.05, 0.03, 0.02],
        [0.45, 0.45, 0.05, 0.05],
    ])
    res = cm.ontology_fallback_conformal(
        P_q, classes, P_cal, y_cal, obo, onto_map, branch_map, alpha=0.1
    )
    assert res["qhat_by_branch"]["lymphoid"] == pytest.approx(0.80)
    assert res["sets"][0] == ["T"]
    assert res["closed_nodes"][0] == "CL:0000084"
    assert res["sets"][1] == ["B", "T"]
    assert res["closed_nodes"][1] == "CL:0000542"


def test_ontology_fallback_conformal_parents_dag_in_memory():
    """parents_dag bypasses OBO parsing cleanly and reproduces identical closure behavior."""
    from spatial_anno_metrics import conformal as cm

    classes = ["T", "B", "Mono", "Macro"]
    parents_dag = {
        "cell": [],
        "Lymph": ["cell"],
        "Myel": ["cell"],
        "T": ["Lymph"],
        "B": ["Lymph"],
        "Mono": ["Myel"],
        "Macro": ["Myel"],
    }
    branch_map = {"T": "lymphoid", "B": "lymphoid", "Mono": "myeloid", "Macro": "myeloid"}
    y_cal = np.repeat(classes, 20)
    P_cal = np.full((len(y_cal), 4), 0.2 / 3.0)
    for idx, lbl in enumerate(y_cal):
        P_cal[idx, classes.index(lbl)] = 0.80
    for idx in (0, 1, 20, 21):
        ti = classes.index(y_cal[idx])
        P_cal[idx] = 0.05
        P_cal[idx, 1 - ti] = 0.80
        P_cal[idx, ti] = 0.10
    P_q = np.array([[0.90, 0.05, 0.03, 0.02], [0.45, 0.45, 0.05, 0.05]])
    res = cm.ontology_fallback_conformal(
        P_q, classes, P_cal, y_cal, parents_dag=parents_dag, branch_map=branch_map, alpha=0.1
    )
    assert res["status"] == "ok"
    assert res["sets"][0] == ["T"]
    assert res["sets"][1] == ["B", "T"]
    assert res["closed_nodes"][1] == "Lymph"
    with pytest.raises(ValueError, match="obo_path or parents_dag"):
        cm.ontology_fallback_conformal(P_q, classes, P_cal, y_cal, branch_map=branch_map)
