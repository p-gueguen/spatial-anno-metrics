"""Spatial denoising and spillover evaluation metrics.

Implements pure-CPU evaluation protocols from:
  * ``openproblems-bio/task_spatial_denoising`` (MIT): unbiased cross-split calibration slopes
    (``spatial_contrast_slope``, ``within_type_contrast_slope``), real-data boundary
    ``marker_leakage_rel`` paired with ``own_marker_retention_rel``, and background-aware MCV
    for negative-control probes/codewords.
  * ``imlong4real/SegBench`` (clean-room protocol): 3-view ``native`` / ``matched`` / ``heldout``
    selection-bias audit with cell retention reporting.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors

from ._validate import skip
from .thresholds import value as _thr

__all__ = [
    "cross_split_contrast_slopes",
    "boundary_marker_leakage",
    "background_aware_mcv",
    "three_view_selection_audit",
    "cellspa_coverage_adjusted_score",
]

_LOG_CAP = float(np.log(1000.0))


def _contrast_slope(P: np.ndarray, T: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted OLS slope ``beta = sum(w P T) / sum(w P^2)`` and capped distance ``|log(beta)|``."""
    w = weights[None, :]
    num = float(np.sum(w * P * T))
    den = float(np.sum(w * P * P))
    if den < 1e-12 or not np.isfinite(num) or not np.isfinite(den):
        return float("nan"), _LOG_CAP
    beta = num / den
    if not np.isfinite(beta) or beta <= 0.0:
        return float(beta), _LOG_CAP
    dist = float(min(abs(np.log(beta)), _LOG_CAP))
    return float(beta), dist


def cross_split_contrast_slopes(
    train_counts: np.ndarray,
    heldout_counts: np.ndarray,
    pred_counts: np.ndarray,
    xy: np.ndarray,
    *,
    cell_types: Sequence[Any] | None = None,
    k_spatial: int = _thr("denoising", "contrast_k_spatial"),
    k_within_pool: int = _thr("denoising", "contrast_k_within_pool"),
    top_n_genes: int = _thr("denoising", "contrast_top_n_genes"),
) -> dict[str, Any]:
    """Compute unbiased cross-split spatial and within-type contrast calibration slopes.

    Avoids variance-subtraction blowup because training and held-out binomial-split noise are
    independent. Lower ``*_distance`` (``|log(beta)|``, ideal ``beta = 1.0``, ``distance = 0.0``)
    indicates better preservation of contrast amplitude.
    """
    Tr = np.asarray(train_counts, dtype=np.float64)
    Ho = np.asarray(heldout_counts, dtype=np.float64)
    Pr = np.asarray(pred_counts, dtype=np.float64)
    coords = np.asarray(xy, dtype=np.float64)
    if Tr.ndim != 2 or Ho.shape != Tr.shape or Pr.shape != Tr.shape or coords.shape[0] != Tr.shape[0]:
        raise ValueError("train_counts, heldout_counts, pred_counts must be matching 2D arrays aligned to xy")
    n_obs, n_genes = Tr.shape
    if n_obs < 4 or n_genes < 1:
        return skip("need >= 4 cells and >= 1 gene for cross_split_contrast_slopes")
    if not (np.all(np.isfinite(Tr)) and np.all(np.isfinite(Ho)) and np.all(np.isfinite(Pr))):
        raise ValueError("count matrices must be finite")

    tr_tot = np.maximum(np.sum(Tr, axis=1, keepdims=True), 1e-12)
    ho_tot = np.maximum(np.sum(Ho, axis=1, keepdims=True), 1e-12)
    pr_tot = np.maximum(np.sum(Pr, axis=1, keepdims=True), 1e-12)
    mean_tr_depth = float(np.mean(tr_tot))

    tr_norm = Tr * (mean_tr_depth / tr_tot)
    ho_norm = Ho * (mean_tr_depth / ho_tot)
    pr_norm = Pr * (mean_tr_depth / pr_tot)

    gene_means = np.mean(tr_norm, axis=0)
    keep_genes = np.flatnonzero(gene_means > 1e-9)
    if keep_genes.size == 0:
        return skip("all genes have zero training mean")
    if keep_genes.size > int(top_n_genes):
        order = np.argsort(-gene_means[keep_genes], kind="stable")[: int(top_n_genes)]
        keep_genes = np.sort(keep_genes[order])
    w = 1.0 / gene_means[keep_genes]
    Pr_g = pr_norm[:, keep_genes]
    Ho_g = ho_norm[:, keep_genes]

    # Spatial contrast: cell - mean(k_spatial nearest neighbors)
    ks = min(max(1, int(k_spatial)) + 1, n_obs)
    kp = min(max(ks, int(k_within_pool) + 1), n_obs)
    nn_all = NearestNeighbors(n_neighbors=kp).fit(coords[:, :2]).kneighbors(
        coords[:, :2], return_distance=False
    )[:, 1:]
    nn_s = nn_all[:, : ks - 1]
    P_sp = Pr_g - np.mean(Pr_g[nn_s], axis=1)
    T_sp = Ho_g - np.mean(Ho_g[nn_s], axis=1)
    sp_beta, sp_dist = _contrast_slope(P_sp, T_sp, w)

    wt_beta, wt_dist = float("nan"), float("nan")
    n_wt_cells = 0
    if cell_types is not None:
        ct = np.asarray(cell_types).astype(str)
        if ct.size != n_obs:
            raise ValueError("cell_types length must match n_obs")
        same_mask = ct[nn_all] == ct[:, None]
        rows_wt, P_wt_list, T_wt_list = [], [], []
        for i in range(n_obs):
            same_nb = nn_all[i, same_mask[i]]
            if same_nb.size == 0:
                continue
            use_nb = same_nb[: ks - 1]
            rows_wt.append(i)
            P_wt_list.append(Pr_g[i] - np.mean(Pr_g[use_nb], axis=0))
            T_wt_list.append(Ho_g[i] - np.mean(Ho_g[use_nb], axis=0))
        n_wt_cells = len(rows_wt)
        if n_wt_cells >= 3:
            wt_beta, wt_dist = _contrast_slope(np.vstack(P_wt_list), np.vstack(T_wt_list), w)

    return {
        "status": "ok",
        "spatial_contrast_slope": sp_beta,
        "spatial_contrast_distance": sp_dist,
        "within_type_contrast_slope": wt_beta,
        "within_type_contrast_distance": wt_dist,
        "n_genes_used": int(keep_genes.size),
        "n_within_type_cells": int(n_wt_cells),
    }


def boundary_marker_leakage(
    train_counts: np.ndarray,
    pred_counts: np.ndarray,
    xy: np.ndarray,
    cell_types: Sequence[Any],
    *,
    k: int = _thr("denoising", "boundary_k"),
    min_cells: int = _thr("denoising", "marker_min_cells"),
    min_det: float = _thr("denoising", "marker_min_det"),
    fold_enrichment: float = _thr("denoising", "marker_fold_enrichment"),
) -> dict[str, Any]:
    """Compute real-data boundary ``marker_leakage_rel`` paired with ``own_marker_retention_rel``.

    Operates on real unsimulated slides without ``true_mu``: must always be read jointly so
    wiping expression cannot game ``marker_leakage_rel`` (higher = more foreign marker removed).
    """
    Tr = np.asarray(train_counts, dtype=np.float64)
    Pr = np.asarray(pred_counts, dtype=np.float64)
    coords = np.asarray(xy, dtype=np.float64)
    ct = np.asarray(cell_types).astype(str)
    if Tr.ndim != 2 or Pr.shape != Tr.shape or coords.shape[0] != Tr.shape[0] or ct.size != Tr.shape[0]:
        raise ValueError("train_counts, pred_counts, xy, and cell_types must align")
    n_obs, n_genes = Tr.shape
    if n_obs < 4 or n_genes < 2:
        return skip("need >= 4 cells and >= 2 genes for boundary_marker_leakage")

    uniq_ct, cnts = np.unique(ct, return_counts=True)
    valid_types = [t for t, c in zip(uniq_ct, cnts) if int(c) >= int(min_cells)]
    if len(valid_types) < 2:
        return skip("need >= 2 cell types with >= min_cells for boundary_marker_leakage")

    # Identify markers per type from training counts (detected >= min_det, >= fold_enrichment x max other)
    type_means = {t: np.mean(Tr[ct == t], axis=0) for t in valid_types}
    type_det = {t: np.mean(Tr[ct == t] > 0, axis=0) for t in valid_types}
    markers: dict[str, np.ndarray] = {}
    for t in valid_types:
        others = [o for o in valid_types if o != t]
        max_other = np.max(np.vstack([type_means[o] for o in others]), axis=0)
        sel = (type_det[t] >= float(min_det)) & (type_means[t] >= float(fold_enrichment) * np.maximum(max_other, 1e-12))
        if np.any(sel):
            markers[t] = np.flatnonzero(sel)
    if len(markers) < 2:
        return skip("fewer than 2 cell types have enriched markers meeting thresholds")

    kk = min(max(1, int(k)) + 1, n_obs)
    nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(
        coords[:, :2], return_distance=False
    )[:, 1:]
    is_boundary = np.any(ct[nn_idx] != ct[:, None], axis=1)

    tr_lib = np.maximum(np.sum(Tr, axis=1), 1e-12)
    pr_lib = np.maximum(np.sum(Pr, axis=1), 1e-12)

    leak_scores, ret_scores = [], []
    n_bcells = 0
    for t, own_idx in markers.items():
        foreign_idx = np.sort(np.unique(np.concatenate([v for o, v in markers.items() if o != t])))
        foreign_idx = np.setdiff1d(foreign_idx, own_idx)
        if foreign_idx.size == 0:
            continue
        m_cells = np.flatnonzero(is_boundary & (ct == t))
        if m_cells.size == 0:
            continue
        n_bcells += int(m_cells.size)
        fs_tr = float(np.mean(np.sum(Tr[m_cells][:, foreign_idx], axis=1) / tr_lib[m_cells]))
        fs_pr = float(np.mean(np.sum(Pr[m_cells][:, foreign_idx], axis=1) / pr_lib[m_cells]))
        oa_tr = float(np.mean(np.sum(Tr[m_cells][:, own_idx], axis=1)))
        oa_pr = float(np.mean(np.sum(Pr[m_cells][:, own_idx], axis=1)))
        if fs_tr > 1e-12:
            leak_scores.append(1.0 - fs_pr / fs_tr)
        if oa_tr > 1e-12:
            ret_scores.append(oa_pr / oa_tr - 1.0)

    if not leak_scores or not ret_scores:
        return skip("insufficient boundary cells with non-zero marker counts")

    leak_rel = float(np.mean(leak_scores))
    ret_rel = float(np.mean(ret_scores))
    return {
        "status": "ok",
        "marker_leakage_rel": leak_rel,
        "own_marker_retention_rel": ret_rel,
        "anti_wipe_pass": bool(ret_rel >= -0.25),
        "n_boundary_cells": int(n_bcells),
        "n_types_scored": int(len(leak_scores)),
    }


def background_aware_mcv(
    heldout_counts: np.ndarray,
    pred_counts: np.ndarray,
    bg_expected_per_gene: np.ndarray,
    *,
    xy: np.ndarray | None = None,
    heldout_frac: float = 0.1,
    k_knn: int = _thr("denoising", "mcv_bg_knn"),
) -> dict[str, Any]:
    """Compute background-aware Poisson deviance MCV and optional k-NN pooled variant.

    Adds ``heldout_frac * bg_expected_per_gene`` to the rescaled prediction inside Poisson loss so
    retaining negative-control background is double-counted and penalized.
    """
    Y = np.asarray(heldout_counts, dtype=np.float64)
    Yh = np.asarray(pred_counts, dtype=np.float64)
    bg = np.asarray(bg_expected_per_gene, dtype=np.float64).ravel()
    if Y.ndim != 2 or Yh.shape != Y.shape or bg.size != Y.shape[0]:
        raise ValueError("heldout_counts/pred_counts must match (n_cells, n_genes) and bg must have length n_cells")
    if Y.shape[0] == 0 or Y.shape[1] == 0:
        return skip("empty count matrix for background_aware_mcv")
    if not (0.0 < float(heldout_frac) < 1.0):
        raise ValueError("heldout_frac must be in (0, 1)")

    rate = np.maximum(Yh, 0.0) + float(heldout_frac) * np.maximum(bg, 0.0)[:, None]
    loss = rate - Y * np.log(rate + 1e-6)
    mcv_bg = float(np.mean(loss))

    mcv_knn = float("nan")
    if xy is not None:
        coords = np.asarray(xy, dtype=np.float64)
        if coords.shape[0] != Y.shape[0]:
            raise ValueError("xy rows must match n_cells")
        if Y.shape[0] >= 2:
            kk = min(max(1, int(k_knn)) + 1, Y.shape[0])
            nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(
                coords[:, :2], return_distance=False
            )
            Y_pool = np.mean(Y[nn_idx], axis=1)
            r_pool = np.mean(rate[nn_idx], axis=1)
            mcv_knn = float(np.mean(r_pool - Y_pool * np.log(r_pool + 1e-6)))

    return {
        "status": "ok",
        "mcv_background": mcv_bg,
        "mcv_background_knn": mcv_knn,
        "mean_bg_per_gene_per_cell": float(np.mean(bg)),
    }


def three_view_selection_audit(
    vendor_cell_ids: Sequence[Any],
    method_cell_ids: Mapping[str, Sequence[Any]],
    method_cell_scores: Mapping[str, Sequence[float]],
    *,
    heldout_scores: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute ``SegBench``-style 3-view selection-bias audit (native, matched, held-out, retention)."""
    vendor = [str(c) for c in vendor_cell_ids]
    vendor_set = set(vendor)
    if not vendor_set or not method_cell_ids:
        return skip("empty vendor_cell_ids or method_cell_ids for three_view_selection_audit")

    methods = sorted(method_cell_ids.keys())
    maps: dict[str, dict[str, float]] = {}
    matched_ids: set[str] | None = None
    for m in methods:
        cids = [str(c) for c in method_cell_ids[m]]
        scs = np.asarray(method_cell_scores[m], dtype=np.float64)
        if len(cids) != scs.size:
            raise ValueError(f"method {m!r}: cell_ids ({len(cids)}) and scores ({scs.size}) mismatch")
        mp = {c: float(s) for c, s in zip(cids, scs) if c in vendor_set and np.isfinite(s)}
        maps[m] = mp
        matched_ids = set(mp.keys()) if matched_ids is None else (matched_ids & set(mp.keys()))

    matched_list = sorted(matched_ids or set())
    n_vendor = len(vendor_set)
    per_method: dict[str, dict[str, Any]] = {}
    for m in methods:
        mp = maps[m]
        native_mean = float(np.mean(list(mp.values()))) if mp else float("nan")
        matched_mean = float(np.mean([mp[c] for c in matched_list])) if matched_list else float("nan")
        retention = float(len(mp) / n_vendor)
        ho_val = float(heldout_scores[m]) if (heldout_scores is not None and m in heldout_scores) else float("nan")
        delta = (
            float(native_mean - matched_mean)
            if np.isfinite(native_mean) and np.isfinite(matched_mean)
            else float("nan")
        )
        per_method[m] = {
            "native_mean": native_mean,
            "matched_mean": matched_mean,
            "heldout_score": ho_val,
            "cell_retention_frac": retention,
            "n_retained": int(len(mp)),
            "selection_bias_delta": delta,
        }

    return {
        "status": "ok",
        "n_vendor_cells": int(n_vendor),
        "n_matched_cells": int(len(matched_list)),
        "per_method": per_method,
    }


def cellspa_coverage_adjusted_score(
    overall_mean: float,
    tx_per_cell: Sequence[float],
    genes_per_cell: Sequence[float],
    n_ref_cells: int,
    *,
    min_tx: float = _thr("denoising", "cellspa_min_tx"),
    max_tx: float = _thr("denoising", "cellspa_max_tx"),
    min_genes: int = _thr("denoising", "cellspa_min_genes"),
    region_labels: Sequence[Any] | None = None,
    region_entropies: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute ``CellSPA`` coverage-adjusted segmentation quality score and optional ``M16`` correlation.

    Follows Martínez-de-Morentin et al. (2026, *Nature Methods*): multiplies ``overall_mean`` by
    ``N_HQ_seg_cells / N_ref_cells`` where HQ cells satisfy
    ``min_tx <= tx_per_cell <= max_tx`` and ``genes_per_cell > min_genes``. Optionally computes
    ``M16`` (Pearson *r* between per-region Shannon entropy and transcript CV across >= 3 regions).
    """
    tx = np.asarray(tx_per_cell, dtype=np.float64).ravel()
    ng = np.asarray(genes_per_cell, dtype=np.float64).ravel()
    if tx.size != ng.size:
        raise ValueError("tx_per_cell and genes_per_cell must have equal length")
    if int(n_ref_cells) <= 0:
        raise ValueError(f"n_ref_cells must be positive, got {n_ref_cells}")
    if not np.isfinite(overall_mean):
        return skip("overall_mean must be finite for cellspa_coverage_adjusted_score")

    hq = np.isfinite(tx) & np.isfinite(ng) & (tx >= float(min_tx)) & (tx <= float(max_tx)) & (ng > int(min_genes))
    n_hq = int(np.sum(hq))
    cov_mult = float(n_hq / int(n_ref_cells))
    overall_adj = float(float(overall_mean) * cov_mult)

    m16_corr = float("nan")
    n_regions = 0
    if region_labels is not None:
        reg = np.asarray(region_labels).astype(str)
        if reg.size != tx.size:
            raise ValueError("region_labels length must match tx_per_cell")
        uniq_r = sorted(np.unique(reg))
        n_regions = len(uniq_r)
        if n_regions >= 3:
            cvs: list[float] = []
            ents: list[float] = []
            use_ext_ent = region_entropies is not None
            if use_ext_ent and len(region_entropies) != n_regions:
                raise ValueError("region_entropies length must match number of unique region_labels")
            for idx, r in enumerate(uniq_r):
                rm = (reg == r) & np.isfinite(tx) & (tx >= 0.0)
                if int(np.sum(rm)) < 2:
                    continue
                vals = tx[rm]
                mu = float(np.mean(vals))
                if mu <= 1e-12:
                    continue
                cvs.append(float(np.std(vals, ddof=1) / mu))
                if use_ext_ent:
                    ents.append(float(region_entropies[idx]))
                else:
                    s = float(np.sum(vals))
                    p = vals / s if s > 0 else np.full(vals.size, 1.0 / vals.size)
                    p_pos = p[p > 0]
                    ents.append(float(-np.sum(p_pos * np.log(p_pos))))
            if len(cvs) >= 3 and np.std(cvs) > 1e-12 and np.std(ents) > 1e-12:
                r_val = float(pearsonr(ents, cvs).statistic)
                m16_corr = r_val if np.isfinite(r_val) else float("nan")

    return {
        "status": "ok",
        "overall_mean": float(overall_mean),
        "n_seg_cells": int(tx.size),
        "n_hq_seg_cells": n_hq,
        "n_ref_cells": int(n_ref_cells),
        "coverage_multiplier": cov_mult,
        "overall_adjusted": overall_adj,
        "m16_entropy_tx_cv_corr": m16_corr,
        "n_regions": int(n_regions),
    }
