"""Spatial statistics, neighbor preference, pseudoreplication, ctSVG, anti-copy, and geometry metrics.

Implements clean-room / MIT-equivalent modules from:
  * ``COZIpy`` / ``coziR`` (MIT, Schiller et al. 2026): conditional z-score ``COZI`` + ``CCR``.
  * ``GBM-EV-spatial-pseudoreplication`` (clean-room): residual Moran's I empirical T1E calibration.
  * Li et al. (2025): ctSVG Early Precision (``EP``), ``p_adj = 1`` filtered-pair penalty, FDP/KS.
  * ``BEASTsim`` (clean-room): grid-transformed Global/Local/Average anti-replication similarity.
  * ``openproblems-bio/task_spatial_perturbation`` (MIT): 200 um buffered spatial holdout, tile A/B
    Spearman-Brown reliability-gated ``pearson_delta``, exact energy distance, HMAC witness guard.
  * VIB 9-platform benchmark (Mortier et al. 2026): Voronoi ``local_sampling_diameter_p95``,
    coverage radii, and signed-distance Silverman KDE boundary displacement.
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import Voronoi
from scipy.stats import gaussian_kde, kstest, pearsonr
from sklearn.neighbors import NearestNeighbors

from ._validate import skip
from .thresholds import value as _thr

__all__ = [
    "conditional_neighbor_preference_cozi",
    "residual_moran_pseudoreplication_gate",
    "ctsvg_evaluation",
    "spatial_grid_antireplication",
    "buffered_spatial_holdout_split",
    "reliability_gated_pearson_delta",
    "energy_distance",
    "compute_witness_hmac",
    "verify_witness_hmac",
    "sampling_geometry_metrics",
    "aggreg_mass_prior_diagnostic",
]

# Calibrated empirical T1E lookup table from residual Moran's I (alpha=0.05, hierarchical null B=100)
_MORAN_LUT = np.array([0.002, 0.349, 0.535, 0.617, 0.781], dtype=np.float64)
_SPOT_T1E_LUT = np.array([0.02, 0.23, 0.42, 0.48, 0.61], dtype=np.float64)
_MIXED_T1E_LUT = np.array([0.03, 0.26, 0.47, 0.55, 0.66], dtype=np.float64)
_AGG_SIGN_T1E_LUT = np.array([0.01, 0.02, 0.01, 0.02, 0.02], dtype=np.float64)


def _adj_matrix(xy: np.ndarray, k: int | None, radius: float | None) -> np.ndarray:
    n = xy.shape[0]
    A = np.zeros((n, n), dtype=bool)
    if radius is not None:
        nbrs = NearestNeighbors(radius=float(radius)).fit(xy[:, :2]).radius_neighbors(
            xy[:, :2], return_distance=False
        )
        for i, js in enumerate(nbrs):
            A[i, js] = True
    else:
        kk = min(max(1, int(k or 10)) + 1, n)
        nn = NearestNeighbors(n_neighbors=kk).fit(xy[:, :2]).kneighbors(xy[:, :2], return_distance=False)[:, 1:]
        rows = np.repeat(np.arange(n), nn.shape[1])
        A[rows, nn.ravel()] = True
    np.fill_diagonal(A, False)
    return A


def _cozi_o_and_ccr(A_int: np.ndarray, inv: np.ndarray, n_types: int) -> tuple[np.ndarray, np.ndarray]:
    # Indicator matrix H: (n_cells, n_types)
    n_cells = inv.size
    H = np.zeros((n_cells, n_types), dtype=np.float64)
    H[np.arange(n_cells), inv] = 1.0
    # Neighbor counts per cell to each target type: (n_cells, n_types)
    nb_cnt = A_int @ H
    N_mat = H.T @ nb_cnt
    M_mat = H.T @ (nb_cnt > 0).astype(np.float64)
    sizes = np.maximum(np.sum(H, axis=0), 1.0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        O_mat = np.where(M_mat > 0, N_mat / np.where(M_mat > 0, M_mat, 1.0), np.nan)
    ccr_mat = M_mat / sizes
    return O_mat, ccr_mat


def conditional_neighbor_preference_cozi(
    xy: np.ndarray,
    cell_types: Sequence[Any],
    *,
    k: int = _thr("spatial_stats", "cozi_k"),
    radius: float | None = None,
    n_perm: int = _thr("spatial_stats", "cozi_n_perm"),
    normalize_sqrt_n: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute directional ``COZI`` conditional z-scores and ``CCR`` (Schiller et al. 2026, MIT).

    Guards ``M = 0`` and ``sigma_perm < 1e-12`` with ``NaN``. Always interpret ``cozi`` alongside
    ``ccr`` (share of type-``i`` cells having >= 1 type-``j`` neighbor).
    """
    coords = np.asarray(xy, dtype=np.float64)
    ct = np.asarray(cell_types).astype(str)
    if coords.shape[0] != ct.size or ct.size < 4:
        return skip("need >= 4 aligned cells for conditional_neighbor_preference_cozi")
    uniq, inv = np.unique(ct, return_inverse=True)
    n_t = int(uniq.size)
    if n_t < 2:
        return skip("need >= 2 cell types for conditional_neighbor_preference_cozi")
    A_int = _adj_matrix(coords, k=k, radius=radius).astype(np.float64)
    O_obs, ccr_obs = _cozi_o_and_ccr(A_int, inv, n_t)

    rng = np.random.default_rng(seed)
    n_p = max(10, int(n_perm))
    perm_stack = np.empty((n_p, n_t, n_t), dtype=np.float64)
    for pi in range(n_p):
        p_inv = rng.permutation(inv)
        perm_stack[pi], _ = _cozi_o_and_ccr(A_int, p_inv, n_t)

    with np.errstate(all="ignore"):
        mu = np.nanmean(perm_stack, axis=0)
        sd = np.nanstd(perm_stack, axis=0, ddof=1)
        valid = np.isfinite(O_obs) & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-12)
        cozi = np.where(valid, (O_obs - mu) / np.where(valid, sd, 1.0), np.nan)
    if normalize_sqrt_n:
        cozi = cozi / float(np.sqrt(ct.size))

    return {
        "status": "ok",
        "cozi": pd.DataFrame(cozi, index=uniq, columns=uniq),
        "ccr": pd.DataFrame(ccr_obs, index=uniq, columns=uniq),
        "observed_mean_neighbors": pd.DataFrame(O_obs, index=uniq, columns=uniq),
        "n_perm": int(n_p),
        "normalize_sqrt_n": bool(normalize_sqrt_n),
    }


def _morans_i_rowstd(vals: np.ndarray, coords: np.ndarray, k: int) -> float:
    n = vals.size
    if n < 4 or float(np.std(vals)) < 1e-12:
        return float("nan")
    kk = min(max(1, int(k)) + 1, n)
    nn = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(coords[:, :2], return_distance=False)[:, 1:]
    z = vals - float(np.mean(vals))
    denom = float(np.dot(z, z))
    if denom < 1e-12:
        return float("nan")
    nb_mean = np.mean(z[nn], axis=1)
    # For row-standardized W, sum(W) == n, so I = (z^T W z) / (z^T z)
    return float(np.dot(z, nb_mean) / denom)


def residual_moran_pseudoreplication_gate(
    values: np.ndarray,
    xy: np.ndarray,
    tumour_ids: Sequence[Any],
    compartment_ids: Sequence[Any],
    *,
    k: int = _thr("spatial_stats", "residual_moran_k"),
) -> dict[str, Any]:
    """Compute within-(tumour x compartment) residual Moran's I and empirical T1E calibration."""
    v = np.asarray(values, dtype=np.float64).ravel()
    coords = np.asarray(xy, dtype=np.float64)
    tum = np.asarray(tumour_ids).astype(str)
    comp = np.asarray(compartment_ids).astype(str)
    if v.size < 4 or coords.shape[0] != v.size or tum.size != v.size or comp.size != v.size:
        return skip("need >= 4 aligned entries for residual_moran_pseudoreplication_gate")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")

    # Subtract stratum mean strictly inside each (tumour, compartment) pair
    resid = v.copy()
    for t in np.unique(tum):
        for c in np.unique(comp):
            m = (tum == t) & (comp == c)
            if np.any(m):
                resid[m] = v[m] - float(np.mean(v[m]))

    per_tumour: dict[str, float] = {}
    for t in np.unique(tum):
        m = tum == t
        mi = _morans_i_rowstd(resid[m], coords[m], k=k)
        if np.isfinite(mi):
            per_tumour[str(t)] = mi
    if not per_tumour:
        return skip("no tumour strata had finite residual Moran's I")

    med_m = float(np.median(list(per_tumour.values())))
    m_clip = float(np.clip(med_m, _MORAN_LUT[0], _MORAN_LUT[-1]))
    spot_t1e = float(np.interp(m_clip, _MORAN_LUT, _SPOT_T1E_LUT))
    mixed_t1e = float(np.interp(m_clip, _MORAN_LUT, _MIXED_T1E_LUT))
    agg_t1e = float(np.interp(m_clip, _MORAN_LUT, _AGG_SIGN_T1E_LUT))

    return {
        "status": "ok",
        "median_residual_moran": med_m,
        "per_tumour_moran": per_tumour,
        "estimated_spot_t1e": spot_t1e,
        "estimated_mixedlm_t1e": mixed_t1e,
        "estimated_agg_sign_t1e": agg_t1e,
        "pseudoreplication_risk": bool(med_m >= 0.15),
    }


def ctsvg_evaluation(
    p_adj: Sequence[float],
    is_true_ctsvg: Sequence[bool],
    *,
    p_raw: Sequence[float] | None = None,
    tested_mask: Sequence[bool] | None = None,
    fdr: float = _thr("spatial_stats", "ctsvg_fdr"),
) -> dict[str, Any]:
    """Compute Li et al. (2025) ctSVG metrics with mandatory ``p_adj = 1`` filtered-pair penalty."""
    from sklearn.metrics import average_precision_score

    pa = np.asarray(p_adj, dtype=np.float64).ravel()
    yt = np.asarray(is_true_ctsvg, dtype=bool).ravel()
    if pa.size == 0 or yt.size != pa.size:
        return skip("empty or misaligned arrays for ctsvg_evaluation")
    tm = np.ones(pa.size, dtype=bool) if tested_mask is None else np.asarray(tested_mask, dtype=bool).ravel()
    if tm.size != pa.size:
        raise ValueError("tested_mask length must match p_adj")

    # Impute p_adj = 1.0 for pre-filtered pairs so aggressive filtering cannot inflate precision
    pa_imp = np.where(tm & np.isfinite(pa), np.clip(pa, 0.0, 1.0), 1.0)
    n_true = int(np.sum(yt))
    if n_true == 0:
        return skip("no positive ground-truth ctSVGs present")

    order = np.argsort(pa_imp, kind="mergesort")
    ep = float(np.sum(yt[order[:n_true]]) / n_true)
    scores = -np.log(np.clip(pa_imp, 1e-300, 1.0))
    auprc = float(average_precision_score(yt.astype(int), scores)) if np.any(~yt) else 1.0

    called = pa_imp <= float(fdr)
    n_called = int(np.sum(called))
    tp = int(np.sum(called & yt))
    fp = int(np.sum(called & (~yt)))
    fdp = float(fp / n_called) if n_called > 0 else 0.0
    power = float(tp / n_true)

    ks_dist = float("nan")
    t1e = float("nan")
    if p_raw is not None:
        pr = np.asarray(p_raw, dtype=np.float64).ravel()
        if pr.size != pa.size:
            raise ValueError("p_raw length must match p_adj")
        pr_imp = np.where(tm & np.isfinite(pr), np.clip(pr, 0.0, 1.0), 1.0)
        tested_null = pr_imp[tm & (~yt)]
        if tested_null.size >= 5:
            ks_dist = float(kstest(tested_null, "uniform").statistic)
        all_null = pr_imp[~yt]
        if all_null.size > 0:
            t1e = float(np.mean(all_null < 0.05))

    return {
        "status": "ok",
        "early_precision": ep,
        "auprc": auprc,
        "fdp": fdp,
        "power": power,
        "ks_distance": ks_dist,
        "type1_error_all_null": t1e,
        "n_filtered": int(np.sum(~tm)),
        "filtered_true_ctsvg_frac": float(np.sum((~tm) & yt) / n_true),
    }


def _grid_region_vectors(xy: np.ndarray, feat: np.ndarray, n_grid: int, clip_q: float) -> np.ndarray:
    x = xy[:, 0]
    y = xy[:, 1]
    x_lo, x_hi = np.quantile(x, [clip_q, 1.0 - clip_q])
    y_lo, y_hi = np.quantile(y, [clip_q, 1.0 - clip_q])
    xn = np.clip((x - x_lo) / max(float(x_hi - x_lo), 1e-12), 0.0, 1.0 - 1e-12)
    yn = np.clip((y - y_lo) / max(float(y_hi - y_lo), 1e-12), 0.0, 1.0 - 1e-12)
    gx = np.floor(xn * n_grid).astype(np.int64)
    gy = np.floor(yn * n_grid).astype(np.int64)
    grid = np.zeros((n_grid * n_grid, feat.shape[1]), dtype=np.float64)
    cnts = np.zeros(n_grid * n_grid, dtype=np.float64)
    bins = gx * n_grid + gy
    np.add.at(grid, bins, feat)
    np.add.at(cnts, bins, 1.0)
    nz = cnts > 0
    grid[nz] /= cnts[nz, None]
    return grid


def _cosine_similarity_grid(G_ref: np.ndarray, G_sim: np.ndarray) -> float:
    sims = []
    for r, s in zip(G_ref, G_sim):
        nr, ns = float(np.linalg.norm(r)), float(np.linalg.norm(s))
        if nr < 1e-12 and ns < 1e-12:
            continue
        if nr < 1e-12 or ns < 1e-12:
            sims.append(0.0)
        else:
            sims.append(float(np.dot(r, s) / (nr * ns)))
    return float(np.mean(sims)) if sims else float("nan")


def spatial_grid_antireplication(
    xy_ref: np.ndarray,
    feat_ref: np.ndarray,
    xy_sim: np.ndarray,
    feat_sim: np.ndarray,
    *,
    coarse_grid: int = _thr("spatial_stats", "grid_coarse"),
    fine_grid: int = _thr("spatial_stats", "grid_fine"),
    clip_quantile: float = 0.01,
) -> dict[str, Any]:
    """Compute clean-room ``BEASTsim``-style grid Global/Local/Average anti-replication similarity.

    Note: ``BEASTsim`` exact formula resides in unbundled ``supplements_bbag144.pdf`` Sec 3.2.2;
    this clean-room metric uses quantile-clipped min-max square grids and per-bin cosine similarity.
    Flags ``trivial_copy_flag`` when ``local_similarity > 0.80`` (provisional threshold).
    """
    xr = np.asarray(xy_ref, dtype=np.float64)
    fr = np.asarray(feat_ref, dtype=np.float64)
    xs = np.asarray(xy_sim, dtype=np.float64)
    fs = np.asarray(feat_sim, dtype=np.float64)
    if fr.ndim == 1:
        fr = fr[:, None]
    if fs.ndim == 1:
        fs = fs[:, None]
    if xr.shape[0] < 4 or xs.shape[0] < 4 or fr.shape[1] != fs.shape[1]:
        return skip("need >= 4 ref/sim observations with matching feature columns")
    gc = max(2, int(coarse_grid))
    gf = max(gc + 1, int(fine_grid))
    Gr_c = _grid_region_vectors(xr, fr, gc, clip_quantile)
    Gs_c = _grid_region_vectors(xs, fs, gc, clip_quantile)
    Gr_f = _grid_region_vectors(xr, fr, gf, clip_quantile)
    Gs_f = _grid_region_vectors(xs, fs, gf, clip_quantile)
    g_sim = _cosine_similarity_grid(Gr_c, Gs_c)
    l_sim = _cosine_similarity_grid(Gr_f, Gs_f)
    avg_sim = float(np.nanmean([g_sim, l_sim]))
    return {
        "status": "ok",
        "global_similarity": g_sim,
        "local_similarity": l_sim,
        "average_similarity": avg_sim,
        "trivial_copy_flag": bool(np.isfinite(l_sim) and l_sim > 0.80),
        "coarse_grid": gc,
        "fine_grid": gf,
    }


def buffered_spatial_holdout_split(
    xy: np.ndarray,
    target_mask: Sequence[bool],
    *,
    buffer_um: float = _thr("spatial_stats", "holdout_buffer_um"),
) -> dict[str, Any]:
    """Build a leak-free spatial holdout removing ``target_mask`` plus a Euclidean ``buffer_um`` ring."""
    coords = np.asarray(xy, dtype=np.float64)
    tm = np.asarray(target_mask, dtype=bool).ravel()
    if coords.shape[0] != tm.size or tm.size == 0:
        return skip("empty or misaligned inputs for buffered_spatial_holdout_split")
    if not np.any(tm):
        return {
            "status": "ok",
            "keep_train_mask": np.ones(tm.size, dtype=bool),
            "buffer_mask": np.zeros(tm.size, dtype=bool),
            "target_count": 0,
            "buffer_excluded_count": 0,
        }
    nn = NearestNeighbors(n_neighbors=1).fit(coords[tm, :2])
    dists, _ = nn.kneighbors(coords[:, :2])
    in_buf = (~tm) & (dists[:, 0] <= float(buffer_um))
    keep = (~tm) & (~in_buf)
    return {
        "status": "ok",
        "keep_train_mask": keep,
        "buffer_mask": in_buf,
        "target_count": int(np.sum(tm)),
        "buffer_excluded_count": int(np.sum(in_buf)),
        "buffer_um": float(buffer_um),
    }


def energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute exact unbiased Székely-Rizzo squared energy distance between sample matrices."""
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    n, m = Xa.shape[0], Ya.shape[0]
    if n < 2 or m < 2:
        return float("nan")

    def _pdist_sum(A: np.ndarray, B: np.ndarray) -> float:
        d2 = np.maximum(
            np.sum(A * A, axis=1, keepdims=True)
            + np.sum(B * B, axis=1, keepdims=True).T
            - 2.0 * (A @ B.T),
            0.0,
        )
        return float(np.sum(np.sqrt(d2)))

    xy = _pdist_sum(Xa, Ya) / (n * m)
    xx = _pdist_sum(Xa, Xa) / (n * (n - 1))
    yy = _pdist_sum(Ya, Ya) / (m * (m - 1))
    return float(max(0.0, 2.0 * xy - xx - yy))


def compute_witness_hmac(payload: bytes, key: bytes) -> str:
    """Compute SHA-256 HMAC technical-duplicate witness guard."""
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def verify_witness_hmac(payload: bytes, key: bytes, expected_hex: str) -> bool:
    """Constant-time verification of a SHA-256 HMAC technical-duplicate witness."""
    return hmac.compare_digest(compute_witness_hmac(payload, key), str(expected_hex))


def reliability_gated_pearson_delta(
    xy: np.ndarray,
    values_a: np.ndarray,
    values_b: np.ndarray,
    pred_values: np.ndarray,
    *,
    baseline_a: np.ndarray,
    baseline_b: np.ndarray,
    tile_size_um: float = _thr("spatial_stats", "tile_size_um"),
    min_reliability: float = _thr("spatial_stats", "min_reliability"),
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute tile-split Spearman-Brown reliability-gated ``pearson_delta``.

    Follows ``openproblems-bio/task_spatial_perturbation`` (MIT): returns ``gated_out=True`` and
    ``pearson_delta=NaN`` whenever mean split-half reliability ``2r / (1 + r) < min_reliability``.
    """
    coords = np.asarray(xy, dtype=np.float64)
    va = np.asarray(values_a, dtype=np.float64)
    vb = np.asarray(values_b, dtype=np.float64)
    pr = np.asarray(pred_values, dtype=np.float64)
    ba = np.asarray(baseline_a, dtype=np.float64)
    bb = np.asarray(baseline_b, dtype=np.float64)
    if coords.shape[0] < 4 or va.shape != vb.shape or pr.shape != va.shape:
        return skip("invalid arrays for reliability_gated_pearson_delta")

    tx = np.floor((coords[:, 0] - np.min(coords[:, 0])) / max(float(tile_size_um), 1e-6)).astype(np.int64)
    ty = np.floor((coords[:, 1] - np.min(coords[:, 1])) / max(float(tile_size_um), 1e-6)).astype(np.int64)
    tile_ids = np.unique(tx * 100000 + ty)
    if tile_ids.size < 4:
        return skip("fewer than 4 occupied spatial tiles for reliability_gated_pearson_delta")

    rng = np.random.default_rng(seed)
    cell_tile = tx * 100000 + ty
    rels, pds = [], []
    for _ in range(max(1, int(n_splits))):
        perm = rng.permutation(tile_ids)
        half_a = set(perm[: perm.size // 2].tolist())
        ma = np.isin(cell_tile, list(half_a))
        mb = ~ma
        if int(np.sum(ma)) < 2 or int(np.sum(mb)) < 2:
            continue
        da = (va[ma].mean(axis=0) - ba).ravel()
        db = (vb[mb].mean(axis=0) - bb).ravel()
        dp = (pr[ma].mean(axis=0) - bb).ravel()
        if np.std(da) < 1e-12 or np.std(db) < 1e-12:
            continue
        r_ab = float(pearsonr(da, db).statistic)
        if not np.isfinite(r_ab):
            continue
        rel = float((2.0 * r_ab) / (1.0 + r_ab)) if (1.0 + r_ab) > 1e-12 else -1.0
        rels.append(rel)
        if np.std(dp) > 1e-12:
            pds.append(float(pearsonr(da, dp).statistic))

    if not rels:
        return skip("unable to estimate split-half reliability across tiles")
    mean_rel = float(np.mean(rels))
    gated_out = bool(mean_rel < float(min_reliability))
    pd_val = float("nan") if (gated_out or not pds) else float(np.mean(pds))
    return {
        "status": "ok",
        "reliability": mean_rel,
        "min_reliability": float(min_reliability),
        "gated_out": gated_out,
        "pearson_delta": pd_val,
        "n_tiles": int(tile_ids.size),
        "n_valid_splits": int(len(rels)),
    }


def _polygon_area_2d(verts: np.ndarray) -> float:
    x, y = verts[:, 0], verts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def sampling_geometry_metrics(
    xy: np.ndarray,
    *,
    unit_area_um2: float | None = None,
    eval_radii_um: Sequence[float] = (0.0, 2.0, 5.0),
    boundary_signed_dist_um: Sequence[float] | None = None,
    marker_counts: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute VIB (Mortier et al. 2026) effective array geometry and signed-distance KDE metrics."""
    coords = np.asarray(xy, dtype=np.float64)[:, :2]
    if coords.shape[0] < 4:
        return skip("need >= 4 capture units for sampling_geometry_metrics")
    xmin, ymin = np.min(coords, axis=0)
    xmax, ymax = np.max(coords, axis=0)
    capture_area = float(max(xmax - xmin, 1e-9) * max(ymax - ymin, 1e-9))

    # Voronoi cell areas clipped to bounding box (skip unbounded regions cleanly)
    vor = Voronoi(coords)
    areas = []
    for reg_idx in vor.point_region:
        reg = vor.regions[reg_idx]
        if not reg or -1 in reg:
            continue
        verts = vor.vertices[reg]
        if (
            np.any(verts[:, 0] < xmin)
            or np.any(verts[:, 0] > xmax)
            or np.any(verts[:, 1] < ymin)
            or np.any(verts[:, 1] > ymax)
        ):
            continue
        areas.append(_polygon_area_2d(verts))
    if areas:
        diam = 2.0 * np.sqrt(np.asarray(areas, dtype=np.float64) / np.pi)
        diam_p95 = float(np.percentile(diam, 95))
        diam_med = float(np.median(diam))
    else:
        diam_p95, diam_med = float("nan"), float("nan")

    func_cov = float("nan")
    if unit_area_um2 is not None and unit_area_um2 > 0:
        func_cov = float(min(100.0, 100.0 * (coords.shape[0] * float(unit_area_um2)) / capture_area))

    # Grid-based spatial_coverage(d) within distance d of >= 1 capture unit center
    gx = np.linspace(xmin, xmax, 50)
    gy = np.linspace(ymin, ymax, 50)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.column_stack([GX.ravel(), GY.ravel()])
    d_grid, _ = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors(pts)
    unit_r = float(np.sqrt(unit_area_um2 / np.pi)) if (unit_area_um2 is not None and unit_area_um2 > 0) else 0.0
    cov_by_r = {
        f"d_{float(r):g}um": float(100.0 * np.mean(d_grid[:, 0] <= float(r) + unit_r))
        for r in eval_radii_um
    }

    out: dict[str, Any] = {
        "status": "ok",
        "local_sampling_diameter_p95_um": diam_p95,
        "local_sampling_diameter_median_um": diam_med,
        "functional_coverage_pct": func_cov,
        "spatial_coverage_pct": cov_by_r,
        "n_bounded_voronoi": int(len(areas)),
    }

    if boundary_signed_dist_um is not None:
        sd = np.asarray(boundary_signed_dist_um, dtype=np.float64).ravel()
        w = (
            np.ones_like(sd)
            if marker_counts is None
            else np.maximum(np.asarray(marker_counts, dtype=np.float64).ravel(), 0.0)
        )
        ok = np.isfinite(sd) & (w > 0) & (np.abs(sd) <= 200.0)
        if int(np.sum(ok)) >= 5 and float(np.std(sd[ok])) > 1e-6:
            kde = gaussian_kde(sd[ok], bw_method="silverman", weights=w[ok])
            grid_d = np.arange(-200.0, 200.25, 0.25)
            dens = kde(grid_d)
            out["boundary_kde_peak_um"] = float(grid_d[int(np.argmax(dens))])
            out["boundary_outside_fraction"] = float(np.sum(w[ok][sd[ok] < 0]) / np.sum(w[ok]))
            q75, q25 = np.quantile(sd[ok], [0.75, 0.25])
            out["boundary_kde_iqr_um"] = float(q75 - q25)
    return out


def aggreg_mass_prior_diagnostic(
    ntre_uniform: float,
    ntre_oracle: float,
    ntre_same_res: float,
    ntre_estimated: float | None = None,
    *,
    mapped_xy: np.ndarray | None = None,
    min_unique_frac: float = _thr("spatial_stats", "aggreg_min_unique_frac"),
) -> dict[str, Any]:
    """Compute ``AggReg-seq`` (MIT) mass-prior ``nTRE`` gap recovery and mapping collapse gate.

    Evaluates ``q1_oracle_gap_recovery = (U - O) / (U - R)`` and, when ``ntre_estimated`` is
    supplied, ``q2_est_gap_recovery = (U - E1) / (U - O)``. Undefined denominators (``<= 1e-12``)
    yield ``NaN``. Optionally flags spatial mapping collapse when fewer than ``min_unique_frac``
    of mapped coordinates are distinct.
    """
    u_val = float(ntre_uniform)
    o_val = float(ntre_oracle)
    r_val = float(ntre_same_res)
    if not (np.isfinite(u_val) and np.isfinite(o_val) and np.isfinite(r_val)):
        return skip("ntre_uniform, ntre_oracle, and ntre_same_res must be finite")

    denom_q1 = u_val - r_val
    q1 = float((u_val - o_val) / denom_q1) if abs(denom_q1) > 1e-12 else float("nan")

    q2 = float("nan")
    if ntre_estimated is not None:
        e_val = float(ntre_estimated)
        denom_q2 = u_val - o_val
        if np.isfinite(e_val) and abs(denom_q2) > 1e-12:
            q2 = float((u_val - e_val) / denom_q2)

    uniq_frac = float("nan")
    collapse_flag = False
    if mapped_xy is not None:
        xy = np.asarray(mapped_xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[0] == 0 or xy.shape[1] < 2:
            raise ValueError("mapped_xy must be a non-empty 2D array with >= 2 columns")
        rounded = np.round(xy[:, :2], 6)
        n_uniq = int(np.unique(rounded, axis=0).shape[0])
        uniq_frac = float(n_uniq / xy.shape[0])
        collapse_flag = bool(uniq_frac < float(min_unique_frac))

    return {
        "status": "ok",
        "ntre_uniform": u_val,
        "ntre_oracle": o_val,
        "ntre_same_res": r_val,
        "ntre_estimated": None if ntre_estimated is None else float(ntre_estimated),
        "q1_oracle_gap_recovery": q1,
        "q2_est_gap_recovery": q2,
        "unique_target_frac": uniq_frac,
        "collapse_flag": collapse_flag,
        "min_unique_frac": float(min_unique_frac),
    }
