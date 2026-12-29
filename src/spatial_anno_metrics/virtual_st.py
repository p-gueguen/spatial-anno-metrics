"""Virtual spatial transcriptomics (H&E-to-RNA) evaluation metrics and control ladders.

Implements pure-CPU, license-clean evaluation protocols from:
  * ``uncertainty-vst-2026`` (MIT, Batique et al. 2026): mean-controlled partial Spearman,
    per-(gene, slide) & fixed-mean sparsification vs oracle and predicted-mean baselines,
    and nonrandomized one-sided PIT calibration with histology-free marginal baseline.
  * ``stRSC`` (MIT, Ouyang et al. 2026): multiscale pre-normalization binomial count-splitting
    Reproducible-Signal Correlation (RSC) and normalized pairwise accuracy (G).
  * Chen & Hicks (2026, clean-room): held-out-gene MSE decomposition control ladder with
    no-image mean-only Ridge, identity-shuffled embeddings, and genomic-covariate Ridge.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment  # noqa: F401
from scipy.sparse import csgraph, csr_matrix, diags
from scipy.stats import nbinom, norm, poisson, rankdata, t as student_t
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from ._validate import skip
from .thresholds import value as _thr

__all__ = [
    "partial_spearman_uncertainty",
    "per_group_sparsification",
    "nonrandomized_pit_calibration",
    "marginal_baseline_pit",
    "reproducible_signal_correlation",
    "normalized_pairwise_accuracy",
    "heldout_gene_control_ladder",
]


def _pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    na = float(np.sqrt(np.dot(ac, ac)))
    nb = float(np.sqrt(np.dot(bc, bc)))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.clip(np.dot(ac, bc) / (na * nb), -1.0, 1.0))


def _partial_spearman_1d(u: np.ndarray, delta: np.ndarray, mu: np.ndarray, min_n: int) -> tuple[float, float]:
    """Return ``(raw_spearman(u, delta), partial_spearman(u, delta | mu))`` using average ranks."""
    if u.size < max(3, int(min_n)):
        return float("nan"), float("nan")
    ru = rankdata(u, method="average")
    rd = rankdata(delta, method="average")
    rm = rankdata(mu, method="average")
    if float(np.std(ru)) < 1e-12 or float(np.std(rd)) < 1e-12:
        return float("nan"), float("nan")
    r_ud = _pearson_1d(ru, rd)
    if float(np.std(rm)) < 1e-12:
        return r_ud, float("nan")
    r_um = _pearson_1d(ru, rm)
    r_dm = _pearson_1d(rd, rm)
    denom_sq = (1.0 - r_um * r_um) * (1.0 - r_dm * r_dm)
    if not np.isfinite(denom_sq) or denom_sq < 1e-12:
        return r_ud, float("nan")
    part = float(np.clip((r_ud - r_um * r_dm) / np.sqrt(denom_sq), -1.0, 1.0))
    return r_ud, part


def _donor_mean_and_ci(
    vals: list[float],
    weights: list[float],
    donors: list[str] | None,
) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(arr) & (w > 0)
    if not np.any(ok):
        return float("nan"), float("nan"), float("nan")
    if donors is None:
        return float(np.average(arr[ok], weights=w[ok])), float("nan"), float("nan")
    d_arr = np.asarray(donors, dtype=str)[ok]
    uniq = np.unique(d_arr)
    d_means = np.array([float(np.average(arr[ok][d_arr == d], weights=w[ok][d_arr == d])) for d in uniq])
    est = float(np.mean(d_means))
    if d_means.size < 2:
        return est, float("nan"), float("nan")
    se = float(np.std(d_means, ddof=1) / np.sqrt(d_means.size))
    half = float(student_t.ppf(0.975, df=d_means.size - 1) * se)
    return est, est - half, est + half


def partial_spearman_uncertainty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_std: np.ndarray,
    *,
    slide_ids: Sequence[Any] | None = None,
    donor_ids: Sequence[Any] | None = None,
    min_n: int = _thr("virtual_st", "partial_spearman_min_n"),
) -> dict[str, Any]:
    """Compute mean-controlled partial Spearman uncertainty informativeness on gene and spot axes.

    Replicates ``uncertainty-vst-2026`` (MIT): reports raw Spearman ``(u, |y - mu|)`` alongside
    partial Spearman controlling for predicted mean ``mu``, for both all entries and detected
    entries (``y > 0``), across spots per ``(gene, slide)`` and across genes per ``(spot, slide)``.
    Undefined groups (homoscedastic heads, Poisson ``var == mean``, collinearity, ``n < min_n``)
    return ``NaN`` rather than ``0.0``.
    """
    Y = np.asarray(y_true, dtype=np.float64)
    M = np.asarray(y_pred, dtype=np.float64)
    U = np.asarray(pred_std, dtype=np.float64)
    if Y.ndim != 2 or M.shape != Y.shape or U.shape != Y.shape:
        raise ValueError(f"y_true {Y.shape}, y_pred {M.shape}, pred_std {U.shape} must be matching 2D arrays")
    if Y.shape[0] < 3 or Y.shape[1] < 1:
        return skip("need at least 3 spots and 1 gene for partial_spearman_uncertainty")
    if not (np.all(np.isfinite(Y)) and np.all(np.isfinite(M)) and np.all(np.isfinite(U))):
        raise ValueError("y_true, y_pred, and pred_std must be finite")

    n_spots, n_genes = Y.shape
    slides = np.asarray(["slide_0"] * n_spots if slide_ids is None else slide_ids).astype(str)
    if slides.size != n_spots:
        raise ValueError("slide_ids length must match number of spots (rows)")
    donors = None if donor_ids is None else np.asarray(donor_ids).astype(str)
    if donors is not None and donors.size != n_spots:
        raise ValueError("donor_ids length must match number of spots (rows)")
    slide_to_donor: dict[str, str] = {}
    if donors is not None:
        for s, d in zip(slides, donors):
            slide_to_donor.setdefault(s, d)

    err = np.abs(Y - M)
    out: dict[str, Any] = {"status": "ok", "min_n": int(min_n)}

    for subset_name, only_pos in (("all", False), ("detected", True)):
        g_raw, g_part, g_w, g_d = [], [], [], []
        s_raw, s_part, s_w, s_d = [], [], [], []
        for s in np.unique(slides):
            idx = np.flatnonzero(slides == s)
            d_lbl = slide_to_donor.get(s)
            # Gene axis: across spots within (slide, gene)
            for j in range(n_genes):
                mask = (Y[idx, j] > 0) if only_pos else np.ones(idx.size, dtype=bool)
                r0, rp = _partial_spearman_1d(U[idx, j][mask], err[idx, j][mask], M[idx, j][mask], min_n)
                w_n = float(np.sum(mask))
                if np.isfinite(r0) or np.isfinite(rp):
                    g_raw.append(r0)
                    g_part.append(rp)
                    g_w.append(w_n)
                    if d_lbl is not None:
                        g_d.append(d_lbl)
            # Spot axis: across genes within (slide, spot)
            for i in idx:
                mask = (Y[i, :] > 0) if only_pos else np.ones(n_genes, dtype=bool)
                r0, rp = _partial_spearman_1d(U[i, :][mask], err[i, :][mask], M[i, :][mask], min_n)
                w_n = float(np.sum(mask))
                if np.isfinite(r0) or np.isfinite(rp):
                    s_raw.append(r0)
                    s_part.append(rp)
                    s_w.append(w_n)
                    if d_lbl is not None:
                        s_d.append(d_lbl)

        gd = g_d if donors is not None else None
        sd = s_d if donors is not None else None
        out[f"gene_axis_raw_{subset_name}"], _, _ = _donor_mean_and_ci(g_raw, g_w, gd)
        est_gp, lo_gp, hi_gp = _donor_mean_and_ci(g_part, g_w, gd)
        out[f"gene_axis_partial_{subset_name}"] = est_gp
        out[f"gene_axis_partial_{subset_name}_ci95"] = [lo_gp, hi_gp]
        out[f"spot_axis_raw_{subset_name}"], _, _ = _donor_mean_and_ci(s_raw, s_w, sd)
        est_sp, lo_sp, hi_sp = _donor_mean_and_ci(s_part, s_w, sd)
        out[f"spot_axis_partial_{subset_name}"] = est_sp
        out[f"spot_axis_partial_{subset_name}_ci95"] = [lo_sp, hi_sp]
        out[f"n_gene_groups_valid_{subset_name}"] = int(np.sum(np.isfinite(g_part)))
        out[f"n_spot_groups_valid_{subset_name}"] = int(np.sum(np.isfinite(s_part)))

    return out


def _group_sparsification_curves(
    err: np.ndarray,
    score_map: dict[str, np.ndarray],
    fractions: np.ndarray,
) -> dict[str, np.ndarray]:
    n = err.size
    c0 = float(np.mean(err))
    if n < 3 or c0 < 1e-12:
        return {k: np.full(fractions.size, np.nan) for k in score_map}
    out: dict[str, np.ndarray] = {}
    for name, sc in score_map.items():
        if not np.all(np.isfinite(sc)):
            out[name] = np.full(fractions.size, np.nan)
            continue
        # Average percentile rank descending so ties share the same withholding threshold.
        ranks_desc = rankdata(-sc, method="average") / float(n)
        curve = np.empty(fractions.size, dtype=np.float64)
        for fi, f in enumerate(fractions):
            if f <= 0.0:
                curve[fi] = 1.0
                continue
            keep = ranks_desc > f
            curve[fi] = float(np.mean(err[keep]) / c0) if np.any(keep) else float("nan")
        out[name] = curve
    return out


def per_group_sparsification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_std: np.ndarray,
    *,
    slide_ids: Sequence[Any] | None = None,
    fractions: Sequence[float] = _thr("virtual_st", "sparsification_fractions"),
    n_mu_bins: int | None = None,
    only_detected: bool = False,
    log_error: bool = False,
) -> dict[str, Any]:
    """Compute per-(gene, slide) [and optional fixed-mean] sparsification curves vs oracle and ``mu``.

    Avoids pooled-gene inflation by ranking strictly inside each ``(gene, slide)`` [or
    ``(gene, slide, mu_bin)``] unit and reporting fraction of oracle AUC reduction recovered:
    ``(Area_1 - Area_score) / (Area_1 - Area_oracle)`` for ``pred``, ``mu_high``, and ``mu_low``.
    """
    Y = np.asarray(y_true, dtype=np.float64)
    M = np.asarray(y_pred, dtype=np.float64)
    U = np.asarray(pred_std, dtype=np.float64)
    if Y.ndim != 2 or M.shape != Y.shape or U.shape != Y.shape:
        raise ValueError("y_true, y_pred, and pred_std must be matching 2D arrays")
    fracs = np.asarray(fractions, dtype=np.float64)
    if fracs.ndim != 1 or fracs.size < 2 or np.any((fracs < 0.0) | (fracs >= 1.0)):
        raise ValueError("fractions must be a 1D increasing sequence in [0, 1)")
    fracs = np.sort(fracs)
    n_spots, n_genes = Y.shape
    slides = np.asarray(["slide_0"] * n_spots if slide_ids is None else slide_ids).astype(str)
    if slides.size != n_spots:
        raise ValueError("slide_ids length must match number of spots")

    if log_error:
        err_mat = np.abs(np.log1p(np.maximum(Y, 0.0)) - np.log1p(np.maximum(M, 0.0)))
    else:
        err_mat = np.abs(Y - M)

    keys = ("pred", "oracle", "mu_high", "mu_low")
    all_curves: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    all_weights: list[float] = []

    for s in np.unique(slides):
        idx = np.flatnonzero(slides == s)
        for j in range(n_genes):
            ys = Y[idx, j]
            ms = M[idx, j]
            us = U[idx, j]
            es = err_mat[idx, j]
            base_mask = (ys > 0) if only_detected else np.ones(idx.size, dtype=bool)
            if int(np.sum(base_mask)) < 3:
                continue
            sub_groups = [base_mask]
            if n_mu_bins is not None and n_mu_bins >= 2:
                q_edges = np.unique(np.quantile(ms[base_mask], np.linspace(0.0, 1.0, n_mu_bins + 1)))
                if q_edges.size >= 3:
                    sub_groups = []
                    for bi in range(q_edges.size - 1):
                        lo, hi = q_edges[bi], q_edges[bi + 1]
                        if bi < q_edges.size - 2:
                            gm = base_mask & (ms >= lo) & (ms < hi)
                        else:
                            gm = base_mask & (ms >= lo) & (ms <= hi)
                        if int(np.sum(gm)) >= 5:
                            sub_groups.append(gm)
            for gm in sub_groups:
                if not np.all(np.isfinite(us[gm])):
                    continue
                res = _group_sparsification_curves(
                    es[gm],
                    {"pred": us[gm], "oracle": es[gm], "mu_high": ms[gm], "mu_low": -ms[gm]},
                    fracs,
                )
                if np.all(np.isfinite(res["oracle"])):
                    for k in keys:
                        all_curves[k].append(res[k])
                    all_weights.append(float(np.sum(gm)))

    if not all_weights:
        return skip("no valid (gene, slide) groups for sparsification curves")

    w = np.asarray(all_weights, dtype=np.float64)
    mean_curves: dict[str, list[float]] = {}
    areas: dict[str, float] = {}
    area_1 = float(np.trapezoid(np.ones_like(fracs), fracs)) if hasattr(np, "trapezoid") else float(
        np.trapz(np.ones_like(fracs), fracs)
    )
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for k in keys:
        mat = np.vstack(all_curves[k])
        valid_col = np.isfinite(mat)
        curve = np.full(fracs.size, np.nan)
        for fi in range(fracs.size):
            vc = valid_col[:, fi]
            if np.any(vc):
                curve[fi] = float(np.average(mat[vc, fi], weights=w[vc]))
        mean_curves[k] = [float(x) for x in curve]
        areas[k] = float(trapz_fn(curve, fracs)) if np.all(np.isfinite(curve)) else float("nan")

    denom = area_1 - areas["oracle"]
    recovered: dict[str, float] = {}
    for k in ("pred", "mu_high", "mu_low"):
        if np.isfinite(denom) and denom > 1e-12 and np.isfinite(areas[k]):
            recovered[k] = float((area_1 - areas[k]) / denom)
        else:
            recovered[k] = float("nan")

    mu_best = max(
        (v for v in (recovered["mu_high"], recovered["mu_low"]) if np.isfinite(v)),
        default=float("nan"),
    )
    gain_over_best_mu = (
        float(recovered["pred"] - mu_best)
        if np.isfinite(recovered["pred"]) and np.isfinite(mu_best)
        else float("nan")
    )
    return {
        "status": "ok",
        "fractions": [float(f) for f in fracs],
        "curves": mean_curves,
        "areas": areas,
        "area_random": area_1,
        "oracle_reduction_recovered": recovered,
        "gain_over_best_mu": gain_over_best_mu,
        "n_groups": int(len(all_weights)),
        "only_detected": bool(only_detected),
        "n_mu_bins": n_mu_bins,
    }


def nonrandomized_pit_calibration(
    y_true: np.ndarray,
    cdf_lo: np.ndarray,
    cdf_hi: np.ndarray,
    *,
    n_levels: int = _thr("virtual_st", "pit_n_levels"),
) -> dict[str, Any]:
    """Compute cross-family nonrandomized one-sided PIT calibration (Czado et al. 2009).

    Evaluates ``c_i(alpha) = clip((alpha - F_lo)/(F_hi - F_lo), 0, 1)`` where ``F_hi > F_lo``
    and ``1{F_hi <= alpha}`` otherwise across ``n_levels`` evenly spaced ``alpha`` in ``[0.05, 0.95]``.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(cdf_lo, dtype=np.float64).ravel()
    hi = np.asarray(cdf_hi, dtype=np.float64).ravel()
    if y.size == 0 or lo.size != y.size or hi.size != y.size:
        return skip("empty or misaligned CDF arrays for nonrandomized_pit_calibration")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("cdf_lo and cdf_hi must be finite")
    lo = np.clip(lo, 0.0, 1.0)
    hi = np.clip(np.maximum(hi, lo), 0.0, 1.0)
    alphas = np.linspace(0.05, 0.95, max(2, int(n_levels)))
    diff = hi - lo
    cov = np.empty(alphas.size, dtype=np.float64)
    has_jump = diff > 1e-12
    for idx, a in enumerate(alphas):
        c = np.where(has_jump, np.clip((a - lo) / np.where(has_jump, diff, 1.0), 0.0, 1.0), (hi <= a).astype(float))
        cov[idx] = float(np.mean(c))
    delta = cov - alphas
    return {
        "status": "ok",
        "ece_pit": float(np.mean(np.abs(delta))),
        "pit_bias": float(np.mean(delta)),
        "disp_signed": float(np.mean(delta * np.sign(0.5 - alphas))),
        "alphas": [float(a) for a in alphas],
        "coverage": [float(c) for c in cov],
        "n_entries": int(y.size),
    }


def marginal_baseline_pit(
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    family: str = "nb",
    n_levels: int = _thr("virtual_st", "pit_n_levels"),
) -> dict[str, Any]:
    """Fit a histology-free per-gene marginal distribution on ``y_train`` and score PIT on ``y_test``."""
    fam = str(family).lower()
    if fam not in ("nb", "poisson", "gaussian"):
        raise ValueError(f"family must be 'nb', 'poisson', or 'gaussian', got {family!r}")
    Ytr = np.asarray(y_train, dtype=np.float64)
    Yte = np.asarray(y_test, dtype=np.float64)
    if Ytr.ndim != 2 or Yte.ndim != 2 or Ytr.shape[1] != Yte.shape[1] or Ytr.shape[0] < 2 or Yte.shape[0] < 1:
        return skip("y_train and y_test must be 2D matrices with matching genes (>=2 train, >=1 test rows)")

    n_test, n_genes = Yte.shape
    cdf_lo = np.empty_like(Yte, dtype=np.float64)
    cdf_hi = np.empty_like(Yte, dtype=np.float64)
    for j in range(n_genes):
        tr = Ytr[:, j]
        te = Yte[:, j]
        mu = float(np.mean(tr))
        var = float(np.var(tr, ddof=1))
        if fam == "gaussian":
            sd = max(float(np.sqrt(max(var, 0.0))), 1e-6)
            vals = norm.cdf(te, loc=mu, scale=sd)
            cdf_lo[:, j] = vals
            cdf_hi[:, j] = vals
        elif fam == "poisson":
            lam = max(mu, 1e-6)
            k = np.floor(np.maximum(te, 0.0))
            cdf_hi[:, j] = poisson.cdf(k, mu=lam)
            cdf_lo[:, j] = np.where(k > 0, poisson.cdf(k - 1, mu=lam), 0.0)
        else:
            lam = max(mu, 1e-6)
            k = np.floor(np.maximum(te, 0.0))
            if var <= lam + 1e-8:
                cdf_hi[:, j] = poisson.cdf(k, mu=lam)
                cdf_lo[:, j] = np.where(k > 0, poisson.cdf(k - 1, mu=lam), 0.0)
            else:
                r = (lam * lam) / max(var - lam, 1e-8)
                p = np.clip(r / (r + lam), 1e-8, 1.0 - 1e-8)
                cdf_hi[:, j] = nbinom.cdf(k, n=r, p=p)
                cdf_lo[:, j] = np.where(k > 0, nbinom.cdf(k - 1, n=r, p=p), 0.0)
    res = nonrandomized_pit_calibration(Yte, cdf_lo, cdf_hi, n_levels=n_levels)
    res["family"] = fam
    return res


def _build_knn_graph(coords: np.ndarray, k_nn: int, max_dist_um: float | None) -> csr_matrix:
    n = coords.shape[0]
    kk = min(max(1, int(k_nn)) + 1, n)
    dists, idx = NearestNeighbors(n_neighbors=kk).fit(coords).kneighbors(coords)
    rows, cols, vals = [], [], []
    for i in range(n):
        for d, j in zip(dists[i, 1:], idx[i, 1:]):
            if max_dist_um is not None and d > max_dist_um:
                continue
            rows.extend((i, int(j)))
            cols.extend((int(j), i))
            vals.extend((1.0, 1.0))
    if not rows:
        return csr_matrix((n, n), dtype=np.float64)
    A = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    A.data[:] = 1.0
    return A


def _band_project_and_score(
    Y_hat: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    band_proj_fn,
    band_names: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    rsc_out: dict[str, float] = {}
    rho_out: dict[str, float] = {}
    for name in band_names:
        Yh_b = band_proj_fn(Y_hat, name)
        A_b = band_proj_fn(A, name)
        B_b = band_proj_fn(B, name)
        v_model = float(np.sum(Yh_b * Yh_b))
        v_rna = float(np.sum(A_b * B_b))
        v_aa = float(np.sum(A_b * A_b))
        v_bb = float(np.sum(B_b * B_b))
        c_val = 0.5 * (float(np.sum(Yh_b * A_b)) + float(np.sum(Yh_b * B_b)))
        denom_rho = float(np.sqrt(max(v_aa * v_bb, 0.0)))
        rho_out[name] = float(v_rna / denom_rho) if denom_rho > 1e-12 else float("nan")
        if v_model > 1e-12 and v_rna > 1e-12:
            rsc_out[name] = float(c_val / np.sqrt(v_model * v_rna))
        else:
            rsc_out[name] = float("nan")
    return rsc_out, rho_out


def reproducible_signal_correlation(
    counts_int: np.ndarray,
    y_pred: np.ndarray,
    coords: np.ndarray,
    *,
    mode: str = "laplacian",
    n_bands: int = 5,
    fourier_edges_um: Sequence[float] = (128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0),
    k_nn: int = 8,
    max_dist_um: float | None = None,
    n_splits: int = _thr("virtual_st", "rsc_n_splits"),
    seed: int = 0,
    check_integer_counts: bool = True,
) -> dict[str, Any]:
    """Compute multiscale Reproducible-Signal Correlation (RSC) via pre-normalization binomial splitting.

    Implements ``oyjr/stRSC`` (MIT, Ouyang et al. 2026).

    **Preconditions:** (1) counts MUST be independently captured single-molecule integers (Poisson
    sampling) — invalid for non-UMI, multi-probe, or optically crowded fluorescence assays;
    (2) raw integer counts are split *before* normalization and scale projection;
    (3) ``y_pred`` must NOT have been computed from the target counts.
    """
    if mode not in ("laplacian", "diffusion", "fourier"):
        raise ValueError(f"mode must be 'laplacian', 'diffusion', or 'fourier', got {mode!r}")
    N = np.asarray(counts_int, dtype=np.float64)
    Yp = np.asarray(y_pred, dtype=np.float64)
    xy = np.asarray(coords, dtype=np.float64)
    if N.ndim != 2 or Yp.shape != N.shape or xy.shape[0] != N.shape[0] or xy.shape[1] < 2:
        raise ValueError("counts_int and y_pred must be matching 2D arrays aligned to coords")
    if N.shape[0] < 10 or N.shape[1] < 1:
        return skip("need at least 10 observations and 1 gene for reproducible_signal_correlation")
    if not (np.all(np.isfinite(N)) and np.all(np.isfinite(Yp)) and np.all(np.isfinite(xy[:, :2]))):
        raise ValueError("counts_int, y_pred, and coords must be finite")
    if check_integer_counts:
        if np.any(N < 0) or float(np.max(np.abs(N - np.round(N)))) > 1e-6:
            return skip(
                "counts_int contains negative or non-integer values; RSC requires raw integer single-molecule counts"
            )
    N_int = np.rint(np.maximum(N, 0.0)).astype(np.int64)
    Yh = Yp - np.mean(Yp, axis=0, keepdims=True)
    y_norm = np.linalg.norm(Yh, axis=0, keepdims=True)
    Yh = np.where(y_norm > 1e-12, Yh / np.where(y_norm > 1e-12, y_norm, 1.0), 0.0)

    n_obs, n_genes = N_int.shape
    rng = np.random.default_rng(seed)

    if mode == "fourier":
        ux = np.unique(np.round(xy[:, 0], 6))
        uy = np.unique(np.round(xy[:, 1], 6))
        nx, ny = ux.size, uy.size
        if nx * ny != n_obs or nx < 2 or ny < 2:
            return skip("fourier mode requires a complete regular 2D grid of coordinates")
        dx = float(np.median(np.diff(ux)))
        dy = float(np.median(np.diff(uy)))
        x_idx = np.searchsorted(ux, np.round(xy[:, 0], 6))
        y_idx = np.searchsorted(uy, np.round(xy[:, 1], 6))
        order = np.lexsort((y_idx, x_idx))
        Yh_grid = Yh[order].reshape(nx, ny, n_genes)
        fx = np.fft.fftfreq(nx, d=max(dx, 1e-9))
        fy = np.fft.fftfreq(ny, d=max(dy, 1e-9))
        FX, FY = np.meshgrid(fx, fy, indexing="ij")
        freq = np.sqrt(FX * FX + FY * FY)
        wavelength = np.where(freq > 0, 1.0 / np.where(freq > 0, freq, 1.0), np.inf)
        edges = sorted(float(e) for e in fourier_edges_um)
        band_masks: dict[str, np.ndarray] = {}
        bounds = [0.0, *edges, np.inf]
        for bi in range(len(bounds) - 1):
            lo, hi = bounds[bi], bounds[bi + 1]
            lbl = f"<{hi:g}um" if lo == 0.0 else (f">={lo:g}um" if np.isinf(hi) else f"{lo:g}-{hi:g}um")
            m = (wavelength >= lo) & (wavelength < hi) & (freq > 0)
            if np.any(m):
                band_masks[lbl] = m
        band_names = list(band_masks.keys())
        if not band_names:
            return skip("no non-empty Fourier wavelength bands for given grid spacing")

        def proj(mat_3d: np.ndarray, bname: str) -> np.ndarray:
            spec = np.fft.fft2(mat_3d, axes=(0, 1))
            spec = spec * band_masks[bname][:, :, None]
            return np.fft.ifft2(spec, axes=(0, 1)).real

        rsc_runs, rho_runs = [], []
        for _ in range(max(1, int(n_splits))):
            NA = rng.binomial(N_int, 0.5).astype(np.float64)
            NB = N_int.astype(np.float64) - NA
            A_g = np.sqrt(2.0 * NA)[order].reshape(nx, ny, n_genes)
            B_g = np.sqrt(2.0 * NB)[order].reshape(nx, ny, n_genes)
            A_g -= np.mean(A_g, axis=(0, 1), keepdims=True)
            B_g -= np.mean(B_g, axis=(0, 1), keepdims=True)
            r, rh = _band_project_and_score(Yh_grid, A_g, B_g, proj, band_names)
            rsc_runs.append(r)
            rho_runs.append(rh)

    elif mode == "diffusion":
        A_adj = _build_knn_graph(xy[:, :2], k_nn=k_nn, max_dist_um=max_dist_um)
        deg = np.asarray(A_adj.sum(axis=1)).ravel()
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        D_is = diags(inv_sqrt)
        S = 0.5 * (diags(np.ones(n_obs)) + D_is @ A_adj @ D_is)
        band_names = ["S16_coarse", "S8_minus_S16", "S4_minus_S8", "S2_minus_S4", "I_minus_S2"]

        def diff_bands(M: np.ndarray) -> dict[str, np.ndarray]:
            s2 = S @ (S @ M)
            s4 = S @ (S @ s2)
            s8 = s4.copy()
            for _ in range(4):
                s8 = S @ s8
            s16 = s8.copy()
            for _ in range(8):
                s16 = S @ s16
            return {
                "S16_coarse": s16,
                "S8_minus_S16": s8 - s16,
                "S4_minus_S8": s4 - s8,
                "S2_minus_S4": s2 - s4,
                "I_minus_S2": M - s2,
            }

        yh_b = diff_bands(Yh)
        rsc_runs, rho_runs = [], []
        for _ in range(max(1, int(n_splits))):
            NA = rng.binomial(N_int, 0.5).astype(np.float64)
            NB = N_int.astype(np.float64) - NA
            Am = np.log1p(2.0 * NA)
            Bm = np.log1p(2.0 * NB)
            Am -= np.mean(Am, axis=0, keepdims=True)
            Bm -= np.mean(Bm, axis=0, keepdims=True)
            a_b = diff_bands(Am)
            b_b = diff_bands(Bm)
            r_dict, rh_dict = {}, {}
            for bn in band_names:
                vm = float(np.sum(yh_b[bn] * yh_b[bn]))
                vr = float(np.sum(a_b[bn] * b_b[bn]))
                vaa = float(np.sum(a_b[bn] * a_b[bn]))
                vbb = float(np.sum(b_b[bn] * b_b[bn]))
                cv = 0.5 * (float(np.sum(yh_b[bn] * a_b[bn])) + float(np.sum(yh_b[bn] * b_b[bn])))
                dr = float(np.sqrt(max(vaa * vbb, 0.0)))
                rh_dict[bn] = float(vr / dr) if dr > 1e-12 else float("nan")
                r_dict[bn] = float(cv / np.sqrt(vm * vr)) if (vm > 1e-12 and vr > 1e-12) else float("nan")
            rsc_runs.append(r_dict)
            rho_runs.append(rh_dict)

    else:
        # Combinatorial graph-Laplacian bands (equal-size partitions of non-constant eigenvectors)
        A_adj = _build_knn_graph(xy[:, :2], k_nn=k_nn, max_dist_um=max_dist_um)
        if A_adj.nnz == 0:
            return skip("empty spatial graph: check max_dist_um or coordinates")
        L = csgraph.laplacian(A_adj.toarray(), normed=False)
        evals, evecs = np.linalg.eigh(L)
        non_const = evals > 1e-8
        U_nc = evecs[:, non_const]
        n_b = max(1, min(int(n_bands), U_nc.shape[1]))
        if n_b < 1:
            return skip("no non-constant Laplacian eigenvectors available")
        splits = np.array_split(np.arange(U_nc.shape[1]), n_b)
        band_bases = {f"band_{i + 1}": U_nc[:, idx] for i, idx in enumerate(splits) if idx.size > 0}
        band_names = list(band_bases.keys())

        def proj_lap(mat: np.ndarray, bname: str) -> np.ndarray:
            Q = band_bases[bname]
            return Q.T @ mat  # isometric coefficient projection (preserves inner products)

        rsc_runs, rho_runs = [], []
        for _ in range(max(1, int(n_splits))):
            NA = rng.binomial(N_int, 0.5).astype(np.float64)
            NB = N_int.astype(np.float64) - NA
            Am = np.log1p(2.0 * NA)
            Bm = np.log1p(2.0 * NB)
            Am -= np.mean(Am, axis=0, keepdims=True)
            Bm -= np.mean(Bm, axis=0, keepdims=True)
            r, rh = _band_project_and_score(Yh, Am, Bm, proj_lap, band_names)
            rsc_runs.append(r)
            rho_runs.append(rh)

    rsc_by_band = {}
    rho_by_band = {}
    for bn in band_names:
        rv = np.array([d[bn] for d in rsc_runs], dtype=np.float64)
        rhv = np.array([d[bn] for d in rho_runs], dtype=np.float64)
        rsc_by_band[bn] = float(np.nanmean(rv)) if np.any(np.isfinite(rv)) else float("nan")
        rho_by_band[bn] = float(np.nanmean(rhv)) if np.any(np.isfinite(rhv)) else float("nan")

    fin_rsc = [v for v in rsc_by_band.values() if np.isfinite(v)]
    return {
        "status": "ok",
        "mode": mode,
        "rsc_by_band": rsc_by_band,
        "reliability_by_band": rho_by_band,
        "rsc_coarse": rsc_by_band[band_names[0]],
        "rsc_fine": rsc_by_band[band_names[-1]],
        "rsc_mean": float(np.mean(fin_rsc)) if fin_rsc else float("nan"),
        "n_splits": int(max(1, int(n_splits))),
    }


def _eval_pair_g(
    src: np.ndarray,
    evl: np.ndarray,
    pred: np.ndarray,
    pairs: np.ndarray,
    diff_quantile: float,
) -> float:
    if pairs.shape[0] < 3:
        return float("nan")
    i_idx, j_idx = pairs[:, 0], pairs[:, 1]
    accs_m, accs_r, accs_b = [], [], []
    n_genes = src.shape[1]
    for g in range(n_genes):
        ds = src[i_idx, g] - src[j_idx, g]
        abs_ds = np.abs(ds)
        thr = float(np.quantile(abs_ds, diff_quantile))
        keep = abs_ds >= max(thr, 1e-12)
        if int(np.sum(keep)) < 2:
            continue
        de = evl[i_idx[keep], g] - evl[j_idx[keep], g]
        dp = pred[i_idx[keep], g] - pred[j_idx[keep], g]
        nz = np.abs(de) > 1e-12
        if int(np.sum(nz)) < 2:
            continue
        sign_e = np.sign(de[nz])
        sign_s = np.sign(ds[keep][nz])
        sign_p = np.sign(dp[nz])
        # Evaluation ties dropped; prediction ties scored incorrect (sign_p == 0 != sign_e).
        accs_m.append(float(np.mean(sign_p == sign_e)))
        accs_r.append(float(np.mean(sign_s == sign_e)))
        maj = 1.0 if float(np.mean(sign_s > 0)) >= 0.5 else -1.0
        accs_b.append(float(np.mean(maj == sign_e)))
    if not accs_m:
        return float("nan")
    am, ar, ab = float(np.mean(accs_m)), float(np.mean(accs_r)), float(np.mean(accs_b))
    if ar - ab <= 1e-12:
        return float("nan")
    return float((am - ab) / (ar - ab))


def normalized_pairwise_accuracy(
    counts_int: np.ndarray,
    y_pred: np.ndarray,
    *,
    regions: Sequence[Any] | None = None,
    n_splits: int = _thr("virtual_st", "rsc_n_splits"),
    diff_quantile: float = 0.75,
    max_pairs: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute ``stRSC`` normalized pairwise accuracy ``G`` on unmatched, matched, and within-region pairs."""
    N = np.asarray(counts_int, dtype=np.float64)
    Yp = np.asarray(y_pred, dtype=np.float64)
    if N.ndim != 2 or Yp.shape != N.shape or N.shape[0] < 6:
        return skip("need matching 2D arrays with >= 6 observations for normalized_pairwise_accuracy")
    if np.any(N < 0) or float(np.max(np.abs(N - np.round(N)))) > 1e-6:
        return skip("counts_int must contain non-negative integer molecule counts")
    N_int = np.rint(N).astype(np.int64)
    rng = np.random.default_rng(seed)
    n_obs = N_int.shape[0]

    # Pre-sample unmatched pairs
    n_p = min(int(max_pairs), n_obs * (n_obs - 1) // 2)
    i_u = rng.integers(0, n_obs, size=n_p)
    j_u = (i_u + rng.integers(1, n_obs, size=n_p)) % n_obs
    unmatched_pairs = np.column_stack([i_u, j_u])

    # Pre-build depth+expression matched pairs via nearest neighbors on log1p counts + log depth
    lib = np.log1p(np.sum(N_int, axis=1, keepdims=True).astype(np.float64))
    feat = np.hstack([np.log1p(N_int.astype(np.float64)), lib])
    nn = NearestNeighbors(n_neighbors=min(4, n_obs)).fit(feat).kneighbors(feat, return_distance=False)[:, 1]
    mp = np.column_stack([np.arange(n_obs), nn])
    if mp.shape[0] > n_p:
        mp = mp[rng.choice(mp.shape[0], size=n_p, replace=False)]

    reg_pairs = None
    if regions is not None:
        reg = np.asarray(regions).astype(str)
        if reg.size != n_obs:
            raise ValueError("regions length must match number of observations")
        same = reg[mp[:, 0]] == reg[mp[:, 1]]
        if int(np.sum(same)) >= 3:
            reg_pairs = mp[same]
        else:
            cand = []
            for r in np.unique(reg):
                idx = np.flatnonzero(reg == r)
                if idx.size >= 2:
                    a = rng.choice(idx, size=min(idx.size, 200), replace=False)
                    b = np.roll(a, 1)
                    cand.append(np.column_stack([a, b]))
            if cand:
                reg_pairs = np.vstack(cand)[:n_p]

    g_u, g_m, g_w = [], [], []
    for _ in range(max(1, int(n_splits))):
        NA = rng.binomial(N_int, 0.5).astype(np.float64)
        NB = N_int.astype(np.float64) - NA
        LA = np.log1p(2.0 * NA)
        LB = np.log1p(2.0 * NB)
        for src, evl in ((LA, LB), (LB, LA)):
            g_u.append(_eval_pair_g(src, evl, Yp, unmatched_pairs, diff_quantile))
            g_m.append(_eval_pair_g(src, evl, Yp, mp, diff_quantile))
            if reg_pairs is not None:
                g_w.append(_eval_pair_g(src, evl, Yp, reg_pairs, diff_quantile))

    def _mean(xs: list[float]) -> float:
        a = np.asarray(xs, dtype=np.float64)
        return float(np.nanmean(a)) if np.any(np.isfinite(a)) else float("nan")

    return {
        "status": "ok",
        "g_unmatched": _mean(g_u),
        "g_matched": _mean(g_m),
        "g_within_region": _mean(g_w) if reg_pairs is not None else float("nan"),
        "n_splits": int(max(1, int(n_splits))),
    }


def _mse_decomp(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    sections: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Partition total MSE into gene-mean MSE_mu and centered spatial MSE_delta."""
    if sections is None:
        mu_t = np.mean(Y_true, axis=0, keepdims=True)
        mu_p = np.mean(Y_pred, axis=0, keepdims=True)
        mse_mu = float(np.mean((mu_p - mu_t) ** 2))
        mse_delta = float(np.mean(((Y_pred - mu_p) - (Y_true - mu_t)) ** 2))
        return mse_mu + mse_delta, mse_mu, mse_delta
    tot_n = Y_true.size
    acc_mu, acc_d = 0.0, 0.0
    for s in np.unique(sections):
        m = sections == s
        yt, yp = Y_true[m], Y_pred[m]
        mu_t = np.mean(yt, axis=0, keepdims=True)
        mu_p = np.mean(yp, axis=0, keepdims=True)
        acc_mu += float(np.sum((mu_p - mu_t) ** 2))
        acc_d += float(np.sum(((yp - mu_p) - (yt - mu_t)) ** 2))
    mse_mu = acc_mu / float(tot_n)
    mse_delta = acc_d / float(tot_n)
    return mse_mu + mse_delta, mse_mu, mse_delta


def heldout_gene_control_ladder(
    Y_train: np.ndarray,
    Y_test: np.ndarray,
    Y_pred: np.ndarray,
    gene_embeddings: np.ndarray,
    *,
    gene_covariates: np.ndarray | None = None,
    test_sections: Sequence[Any] | None = None,
    ridge_alpha: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute Chen & Hicks (2026) held-out-gene MSE decomposition and causal control ladder.

    Compares ``Y_pred`` against a matched control ladder:
      * ``constant_zero`` baseline,
      * ``gaussian_random`` embedding Ridge (no-image),
      * ``identity_shuffled`` pretrained gene-embedding Ridge (preserves multiset + covariance),
      * ``no_image_mean_ridge`` (gene embeddings -> training-spot mean expression, broadcast),
      * optional ``genomic_covariate_ridge`` (log length, GC, biotype, etc.).
    """
    Ytr = np.asarray(Y_train, dtype=np.float64)
    Yte = np.asarray(Y_test, dtype=np.float64)
    Yp = np.asarray(Y_pred, dtype=np.float64)
    E = np.asarray(gene_embeddings, dtype=np.float64)
    if Ytr.ndim != 2 or Yte.ndim != 2 or Yp.shape != Yte.shape or E.ndim != 2:
        raise ValueError("Invalid array dimensions for heldout_gene_control_ladder")
    if E.shape[0] != Ytr.shape[1] or Yte.shape[1] != Ytr.shape[1]:
        raise ValueError("gene_embeddings rows must match gene counts across Y_train/Y_test/Y_pred")
    if Ytr.shape[1] < 4:
        return skip("need at least 4 genes for heldout_gene_control_ladder")

    sec = None if test_sections is None else np.asarray(test_sections).astype(str)
    if sec is not None and sec.size != Yte.shape[0]:
        raise ValueError("test_sections length must match Y_test rows")

    rng = np.random.default_rng(seed)
    n_test, n_genes = Yte.shape
    train_gene_means = np.mean(Ytr, axis=0)
    # 50/50 gene split inside the supplied held-out evaluation block to fit Ridge controls cleanly
    perm = rng.permutation(n_genes)
    half = max(2, n_genes // 2)
    fit_idx, eval_idx = perm[:half], perm[half:]

    def _fit_mean_ridge(X_emb: np.ndarray) -> np.ndarray:
        reg = Ridge(alpha=float(ridge_alpha)).fit(X_emb[fit_idx], train_gene_means[fit_idx])
        pred_g = np.clip(reg.predict(X_emb[eval_idx]), 0.0, None)
        return np.tile(pred_g[None, :], (n_test, 1))

    yt_ev = Yte[:, eval_idx]
    yp_ev = Yp[:, eval_idx]
    pred_mean_ridge = _fit_mean_ridge(E)
    pred_shuf = _fit_mean_ridge(E[rng.permutation(n_genes)])
    E_rand = rng.normal(0.0, max(float(np.std(E)), 1e-6), size=E.shape)
    pred_rand = _fit_mean_ridge(E_rand)
    pred_zero = np.zeros_like(yt_ev)

    mse_tot_p, mse_mu_p, mse_d_p = _mse_decomp(yt_ev, yp_ev, sec)
    mse_tot_s, mse_mu_s, mse_d_s = _mse_decomp(yt_ev, pred_shuf, sec)
    mse_tot_r, mse_mu_r, mse_d_r = _mse_decomp(yt_ev, pred_rand, sec)
    mse_tot_m, mse_mu_m, mse_d_m = _mse_decomp(yt_ev, pred_mean_ridge, sec)
    mse_tot_z, mse_mu_z, mse_d_z = _mse_decomp(yt_ev, pred_zero, sec)

    d_tot = mse_tot_r - mse_tot_p
    d_mu = mse_mu_r - mse_mu_p
    d_delta = mse_d_r - mse_d_p
    mean_dom = float(d_mu / d_tot) if abs(d_tot) > 1e-12 else float("nan")
    mu_red_frac = float(d_mu / mse_mu_r) if mse_mu_r > 1e-12 else float("nan")
    delta_red_frac = float(d_delta / mse_d_r) if mse_d_r > 1e-12 else float("nan")

    # Full-matrix PCC retained by no-image mean-only Ridge vs model prediction
    pcc_pred = _pearson_1d(yt_ev.ravel(), yp_ev.ravel())
    pcc_mean_only = _pearson_1d(yt_ev.ravel(), pred_mean_ridge.ravel())
    pcc_shuf = _pearson_1d(yt_ev.ravel(), pred_shuf.ravel())
    gain_retained = (
        float((pcc_mean_only - pcc_shuf) / (pcc_pred - pcc_shuf))
        if np.isfinite(pcc_pred) and np.isfinite(pcc_mean_only) and np.isfinite(pcc_shuf)
        and (pcc_pred - pcc_shuf) > 1e-12
        else float("nan")
    )

    out: dict[str, Any] = {
        "status": "ok",
        "mse_total_pred": mse_tot_p,
        "mse_mu_pred": mse_mu_p,
        "mse_delta_pred": mse_d_p,
        "mse_total_random": mse_tot_r,
        "mse_total_identity_shuffled": mse_tot_s,
        "mse_total_no_image_mean_ridge": mse_tot_m,
        "mse_total_constant_zero": mse_tot_z,
        "mse_mu_random": mse_mu_r,
        "mse_delta_random": mse_d_r,
        "mean_dominance_frac": mean_dom,
        "mse_mu_reduction_frac": mu_red_frac,
        "mse_delta_reduction_frac": delta_red_frac,
        "full_matrix_pcc_pred": pcc_pred,
        "full_matrix_pcc_no_image_mean_ridge": pcc_mean_only,
        "full_matrix_pcc_identity_shuffled": pcc_shuf,
        "mean_only_pcc_gain_retained": gain_retained,
        "n_eval_genes": int(eval_idx.size),
        "section_centered": sec is not None,
    }
    if gene_covariates is not None:
        Gcov = np.asarray(gene_covariates, dtype=np.float64)
        if Gcov.ndim != 2 or Gcov.shape[0] != n_genes:
            raise ValueError("gene_covariates rows must match gene count")
        pred_cov = _fit_mean_ridge(Gcov)
        out["mse_total_genomic_covariate_ridge"], _, _ = _mse_decomp(yt_ev, pred_cov, sec)
        out["full_matrix_pcc_genomic_covariate_ridge"] = _pearson_1d(yt_ev.ravel(), pred_cov.ravel())
    return out
