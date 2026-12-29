"""Machine-readable metric directionality, anti-Goodhart pairing, and spatial-proteomics QC metrics.

Follows the registry discipline of ``theislab/sprotmetrics`` (MIT / BSD-3-Clause): descriptive and
ambiguous metrics are refused as ranking objectives, every metric can emit dual ``*_qc_pass`` keys
alongside descriptive ``qc_pass_rate``, and spatial-proteomics QC metrics pair containment with
spillover so trivial whole-image masks cannot game a single score.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from ._validate import skip

__all__ = [
    "MetricDirection",
    "MetricStrength",
    "MetricInfo",
    "is_rankable_direction",
    "evaluate_with_qc_pass",
    "protein_qc_metrics",
]


class MetricDirection(str, Enum):
    """Optimization direction for a benchmark metric."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    NONE = "none"
    AMBIGUOUS = "ambiguous"


class MetricStrength(str, Enum):
    """Evidence strength classification distinguishing core ranking metrics from weak diagnostics."""

    STRONG = "strong"
    WEAK = "weak"
    DESCRIPTIVE = "descriptive"


@dataclass(frozen=True)
class MetricInfo:
    """Machine-readable metadata describing one evaluation metric."""

    name: str
    direction: MetricDirection
    strength: MetricStrength
    range_str: str
    paired_guard: str | None
    description: str


def is_rankable_direction(direction: MetricDirection | str) -> bool:
    """Return True only when a metric has an unambiguous ranking direction.

    Refuses ``MetricDirection.NONE`` and ``MetricDirection.AMBIGUOUS`` so descriptive counts
    (``n_cells``, ``qc_pass_rate``, ``area``) or ambiguous statistics (``median_marker_cv``)
    cannot be silently emitted as ``maximize`` objectives.
    """
    val = direction.value if isinstance(direction, MetricDirection) else str(direction).strip().lower()
    return val in (MetricDirection.MAXIMIZE.value, MetricDirection.MINIMIZE.value)


def evaluate_with_qc_pass(
    metric_fn: Callable[..., dict[str, Any]],
    *args: Any,
    qc_mask: np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate a metric function on all cells and on a ``qc_mask`` subset with dual reporting.

    Appends ``<key>_qc_pass`` for every numeric scalar returned on the ``qc_mask`` call, plus
    ``qc_pass_rate`` (tagged as ``MetricDirection.NONE`` so it is never ranked directly).
    """
    mask = np.asarray(qc_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError(f"qc_mask must be 1D, got shape {mask.shape}")
    if mask.size == 0 or not np.any(mask):
        return skip("empty qc_mask: no cells passed QC for dual reporting")

    full_res = metric_fn(*args, **kwargs)
    qc_args = tuple(
        (a[mask] if hasattr(a, "__len__") and not isinstance(a, (str, bytes, dict)) and len(a) == mask.size
         else a)
        for a in args
    )
    qc_kwargs = {
        k: (v[mask] if hasattr(v, "__len__") and not isinstance(v, (str, bytes, dict)) and len(v) == mask.size
            else v)
        for k, v in kwargs.items()
    }
    qc_res = metric_fn(*qc_args, **qc_kwargs)

    out = dict(full_res)
    out["qc_pass_rate"] = float(np.mean(mask))
    out["n_qc_pass"] = int(np.sum(mask))
    if isinstance(qc_res, dict) and qc_res.get("status") == "ok":
        for k, v in qc_res.items():
            if k in ("status", "reason", "directions", "anti_goodhart_pair"):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                out[f"{k}_qc_pass"] = float(v)
        out["qc_pass_status"] = "ok"
    else:
        reason = qc_res.get("reason", "qc subset skipped") if isinstance(qc_res, dict) else "unknown"
        out["qc_pass_status"] = f"skipped: {reason}"
    return out


def _otsu_threshold(values: np.ndarray, n_bins: int = 64) -> float:
    """Compute Otsu between-class variance threshold (prevalence-invariant marker positivity)."""
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo < 1e-12:
        return lo
    hist, edges = np.histogram(values, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = float(np.sum(hist)) - w1
    m1 = np.cumsum(hist * centers)
    total_m = float(m1[-1])
    valid = (w1 > 0) & (w2 > 0)
    if not np.any(valid):
        return float(np.median(values))
    mu1 = m1[valid] / w1[valid]
    mu2 = (total_m - m1[valid]) / w2[valid]
    bcv = w1[valid] * w2[valid] * (mu1 - mu2) ** 2
    idx = int(np.flatnonzero(valid)[int(np.argmax(bcv))])
    return float(centers[idx])


def _ols_r2(y: np.ndarray, x: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom_x = float(np.dot(xc, xc))
    denom_y = float(np.dot(yc, yc))
    if denom_x < 1e-12 or denom_y < 1e-12:
        return float("nan")
    beta = float(np.dot(xc, yc)) / denom_x
    resid = yc - beta * xc
    return float(np.clip(1.0 - float(np.dot(resid, resid)) / denom_y, 0.0, 1.0))


def protein_qc_metrics(
    intensity: np.ndarray,
    cell_types: np.ndarray,
    xy: np.ndarray,
    *,
    cell_area: np.ndarray | None = None,
    nuclear_intensity: np.ndarray | None = None,
    k: int = 6,
    min_cells: int = 20,
) -> dict[str, Any]:
    """Compute directional spatial-proteomics QC metrics with anti-Goodhart guards.

    Adapted from ``theislab/sprotmetrics`` (MIT / BSD-3-Clause): pairs
    ``nuclear_signal_containment`` with ``spillover_ratio`` (1.0 = no bleed) and guards
    ``normalized_total_cv`` against near-zero-mean explosions on per-marker z-score tables.
    """
    X = np.asarray(intensity, dtype=np.float64)
    ct = np.asarray(cell_types).astype(str)
    coords = np.asarray(xy, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
        return skip("intensity must be a 2D matrix with >= 3 cells and >= 1 marker")
    if ct.shape[0] != X.shape[0] or coords.shape[0] != X.shape[0] or coords.shape[1] < 2:
        raise ValueError("cell_types and xy must align with intensity rows (and xy must have >= 2 cols)")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(coords[:, :2]))):
        raise ValueError("intensity and xy must be finite")

    n_cells, n_markers = X.shape
    kk = min(max(1, int(k)) + 1, n_cells)
    nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(
        coords[:, :2], return_distance=False
    )[:, 1:]

    # Spillover ratio: negative cells touching >=1 positive cell vs negative cells far from positives.
    # Define positive cells per marker as > 75th percentile (and > median when tied).
    spill_ratios: list[float] = []
    uniq_ct, ct_cnt = np.unique(ct, return_counts=True)
    has_supported_types = bool(np.any(ct_cnt >= max(1, int(min_cells))))
    if has_supported_types:
        for m in range(n_markers):
            col = X[:, m]
            if float(np.std(col)) < 1e-12:
                continue
            thr = _otsu_threshold(col)
            pos = col > thr
            if int(np.sum(pos)) < 3 or int(np.sum(~pos)) < 6:
                continue
            touches_pos = np.any(pos[nn_idx], axis=1)
            neg_touch = (~pos) & touches_pos
            neg_far = (~pos) & (~touches_pos)
            if int(np.sum(neg_touch)) < 2 or int(np.sum(neg_far)) < 2:
                continue
            m_touch = float(np.mean(col[neg_touch]))
            m_far = float(np.mean(col[neg_far]))
            if abs(m_far) > 1e-12 and m_far >= 0.0:
                spill_ratios.append(m_touch / m_far)
    spillover_ratio = float(np.median(spill_ratios)) if spill_ratios else float("nan")

    # Nuclear signal containment (paired with spillover_ratio to block whole-image mask gaming)
    nuc_containment = float("nan")
    if nuclear_intensity is not None:
        N = np.asarray(nuclear_intensity, dtype=np.float64)
        if N.shape != X.shape:
            raise ValueError(f"nuclear_intensity shape {N.shape} must match intensity shape {X.shape}")
        if not np.all(np.isfinite(N)):
            raise ValueError("nuclear_intensity must be finite")
        tot_sig = float(np.sum(np.maximum(X, 0.0)))
        if tot_sig > 1e-12:
            nuc_containment = float(np.clip(np.sum(np.maximum(N, 0.0)) / tot_sig, 0.0, 1.0))

    # Variance explained by cell area covariate
    cov_mean = float("nan")
    cov_max = float("nan")
    if cell_area is not None:
        area = np.asarray(cell_area, dtype=np.float64).ravel()
        if area.size != n_cells:
            raise ValueError(f"cell_area length {area.size} must match n_cells {n_cells}")
        if not np.all(np.isfinite(area)):
            raise ValueError("cell_area must be finite")
        r2s = [_ols_r2(X[:, m], area) for m in range(n_markers)]
        r2s_fin = [v for v in r2s if np.isfinite(v)]
        if r2s_fin:
            cov_mean = float(np.mean(r2s_fin))
            cov_max = float(np.max(r2s_fin))

    # Mean-variance correlation across markers
    means = np.mean(X, axis=0)
    variances = np.var(X, axis=0)
    if n_markers >= 3 and float(np.std(means)) > 1e-12 and float(np.std(variances)) > 1e-12:
        mv_r = float(spearmanr(means, variances).statistic)
        mean_var_corr = mv_r if np.isfinite(mv_r) else float("nan")
    else:
        mean_var_corr = float("nan")

    # Marker variance evenness (normalized Shannon entropy over per-marker variances)
    var_sum = float(np.sum(variances))
    if n_markers >= 2 and var_sum > 1e-12:
        p = variances / var_sum
        p_pos = p[p > 0]
        marker_var_evenness = float(-np.sum(p_pos * np.log(p_pos)) / np.log(n_markers))
    elif n_markers == 1 and var_sum > 1e-12:
        marker_var_evenness = 1.0
    else:
        marker_var_evenness = float("nan")

    # Normalized total CV with anti-explosion guard for zero-centered (e.g. z-score) tables
    row_totals = np.sum(X, axis=1)
    mean_tot = float(np.mean(row_totals))
    if abs(mean_tot) < 1e-6:
        norm_total_cv = float("nan")
        cv_guard = True
    else:
        norm_total_cv = float(np.std(row_totals) / abs(mean_tot))
        cv_guard = False

    directions = {
        "spillover_ratio": MetricDirection.MINIMIZE.value,
        "nuclear_signal_containment": MetricDirection.MAXIMIZE.value,
        "variance_explained_by_covariate": MetricDirection.MINIMIZE.value,
        "max_marker_variance_explained_by_covariate": MetricDirection.MINIMIZE.value,
        "mean_variance_correlation": MetricDirection.MINIMIZE.value,
        "marker_variance_evenness": MetricDirection.MAXIMIZE.value,
        "normalized_total_cv": MetricDirection.MINIMIZE.value,
        "n_cells": MetricDirection.NONE.value,
        "n_markers": MetricDirection.NONE.value,
    }
    return {
        "status": "ok",
        "spillover_ratio": spillover_ratio,
        "nuclear_signal_containment": nuc_containment,
        "variance_explained_by_covariate": cov_mean,
        "max_marker_variance_explained_by_covariate": cov_max,
        "mean_variance_correlation": mean_var_corr,
        "marker_variance_evenness": marker_var_evenness,
        "normalized_total_cv": norm_total_cv,
        "cv_near_zero_mean_guard": cv_guard,
        "n_cells": int(n_cells),
        "n_markers": int(n_markers),
        "n_markers_spillover": int(len(spill_ratios)),
        "anti_goodhart_pair": "Read nuclear_signal_containment jointly with spillover_ratio (minimize).",
        "directions": directions,
    }
