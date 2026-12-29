"""Conformal prediction sets, calibration error and conformal novelty p-values for cell-type annotation.

Distribution-free, model-agnostic typing uncertainty (set size 1 = confident, >1 = ambiguous, 0 = novel), the
calibration check that comes before reading an annotator's probabilities as probabilities (ECE), and novelty
p-values in the reference's feature space.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._hierarchy import validate_hierarchy
from ._utils import _dense
from ._validate import check_labels, skip
from .thresholds import value as _thr

__all__ = [
    "conformal_prediction_sets",
    "ontology_fallback_conformal",
    "calibration_error",
    "conformal_novelty",
    "multiclass_brier_score",
    "binary_top1_brier",
    "risk_coverage_aurc",
    "smooth_ece",
    "signed_calibration_bias",
    "top1_brier_skill_score",
    "multiclass_brier_skill_score",
]
_MIN_CAL = _thr("conformal", "min_class_calibration")
_EMBED_Q = _thr("conformal", "clustered_quantiles")


def _qhat(scores, alpha):
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha)) / n empirical quantile (capped at the max)."""
    n = len(scores)
    if n == 0:
        return float("nan")                                       # no calibration: no threshold
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _clustered_thresholds(s_cal, y_cal, classes, alpha, n_clusters, frac_clustering, seed):
    """Clustered conformal (Ding et al. 2023, arXiv 2306.09335, s. 3), written from the paper.

    Each class's calibration scores are split: a ``frac_clustering`` share embeds the class as its score
    quantiles at ``_EMBED_Q`` + {1 - alpha}; classes with fewer than n_alpha = 1/min(alpha, 0.1) - 1
    clustering scores go to the null cluster (-1). Weighted k-means (weight = sqrt(count)) groups the
    embedded classes; each cluster's threshold is the conformal quantile of its pooled held-out scores, the
    null cluster's the marginal one over all held-out scores. Defaults: n_min = rarest class count,
    n~ = max(n_min, n_alpha), K = classes with >= n~ cells, gamma = K / (75 + K), M = floor(gamma n~ / 2).
    """
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(seed)
    n_alpha = int(np.ceil(1 / min(alpha, 0.1) - 1))
    counts = {c: int((y_cal == c).sum()) for c in classes}
    present = [c for c in classes if counts[c] > 0]
    n_tilde = max(min(counts[c] for c in present), n_alpha)
    k_big = sum(counts[c] >= n_tilde for c in present)
    gamma = k_big / (75 + k_big) if frac_clustering is None else float(frac_clustering)
    m = int(np.floor(gamma * n_tilde / 2)) if n_clusters is None else int(n_clusters)

    is_clu = np.zeros(len(y_cal), bool)
    for c in present:
        idx = rng.permutation(np.flatnonzero(y_cal == c))
        is_clu[idx[: int(np.floor(gamma * len(idx)))]] = True
    levels = [*_EMBED_Q, 1 - alpha]
    emb, w, embedded = [], [], []
    for c in present:
        sc = np.sort(s_cal[is_clu & (y_cal == c)])
        n = len(sc)
        if n < n_alpha:
            continue
        emb.append([np.quantile(sc, min(1.0, np.ceil((n + 1) * t) / n), method="higher") for t in levels])
        w.append(np.sqrt(n))
        embedded.append(c)
    cluster = {c: -1 for c in classes}
    m = min(max(m, 1), len(embedded))
    if m >= 1:
        km = KMeans(n_clusters=m, n_init=10, random_state=seed).fit(np.array(emb), sample_weight=np.array(w))
        cluster.update({c: int(k) for c, k in zip(embedded, km.labels_)})
    held = ~is_clu
    q_null = _qhat(s_cal[held], alpha)
    q_of = {k: _qhat(s_cal[held & np.isin(y_cal, [c for c in embedded if cluster[c] == k])], alpha)
            for k in set(cluster.values()) - {-1}}
    thr = {c: (q_null if cluster[c] == -1 or np.isnan(q_of[cluster[c]]) else q_of[cluster[c]]) for c in classes}
    return thr, cluster


# --------------------------------------------------------------------------- #
# Conformal prediction sets (catalog s3d) - distribution-free typing uncertainty
# --------------------------------------------------------------------------- #
def conformal_prediction_sets(proba_query, classes, proba_cal, y_cal, alpha: float = _thr("conformal", "alpha"),
                              class_conditional: bool | str = False,
                              hierarchy: dict | None = None, y_query=None, *, n_clusters: int | None = None,
                              frac_clustering: float | None = None, seed: int = 0) -> dict:
    """Distribution-free conformal prediction sets for cell-type annotation.

    Catalog s3d "conformal set size", the cleanest reference-free formalization of abstention.
    Model-agnostic: bring any annotator's per-cell class-probability matrix (RCTD weights,
    SingleR/CellTypist/scANVI posteriors, marker-score softmax). Split-conformal LAC: the
    calibration nonconformity is ``s = 1 - p(true class)``; the (1-alpha) quantile ``qhat`` sets
    the inclusion threshold and the query set is ``C(x) = {y : p(x)_y >= 1 - qhat}``. Set size
    **1 = confident, >1 = ambiguous, 0 = novel/OOD**, with the finite-sample guarantee
    ``P(true in C(x)) >= 1 - alpha`` **provided calibration and query are exchangeable**. On
    native spatial data calibrated against a dissociated reference, exchangeability is broken by
    platform shift, so the nominal coverage is approximate (recalibrate on a small platform-matched
    labeled subset, e.g. protein-confirmed cells) - the set SIZE stays a valid relative uncertainty.
    An empty set is a weak novelty signal: under depth shift it also empties for known types; use
    :func:`conformal_novelty` for a novelty test with FDR control. Depends on numpy (k-means: sklearn).

    Parameters
    ----------
    proba_query : array-like, shape (n_q, K)
        Query class probabilities.
    classes : array-like, shape (K,)
        Labels matching the probability columns.
    proba_cal : array-like, shape (n_c, K)
        Calibration probabilities.
    y_cal : array-like, shape (n_c,)
        True labels of the calibration cells.
    alpha : float
        Miscoverage rate (target coverage 1 - alpha).
    class_conditional : bool or "clustered"
        False: one marginal threshold. True: per-true-class (Mondrian) thresholds, recommended when every
        class has enough calibration cells (a class with fewer than ``min_class_calibration`` uses the
        marginal one); marginal conformal silently under-covers hard rare types. ``"clustered"``: clustered
        Mondrian conformal (Ding et al. 2023), which pools classes with similar score distributions - the
        choice when many classes have few calibration cells each.
    hierarchy : dict, optional
        ``{leaf: parent}`` map; also returns lineage-collapsed sets (scConform's ontology idea: an ambiguous
        SUBTYPE set becomes a confident LINEAGE call).
    y_query : array-like, optional
        True query labels; also returns empirical coverage, per-type coverage and CovGap.
    n_clusters, frac_clustering : int, float, optional
        Clustered mode only: number of clusters and share of each class's calibration cells used to embed
        it. None = Ding et al.'s heuristic (see ``_clustered_thresholds``).
    seed : int
        Clustered mode only: the clustering split and k-means seed.

    Returns
    -------
    dict
        ``{status, sets, set_size, summary, [clusters], [collapsed_sets, pct_ambiguous_one_parent],
        [coverage, per_type_coverage, covgap]}``. ``clusters`` maps each class to its cluster (-1 = null
        cluster, marginal threshold). ``covgap`` = mean over the query's true types of
        ``|coverage_y - (1 - alpha)|`` (Ding et al. 2023 CovGap, as a fraction, not x100). An empty
        calibration set is a skip (no threshold can be set).
    """
    if class_conditional not in (False, True, "clustered"):
        raise ValueError(f"class_conditional must be False, True or 'clustered', got {class_conditional!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if frac_clustering is not None and not 0.0 < frac_clustering < 1.0:
        raise ValueError(f"frac_clustering must be in (0, 1), got {frac_clustering}")
    if n_clusters is not None and n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
    validate_hierarchy(hierarchy)
    if len(y_cal) == 0:
        return skip("empty calibration set: conformal sets need calibration probabilities and true labels")
    proba_query = np.asarray(proba_query, dtype=float)
    proba_cal = np.asarray(proba_cal, dtype=float)
    classes = np.asarray([str(c) for c in classes])
    if len(classes) == 0 or len(set(classes)) != len(classes):
        raise ValueError("classes must be non-empty with unique names")
    y_cal = check_labels(y_cal)
    if (proba_query.ndim != 2 or proba_cal.ndim != 2 or proba_query.shape[1] != len(classes)
            or proba_cal.shape != (len(y_cal), len(classes))):
        raise ValueError(f"proba_query {proba_query.shape} and proba_cal {proba_cal.shape} must match "
                         f"len(y_cal)={len(y_cal)} and len(classes)={len(classes)}")
    if not (np.all(np.isfinite(proba_query)) and np.all(np.isfinite(proba_cal))):
        raise ValueError("proba_query and proba_cal must be finite (no NaN or infinite values)")
    if (proba_query < 0).any() or (proba_cal < 0).any():
        raise ValueError("proba_query and proba_cal must be non-negative")
    missing_cal = sorted(set(y_cal) - set(classes))
    if missing_cal:
        raise ValueError(f"y_cal labels not in classes: {missing_cal[:5]}")
    cls_idx = {c: j for j, c in enumerate(classes)}

    true_col = np.array([cls_idx[c] for c in y_cal])
    s_cal = 1.0 - proba_cal[np.arange(len(y_cal)), true_col]

    clusters = None
    if class_conditional == "clustered":
        thr, clusters = _clustered_thresholds(s_cal, y_cal, classes, alpha, n_clusters, frac_clustering, seed)
    elif class_conditional:
        thr = {c: (_qhat(s_cal[y_cal == c], alpha) if (y_cal == c).sum() >= _MIN_CAL else _qhat(s_cal, alpha))
               for c in classes}
    if class_conditional:
        incl_thresh = np.array([1.0 - thr[c] for c in classes])      # per-class inclusion threshold
        include = proba_query >= incl_thresh[None, :]
    else:
        include = proba_query >= (1.0 - _qhat(s_cal, alpha))

    sets = [[classes[j] for j in np.where(include[i])[0]] for i in range(include.shape[0])]
    size = include.sum(axis=1)
    out = {
        "status": "ok", "sets": sets, "set_size": size,
        "summary": {
            "mean_set_size": float(size.mean()) if size.size else float("nan"),
            "pct_singleton": float((size == 1).mean()) if size.size else float("nan"),
            "pct_ambiguous": float((size > 1).mean()) if size.size else float("nan"),
            "pct_empty_novel": float((size == 0).mean()) if size.size else float("nan"),
            "alpha": alpha, "class_conditional": class_conditional,
        },
    }
    if clusters is not None:
        out["clusters"] = clusters
    if hierarchy is not None:
        collapsed = [sorted({hierarchy.get(x, x) for x in s}) for s in sets]
        out["collapsed_sets"] = collapsed
        amb = size > 1
        out["pct_ambiguous_one_parent"] = float(
            sum(1 for i in range(len(sets)) if amb[i] and len(collapsed[i]) == 1) / max(1, amb.sum()))
    if y_query is not None:
        y_query = check_labels(y_query)
        if len(y_query) != len(sets):
            raise ValueError(f"y_query ({len(y_query)}) and proba_query ({len(sets)}) must have the same length")
        covered = np.array([y_query[i] in sets[i] for i in range(len(sets))], dtype=bool)
        out["coverage"] = float(covered.mean()) if covered.size else float("nan")
        out["per_type_coverage"] = {
            c: float(np.mean([y_query[i] in sets[i] for i in np.where(y_query == c)[0]]))
            for c in np.unique(y_query)}
        out["covgap"] = (float(np.mean([abs(v - (1 - alpha)) for v in out["per_type_coverage"].values()]))
                         if out["per_type_coverage"] else float("nan"))
    return out


# --------------------------------------------------------------------------- #
# Calibration error (ROADMAP #24) - is the annotator's confidence a probability?
# --------------------------------------------------------------------------- #
def _binned_gap(conf, hit, n_bins):
    """sum_b |B_b|/n * |mean(hit in b) - mean(conf in b)| over equal-width (lo, hi] bins (0 joins bin 0)."""
    b = np.searchsorted(np.linspace(0, 1, n_bins + 1)[1:-1], conf, side="left")
    n = np.bincount(b, minlength=n_bins)
    ok = n > 0
    acc = np.bincount(b, weights=hit, minlength=n_bins)[ok] / n[ok]
    cf = np.bincount(b, weights=conf, minlength=n_bins)[ok] / n[ok]
    return float(np.sum(n[ok] / len(conf) * np.abs(acc - cf)))


def calibration_error(proba, classes, y_true, *, n_bins: int = _thr("conformal", "ece_n_bins")) -> dict:
    """Measure the expected calibration error (ECE) of an annotator's class probabilities.

    Check this before reading a native confidence (a softmax, an RCTD weight) as a probability. ECE (Guo et
    al. 2017, arXiv 1706.04599) bins the top-label confidence into ``n_bins`` equal-width bins and averages
    ``|accuracy - mean confidence|`` per bin, weighted by the bin's share of cells. Class-wise ECE (Kull et
    al. 2019) does the same one-vs-rest for every class's probability column and averages over classes, so
    it also sees miscalibration of the non-top classes and of rare types. Both are 0 for a calibrated
    annotator and grow with over- or under-confidence; both need true labels.

    Parameters
    ----------
    proba : array-like, shape (n, K)
        Class probabilities.
    classes : array-like, shape (K,)
        Labels matching the probability columns.
    y_true : array-like, shape (n,)
        True labels; every one must be in ``classes``.
    n_bins : int
        Number of equal-width confidence bins (Guo et al. use 15).

    Returns
    -------
    dict
        ``{status, ece, classwise_ece, per_class_ece, accuracy, mean_confidence, n}``; no cells is a skip.
        Bins are (lo, hi], as in sklearn's ``calibration_curve``.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if len(y_true) == 0:
        return skip("no cells: calibration error needs probabilities and true labels")
    y = check_labels(y_true)
    classes = np.asarray([str(c) for c in classes])
    if len(classes) == 0 or len(set(classes)) != len(classes):
        raise ValueError("classes must be non-empty with unique names")
    missing = sorted(set(y) - set(classes))
    if missing:
        raise ValueError(f"y_true labels not in classes: {missing[:5]}")
    P = np.asarray(proba, dtype=float)
    if P.ndim != 2 or P.shape != (len(y), len(classes)):
        raise ValueError(f"proba {P.shape} must have shape (len(y_true)={len(y)}, len(classes)={len(classes)})")
    if not np.all(np.isfinite(P)) or (P < 0).any() or (P > 1.0 + 1e-6).any():
        raise ValueError("proba must be finite and in [0, 1]")
    top = P.argmax(1)
    conf = P[np.arange(len(y)), top]
    hit = (classes[top] == y).astype(float)
    per = {c: _binned_gap(P[:, k], (y == c).astype(float), n_bins) for k, c in enumerate(classes)}
    return {"status": "ok", "ece": _binned_gap(conf, hit, n_bins), "classwise_ece": float(np.mean(list(per.values()))),
            "per_class_ece": per, "accuracy": float(hit.mean()), "mean_confidence": float(conf.mean()),
            "n": int(len(y))}


def _prepare_multiclass_probs(y_true, probs, classes=None) -> tuple[np.ndarray, np.ndarray]:
    """Validate multiclass probabilities and align ground truth into ``(P, Y)`` arrays."""
    if probs is None:
        raise ValueError("probs must not be None; use top-1 confidence helpers for 1D confidence")

    y_raw = np.asarray(y_true)
    y = check_labels(y_true)
    df_cols = [str(c) for c in probs.columns] if hasattr(probs, "columns") else None
    P = np.asarray(probs, dtype=float)
    if P.ndim != 2 or P.shape[0] != len(y) or P.shape[1] < 1:
        raise ValueError(f"probs {P.shape} must be a 2D matrix with {len(y)} rows and >= 1 class column")
    if not np.all(np.isfinite(P)) or (P < 0).any() or (P > 1.0 + 1e-6).any():
        raise ValueError("probs must be finite and in [0, 1]")

    if classes is None:
        if df_cols is not None:
            classes_arr = np.asarray(df_cols, dtype=str)
        elif len(y_raw) > 0 and np.issubdtype(y_raw.dtype, np.integer) and int(y_raw.min()) >= 0 and int(y_raw.max()) < P.shape[1]:
            classes_arr = np.asarray([str(i) for i in range(P.shape[1])], dtype=str)
        else:
            raise ValueError(
                "classes must be provided when probs has no column names and y_true is not integer indices 0..K-1"
            )
    else:
        classes_arr = np.asarray([str(c) for c in classes], dtype=str)
        if df_cols is not None and df_cols != list(classes_arr):
            raise ValueError("probs DataFrame columns do not match classes")

    if len(classes_arr) != P.shape[1] or len(set(classes_arr)) != len(classes_arr):
        raise ValueError("classes must be unique and match probs.shape[1]")
    missing = sorted(set(y) - set(classes_arr))
    if missing:
        raise ValueError(f"y_true labels not in classes: {missing[:5]}")

    cls_idx = {c: j for j, c in enumerate(classes_arr)}
    Y = np.zeros_like(P, dtype=float)
    if len(y) > 0:
        Y[np.arange(len(y)), [cls_idx[c] for c in y]] = 1.0
    return P, Y


def _validate_top1_confidence(y_true, y_pred, confidence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate equal-length 1D labels and confidence values in ``[0, 1]``."""
    truth = check_labels(y_true)
    pred = check_labels(y_pred)
    conf = np.asarray(confidence, dtype=float)
    if conf.ndim != 1 or len(truth) != len(pred) or len(conf) != len(truth):
        raise ValueError(
            f"y_true ({len(truth)}), y_pred ({len(pred)}), and confidence ({conf.shape}) must be 1D of equal length"
        )
    if not np.all(np.isfinite(conf)) or (conf < 0).any() or (conf > 1.0 + 1e-6).any():
        raise ValueError("confidence must be finite and in [0, 1]")
    return truth, pred, conf


def multiclass_brier_score(y_true, probs, classes=None, *, normalize: bool = True) -> float:
    """Compute the multiclass Brier score over full class probability vectors.

    Computes ``mean(sum_k (P_ik - Y_ik)^2)`` where ``Y`` is the one-hot ground-truth matrix.
    Raw multiclass Brier lies in ``[0, 2]`` (0 = perfect, 2 = maximally wrong); when
    ``normalize=True`` (default), the score is divided by 2 so it lies in ``[0, 1]`` and matches
    binary Brier score for ``K=2``.

    Unlike :func:`binary_top1_brier`, this requires full ``(n, K)`` class probabilities and
    raises ``ValueError`` if ``probs`` is ``None`` or if ``y_true`` labels do not align with
    ``classes`` (never leaving all-zero one-hot rows).

    Parameters
    ----------
    y_true : array-like, shape (n,)
        Ground-truth labels.
    probs : array-like or DataFrame, shape (n, K)
        Predicted class probabilities. Must not be ``None``.
    classes : array-like, shape (K,), optional
        Class names matching the columns of ``probs``. If ``None``, inferred from
        ``probs.columns`` (when ``probs`` is a DataFrame) or ``0..K-1`` when ``y_true`` holds
        integer class indices.
    normalize : bool, default True
        If ``True``, divide by 2 so the score lies in ``[0, 1]``; if ``False``, return the raw
        ``[0, 2]`` multiclass Brier score.

    Returns
    -------
    float
        Multiclass Brier score (``[0, 1]`` when ``normalize=True``, ``[0, 2]`` when ``False``).
    """
    P, Y = _prepare_multiclass_probs(y_true, probs, classes=classes)
    if len(P) == 0:
        return float("nan")
    raw = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    return 0.5 * raw if normalize else raw


def multiclass_brier_skill_score(y_true, probs, classes=None, *, normalize: bool = True) -> float:
    """Compute the multiclass Brier Skill Score relative to the marginal class baseline.

    Evaluates ``1 - BS / BS_ref`` where ``BS_ref`` is the multiclass Brier score of the
    constant climatological predictor equal to the empirical ground-truth class frequencies.
    Returns ``1.0`` for calibrated oracle probabilities, ``0.0`` at the marginal baseline,
    negative values when worse than the baseline, and ``NaN`` if ground truth has a single
    degenerate class (``BS_ref <= 1e-12``).
    """
    P, Y = _prepare_multiclass_probs(y_true, probs, classes=classes)
    if len(P) == 0:
        return float("nan")
    raw_bs = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    p_ref = np.mean(Y, axis=0)
    raw_ref_bs = float(1.0 - np.sum(p_ref ** 2))
    if raw_ref_bs <= 1e-12:
        return float("nan")
    bs = 0.5 * raw_bs if normalize else raw_bs
    ref_bs = 0.5 * raw_ref_bs if normalize else raw_ref_bs
    return float(1.0 - bs / ref_bs)


def binary_top1_brier(y_true, y_pred, confidence) -> float:
    """Compute the top-1 binary Brier score in ``[0, 1]``.

    Evaluates ``mean((confidence - 1[y_pred == y_true])^2)`` over top-1 predictions. Kept
    explicitly separate from :func:`multiclass_brier_score` so ``[0, 1]`` top-1 confidence
    calibration is never conflated with full-simplex multiclass Brier scores.

    Parameters
    ----------
    y_true : array-like, shape (n,)
        Ground-truth labels.
    y_pred : array-like, shape (n,)
        Predicted top-1 labels.
    confidence : array-like, shape (n,)
        Confidence in ``[0, 1]`` attached to each top-1 prediction.

    Returns
    -------
    float
        Top-1 binary Brier score in ``[0, 1]`` (lower is better).
    """
    truth, pred, conf = _validate_top1_confidence(y_true, y_pred, confidence)
    if len(truth) == 0:
        return float("nan")
    correct = (truth == pred).astype(float)
    return float(np.mean((conf - correct) ** 2))


def top1_brier_skill_score(y_true, y_pred, confidence) -> float:
    """Compute top-1 Brier Skill Score relative to constant empirical-accuracy confidence.

    Evaluates ``1 - BS / (acc * (1 - acc))`` where ``acc = mean(1[y_pred == y_true])``.
    Any constant-confidence predictor scores ``<= 0.0``, perfectly discriminating oracle
    confidences score ``1.0``, and degenerate ``acc in {0, 1}`` (``ref_bs <= 1e-12``) returns
    ``NaN`` so collapsed zero-accuracy predictions with ``confidence = 0`` cannot score ``+1.0``.
    """
    truth, pred, conf = _validate_top1_confidence(y_true, y_pred, confidence)
    if len(truth) == 0:
        return float("nan")
    correct = (truth == pred).astype(float)
    bs = float(np.mean((conf - correct) ** 2))
    acc = float(np.mean(correct))
    ref_bs = acc * (1.0 - acc)
    if ref_bs <= 1e-12:
        return float("nan")
    return float(1.0 - bs / ref_bs)


def signed_calibration_bias(y_true, y_pred, confidence) -> float:
    """Compute signed calibration bias ``mean(confidence - 1[y_pred == y_true])`` in ``[-1, 1]``.

    Positive values indicate overconfidence (mean confidence exceeds empirical accuracy);
    negative values indicate underconfidence.
    """
    truth, pred, conf = _validate_top1_confidence(y_true, y_pred, confidence)
    if len(truth) == 0:
        return float("nan")
    correct = (truth == pred).astype(float)
    return float(np.mean(conf - correct))


def smooth_ece(
    y_true,
    y_pred,
    confidence,
    *,
    n_grid: int = 256,
    bandwidth: float | None = None,
) -> float:
    """Compute Smooth ECE (smECE) via reflection-padded Gaussian KDE on ``[0, 1]``.

    Implements the binless smoothed expected calibration error of Blasiok & Nakkiran (2024):
    when ``bandwidth`` is ``None``, solves the fixed point ``sigma = kernel_ece(sigma)`` on
    ``[1e-6, 1.0]`` by bisection; when ``bandwidth`` is specified, returns ``kernel_ece`` at
    that fixed Gaussian kernel width.
    """
    if n_grid < 2:
        raise ValueError(f"n_grid must be >= 2, got {n_grid}")
    if bandwidth is not None and (not np.isfinite(bandwidth) or bandwidth <= 0.0):
        raise ValueError(f"bandwidth must be positive and finite, got {bandwidth}")

    truth, pred, conf = _validate_top1_confidence(y_true, y_pred, confidence)
    n = len(truth)
    if n == 0:
        return float("nan")

    from scipy.ndimage import gaussian_filter1d

    conf_c = np.clip(conf, 0.0, 1.0)
    resid = conf_c - (truth == pred).astype(float)

    grid_size = int(n_grid)
    pos = conf_c * (grid_size - 1)
    idx = np.clip(np.floor(pos).astype(int), 0, grid_size - 2)
    frac = np.clip(pos - idx, 0.0, 1.0)
    grid_w = (
        np.bincount(idx, weights=resid * (1.0 - frac), minlength=grid_size)
        + np.bincount(idx + 1, weights=resid * frac, minlength=grid_size)
    ) / float(n)

    def _kernel_ece(sigma: float) -> float:
        smoothed = gaussian_filter1d(grid_w, sigma=sigma * (grid_size - 1), mode="reflect")
        return float(np.sum(np.abs(smoothed)))

    if bandwidth is not None:
        return float(np.clip(_kernel_ece(float(bandwidth)), 0.0, 1.0))

    lo, hi = 1e-6, 1.0
    if _kernel_ece(lo) <= lo:
        return float(max(0.0, _kernel_ece(lo)))
    if _kernel_ece(hi) >= hi:
        return 1.0

    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _kernel_ece(mid) > mid:
            lo = mid
        else:
            hi = mid
    return float(np.clip(0.5 * (lo + hi), 0.0, 1.0))


def risk_coverage_aurc(y_true, y_pred, confidence) -> float:
    """Area Under the Risk-Coverage curve (AURC) with tie-block collapsing and NaN-last sorting.

    Matches the canonical selective-risk definition: NaN confidences sort strictly last (after
    ``-inf``), stable descending sort orders predictions by confidence, equal-confidence tie blocks
    evaluate cumulative risk at the end of each block (guaranteeing strict invariance to
    input ordering of tied items), and ``n=1`` evaluates to ``float(error)`` (``1.0`` when
    wrong, ``0.0`` when right).

    Parameters
    ----------
    y_true : array-like, shape (n,)
        Ground-truth labels.
    y_pred : array-like, shape (n,)
        Predicted labels.
    confidence : array-like, shape (n,)
        Confidence scores (higher = more confident; ``NaN`` ranks last).

    Returns
    -------
    float
        Area under the risk-coverage curve in ``[0, 1]`` (lower is better).
    """
    truth = check_labels(y_true, min_labels=0)
    pred = check_labels(y_pred, min_labels=0)
    conf = np.asarray(confidence, dtype=float)
    if conf.ndim != 1 or len(truth) != len(pred) or len(conf) != len(truth):
        raise ValueError(
            f"y_true ({len(truth)}), y_pred ({len(pred)}), and confidence ({conf.shape}) must be 1D of equal length"
        )
    n = conf.size
    if n == 0:
        return float("nan")
    corr = truth == pred
    is_nan = np.isnan(conf)
    key = np.where(is_nan, 0.0, conf)
    order = np.lexsort((-key, is_nan))
    k_sorted = key[order]
    nan_sorted = is_nan[order]
    err_sorted = (~corr[order]).astype(float)
    cum_err = np.cumsum(err_sorted)
    boundary = (k_sorted[1:] != k_sorted[:-1]) | (nan_sorted[1:] != nan_sorted[:-1])
    last = np.r_[np.flatnonzero(boundary), n - 1]
    block_end = np.repeat(last, np.diff(np.r_[-1, last]))
    risk = cum_err[block_end] / (block_end + 1)
    return float(risk.mean())


# --------------------------------------------------------------------------- #
# Conformal novelty p-values (ROADMAP #20)
# --------------------------------------------------------------------------- #
def _conformal_pvalues(s_cal, s_query):
    """p_j = (1 + #{i : s_cal_i >= s_j}) / (n_cal + 1): higher score = more novel."""
    s_cal = np.sort(np.asarray(s_cal, float))
    n_ge = len(s_cal) - np.searchsorted(s_cal, np.asarray(s_query, float), side="left")
    return (1.0 + n_ge) / (len(s_cal) + 1.0)


def _bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(max=1.0)
    out = np.empty_like(q)
    out[o] = q
    return out


def conformal_novelty(X_query, X_ref, *, method: str = "pca", fdr: float = _thr("conformal", "novelty_fdr"),
                      n_components: int = _thr("conformal", "novelty_n_components"),
                      frac_train: float = _thr("conformal", "novelty_frac_train"), seed: int = 0,
                      is_novel=None) -> dict:
    """Conformal novelty p-values for query cells in the reference's feature space, BH-adjusted.

    Outlier detection with conformal p-values (Bates et al. 2023, Ann Stat, doi 10.1214/22-AOS2244): a share
    ``frac_train`` of the reference cells fits a one-class nonconformity score, the rest calibrate it, and a
    query cell's p-value is the share of calibration cells at least as nonconforming. These marginal p-values
    are PRDS, so Benjamini-Hochberg at level ``fdr`` controls the false discovery rate among the cells flagged
    novel - **provided non-novel query cells are exchangeable with the reference cells**. A depth or platform
    shift between reference and section breaks that, and known cells are then flagged too (as they empty
    conformal sets): feed features in which the shift is small and read a high novel share with that in mind.

    **Realistic-world detection cliff:** Because conformal p-values have finite-sample floor
    ``1 / (n_cal + 1)``, unadapted BH at level ``fdr`` over ``n_q`` query cells cannot flag a single cell
    unless at least ``k_min_bh = ceil(n_q / (fdr * (n_cal + 1)))`` query cells exceed ``max(s_cal)``. On
    heavy-tailed, depth-heterogeneous realistic datasets (where raw PCA reconstruction residuals correlate
    negatively with library size, ``corr = -0.50`` to ``-0.70``), this yields 0 % BH-10 % recall even when
    nonconformity score ranking achieves AUROC 0.83-0.90 (and is mathematically impossible whenever the novel
    population has fewer than ``k_min_bh`` cells). Always read ranking metrics (``ranking_auroc`` /
    ``ranking_auprc`` when ``is_novel`` is supplied) separately from BH-FDR calling (``qvalues <= fdr``), and
    inspect ``summary["k_min_bh"]`` alongside ``summary["min_attainable_p"]``.

    Parameters
    ----------
    X_query : array-like or sparse, shape (n_q, G)
        Query features (the same G features, same transform, as ``X_ref``).
    X_ref : array-like or sparse, shape (n_r, G)
        Reference features: cells of the known types only.
    method : {"pca", "iforest"}
        Nonconformity score. "pca": squared reconstruction error from a PCA fitted on the training split
        (``n_components`` components). "iforest": minus sklearn ``IsolationForest.score_samples``.
    fdr : float
        Benjamini-Hochberg level for the ``novel`` call.
    n_components : int
        PCA components ("pca"; capped by the training size and the feature count).
    frac_train : float
        Share of the reference that fits the score; the rest calibrates the p-values.
    seed : int
        Seed of the train/calibration split and of the isolation forest.
    is_novel : array-like of bool, shape (n_q,), optional
        Optional binary ground-truth novelty mask. When supplied and containing both classes, computes
        ``ranking_auroc`` and ``ranking_auprc`` from the raw nonconformity scores in ``summary``.

    Returns
    -------
    dict
        ``{status, pvalues, qvalues, novel, score, summary: {n_novel, frac_novel, fdr, method, n_train,
        n_calibration, n_query, min_attainable_p, k_min_bh, [ranking_auroc, ranking_auprc]}}``. ``novel`` is
        ``qvalues <= fdr``. Fewer than 2 training or 1 calibration reference cells is a skip.
    """
    import math

    if method not in ("pca", "iforest"):
        raise ValueError(f"method must be 'pca' or 'iforest', got {method!r}")
    if not 0.0 < frac_train < 1.0:
        raise ValueError(f"frac_train must be in (0, 1), got {frac_train}")
    if not 0.0 < fdr < 1.0:
        raise ValueError(f"fdr must be in (0, 1), got {fdr}")
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    import scipy.sparse as sp

    from ._validate import _all_finite

    if not (_all_finite(X_query) and _all_finite(X_ref)):
        raise ValueError("X_query and X_ref must be finite (no NaN or infinite values)")
    Xq = X_query.tocsr().astype(float) if sp.issparse(X_query) else np.asarray(X_query, dtype=float)
    Xr = X_ref.tocsr().astype(float) if sp.issparse(X_ref) else np.asarray(X_ref, dtype=float)
    if Xq.ndim != 2 or Xr.ndim != 2 or Xr.shape[1] < 1:
        raise ValueError(f"X_query {Xq.shape} and X_ref {Xr.shape} must be 2D matrices with >= 1 feature")
    if Xq.shape[1] != Xr.shape[1]:
        raise ValueError(f"X_query has {Xq.shape[1]} features, X_ref {Xr.shape[1]}: use the same features")
    y_nov = None
    if is_novel is not None:
        y_nov = np.asarray(is_novel, dtype=bool)
        if y_nov.ndim != 1 or y_nov.shape[0] != Xq.shape[0]:
            raise ValueError(f"is_novel must be 1D of length {Xq.shape[0]}, got shape {y_nov.shape}")
    n_ref = Xr.shape[0]
    perm = np.random.default_rng(seed).permutation(n_ref)
    n_tr = int(round(frac_train * n_ref))
    tr, cal = Xr[perm[:n_tr]], Xr[perm[n_tr:]]
    n_train, n_cal = tr.shape[0], cal.shape[0]
    if n_train < 2 or n_cal < 1:
        return skip(f"{n_ref} reference cells: need >= 2 to fit the score and >= 1 to calibrate it")
    if method == "pca":
        from sklearn.decomposition import PCA

        k = max(1, min(n_components, n_train - 1, Xr.shape[1]))
        if sp.issparse(tr) and k < min(tr.shape):
            pca = PCA(n_components=k, svd_solver="arpack", random_state=seed).fit(tr)
        else:
            pca = PCA(n_components=k, random_state=seed).fit(_dense(tr) if sp.issparse(tr) else tr)
        mu = np.asarray(pca.mean_, dtype=float)
        vt = np.asarray(pca.components_, dtype=float).T
        mu_vt = mu @ vt
        mu_sq = float(np.dot(mu, mu))

        def score(X):
            if X.shape[0] == 0:
                return np.empty(0, dtype=float)
            if sp.issparse(X):
                row_sq = np.asarray(X.multiply(X).sum(axis=1), dtype=float).ravel()
                x_mu = np.asarray(X @ mu, dtype=float).ravel()
                z = np.asarray(X @ vt, dtype=float) - mu_vt
                return np.maximum(0.0, row_sq - 2.0 * x_mu + mu_sq - (z ** 2).sum(axis=1))
            return ((X - pca.inverse_transform(pca.transform(X))) ** 2).sum(1)
    else:
        from sklearn.ensemble import IsolationForest

        forest = IsolationForest(random_state=seed).fit(tr)

        def score(X):
            if X.shape[0] == 0:
                return np.empty(0, dtype=float)
            return -forest.score_samples(X)
    s_q = score(Xq)
    p = _conformal_pvalues(score(cal), s_q)
    q = _bh(p) if len(p) else p
    novel = q <= fdr
    n_q = int(Xq.shape[0])
    k_min_bh = int(math.ceil(n_q / (fdr * (n_cal + 1)))) if n_q > 0 else 0
    summary = {
        "n_novel": int(novel.sum()),
        "frac_novel": float(novel.mean()) if len(novel) else float("nan"),
        "fdr": fdr,
        "method": method,
        "n_train": int(n_train),
        "n_calibration": int(n_cal),
        "n_query": n_q,
        "min_attainable_p": 1.0 / (n_cal + 1),
        "k_min_bh": k_min_bh,
    }
    if y_nov is not None:
        if y_nov.any() and (~y_nov).any():
            from sklearn.metrics import average_precision_score, roc_auc_score

            summary["ranking_auroc"] = float(roc_auc_score(y_nov, s_q))
            summary["ranking_auprc"] = float(average_precision_score(y_nov, s_q))
        else:
            summary["ranking_auroc"] = float("nan")
            summary["ranking_auprc"] = float("nan")
    return {"status": "ok", "pvalues": p, "qvalues": q, "novel": novel, "score": s_q, "summary": summary}


# --------------------------------------------------------------------------- #
# Cell-Ontology-Fallback (COF) branch-conditional conformal prediction
# --------------------------------------------------------------------------- #
def _cof_prune_dag(leaves: list[str], parents_raw: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """Prune an OBO ``is_a`` DAG to ``leaves`` plus their ancestors and map each node to leaf descendants."""
    needed: set[str] = set()
    stack = list(leaves)
    while stack:
        cur = stack.pop()
        if cur in needed:
            continue
        needed.add(cur)
        for p in parents_raw.get(cur, ()):
            if p not in needed:
                stack.append(p)
    pruned: dict[str, list[str]] = {
        node: [p for p in parents_raw.get(node, ()) if p in needed] for node in needed
    }
    children: dict[str, list[str]] = {node: [] for node in needed}
    for node, ps in pruned.items():
        for p in ps:
            children[p].append(node)
    leaf_set = set(leaves)
    desc: dict[str, set[str]] = {}

    def _get_desc(node: str) -> set[str]:
        if node in desc:
            return desc[node]
        out: set[str] = {node} if node in leaf_set else set()
        for ch in children.get(node, ()):
            out |= _get_desc(ch)
        desc[node] = out
        return out

    for node in needed:
        _get_desc(node)
    return pruned, desc


def _cof_nested_scores(
    proba_row: np.ndarray,
    classes: list[str],
    cls_to_cl: dict[str, str],
    cl_to_classes: dict[str, list[str]],
    pruned_parents: dict[str, list[str]],
    desc_leaves: dict[str, set[str]],
) -> np.ndarray:
    """Compute CellBridge COF nested nonconformity scores ``s(x, y)`` for every class ``y``."""
    p = np.asarray(proba_row, dtype=np.float64)
    p_sum = float(p.sum())
    if p_sum > 0.0:
        p = p / p_sum
    else:
        p = np.full(len(classes), 1.0 / len(classes), dtype=np.float64)

    cls_idx = {c: j for j, c in enumerate(classes)}
    leaf_mass = {
        cl_id: float(sum(p[cls_idx[c]] for c in cs)) for cl_id, cs in cl_to_classes.items()
    }
    node_mass = {
        node: float(sum(leaf_mass.get(lf, 0.0) for lf in lfs)) for node, lfs in desc_leaves.items()
    }
    yhat_cls = classes[int(np.argmax(p))]
    start_cl = cls_to_cl[yhat_cls]

    # Collect ancestors reachable from argmax node (including self) and sort by ascending descendant mass
    ancestors: set[str] = set()
    stack = [start_cl]
    while stack:
        cur = stack.pop()
        if cur in ancestors:
            continue
        ancestors.add(cur)
        for parent in pruned_parents.get(cur, ()):
            if parent not in ancestors:
                stack.append(parent)
    anc_chain = sorted(ancestors, key=lambda a: (node_mass[a], len(desc_leaves.get(a, ())), a))

    # For each leaf class y, smallest threshold lambda where y enters nested set S_lambda(x)
    # = L(v) where v is the smallest-mass ancestor of argmax with m(v) >= lambda.
    # Crossing m(a_{k-1}) forces v to step up from a_{k-1} to a_k, so s(x, y) = m(a_{k-1})
    # (0.0 when covered at k = 0, 1.0 when unreachable in the DAG).
    scores = np.ones(len(classes), dtype=np.float64)
    for j, c in enumerate(classes):
        cl_c = cls_to_cl[c]
        k = next((idx for idx, a in enumerate(anc_chain) if cl_c in desc_leaves.get(a, ())), None)
        if k is None:
            scores[j] = 1.0
        elif k == 0:
            scores[j] = 0.0
        else:
            scores[j] = float(np.clip(node_mass[anc_chain[k - 1]], 0.0, 1.0))
    return scores


def ontology_fallback_conformal(
    proba_query: np.ndarray,
    classes: list[str] | np.ndarray,
    proba_cal: np.ndarray,
    y_cal: list[str] | np.ndarray,
    obo_path: str | None = None,
    ontology_map: dict[str, str] | None = None,
    branch_map: dict[str, str] | None = None,
    *,
    parents_dag: Mapping[str, Sequence[str]] | None = None,
    alpha: float = _thr("conformal", "alpha"),
    y_query: list[str] | np.ndarray | None = None,
    donor_cal: list[str] | np.ndarray | None = None,
    donor_query: list[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Cell-Ontology-Fallback (COF) branch-conditional Mondrian conformal prediction.

    Adapts the Apache-2.0 COF module from ``Lotfollahi-lab/cellbridge`` (Ogut et al. 2026) on top
    of :func:`spatial_anno_metrics.ontology._read_obo` (always pass ``cl-basic.obo``, never full
    ``cl.obo``) or an in-memory ``parents_dag`` (mapping each node to its parent nodes). Computes
    ontology-DAG nested nonconformity scores, disjoint branch-conditional Mondrian quantiles
    ``q_hat_beta``, minimum-cardinality ancestor closure ``L(v*)``, ``CovGap``, and singleton rate.
    Emits ``donor_overlap_warning`` whenever ``donor_cal`` and ``donor_query`` share any donor
    (always calibrate across donor-disjoint folds in multi-donor benchmarks!).
    """
    from .ontology import _read_obo

    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if obo_path is None and parents_dag is None:
        raise ValueError("Provide either obo_path or parents_dag")
    if branch_map is None:
        raise ValueError("branch_map must be provided")
    if len(y_cal) == 0:
        return skip("empty calibration set: COF needs calibration probabilities and true labels")
    cls_list = [str(c) for c in classes]
    if len(cls_list) == 0 or len(set(cls_list)) != len(cls_list):
        raise ValueError("classes must be non-empty with unique names")
    if ontology_map is None:
        if parents_dag is not None:
            ontology_map = {c: c for c in cls_list}
        else:
            raise ValueError("ontology_map must be provided when using obo_path")
    Pq = np.asarray(proba_query, dtype=np.float64)
    Pc = np.asarray(proba_cal, dtype=np.float64)
    yc = check_labels(y_cal)
    if (
        Pq.ndim != 2
        or Pc.ndim != 2
        or Pq.shape[1] != len(cls_list)
        or Pc.shape != (len(yc), len(cls_list))
    ):
        raise ValueError("proba_query and proba_cal shapes must align with len(classes) and len(y_cal)")
    if not (np.all(np.isfinite(Pq)) and np.all(np.isfinite(Pc))):
        raise ValueError("proba_query and proba_cal must be finite")
    if (Pq < 0).any() or (Pc < 0).any():
        raise ValueError("proba_query and proba_cal must be non-negative")

    unmapped_cl = sorted(c for c in cls_list if c not in ontology_map)
    if unmapped_cl:
        raise ValueError(f"classes missing from ontology_map: {unmapped_cl[:5]}")
    unmapped_br = sorted(c for c in cls_list if c not in branch_map)
    if unmapped_br:
        raise ValueError(f"classes missing from branch_map: {unmapped_br[:5]}")
    missing_cal = sorted(set(yc) - set(cls_list))
    if missing_cal:
        raise ValueError(f"y_cal labels not in classes: {missing_cal[:5]}")

    # Check disjoint branch assignments (reject ambiguous multi-branch lists/tuples)
    clean_branch: dict[str, str] = {}
    for c in cls_list:
        bv = branch_map[c]
        if not isinstance(bv, str) or not bv.strip():
            raise ValueError(f"branch_map[{c!r}] must be a single non-empty branch string (disjoint)")
        clean_branch[c] = bv.strip()

    if parents_dag is not None:
        parents_raw: dict[str, list[str]] = {
            str(node): [str(parent) for parent in ps] for node, ps in parents_dag.items()
        }
    else:
        parents_raw = _read_obo(str(obo_path))
    cls_to_cl = {c: str(ontology_map[c]) for c in cls_list}
    cl_to_classes: dict[str, list[str]] = {}
    for c, cl_id in cls_to_cl.items():
        cl_to_classes.setdefault(cl_id, []).append(c)
    leaves = sorted(cl_to_classes.keys())
    pruned_parents, desc_leaves = _cof_prune_dag(leaves, parents_raw)

    # Branch-conditional Mondrian quantiles on calibration nonconformity scores
    cls_idx = {c: j for j, c in enumerate(cls_list)}
    cal_scores_by_branch: dict[str, list[float]] = {b: [] for b in sorted(set(clean_branch.values()))}
    for i, true_lbl in enumerate(yc):
        s_vec = _cof_nested_scores(Pc[i], cls_list, cls_to_cl, cl_to_classes, pruned_parents, desc_leaves)
        cal_scores_by_branch[clean_branch[true_lbl]].append(float(s_vec[cls_idx[true_lbl]]))

    qhat_by_branch: dict[str, float] = {}
    for b, scs in cal_scores_by_branch.items():
        arr = np.asarray(scs, dtype=np.float64)
        n_b = arr.size
        if n_b == 0:
            qhat_by_branch[b] = 1.0
        else:
            rank = int(np.ceil((n_b + 1) * (1.0 - alpha)))
            if rank > n_b:
                qhat_by_branch[b] = 1.0
            else:
                qhat_by_branch[b] = float(np.sort(arr)[rank - 1])

    thr_vec = np.array([qhat_by_branch[clean_branch[c]] for c in cls_list], dtype=np.float64)

    # Precompute leaf-class sets per ontology node for minimum-cardinality ancestor closure
    node_class_sets: dict[str, set[str]] = {
        node: {c for lf in lfs for c in cl_to_classes.get(lf, ())} for node, lfs in desc_leaves.items()
    }

    sets: list[list[str]] = []
    closed_sets: list[list[str]] = []
    closed_nodes: list[str | None] = []
    for i in range(Pq.shape[0]):
        s_vec = _cof_nested_scores(Pq[i], cls_list, cls_to_cl, cl_to_classes, pruned_parents, desc_leaves)
        cand = [cls_list[j] for j in range(len(cls_list)) if s_vec[j] <= thr_vec[j]]
        sets.append(cand)
        if not cand:
            closed_sets.append([])
            closed_nodes.append(None)
        else:
            cset = set(cand)
            holders = [(len(ucs), node, ucs) for node, ucs in node_class_sets.items() if cset <= ucs]
            if holders:
                holders.sort(key=lambda x: (x[0], x[1]))
                closed_nodes.append(holders[0][1])
                closed_sets.append(sorted(holders[0][2]))
            else:
                closed_nodes.append(None)
                closed_sets.append(sorted(cset))

    sizes = np.array([len(s) for s in closed_sets], dtype=int)
    out: dict[str, Any] = {
        "status": "ok",
        "sets": closed_sets,
        "raw_sets": sets,
        "closed_nodes": closed_nodes,
        "set_size": sizes,
        "qhat_by_branch": qhat_by_branch,
        "summary": {
            "mean_set_size": float(sizes.mean()) if sizes.size else float("nan"),
            "singleton_rate": float((sizes == 1).mean()) if sizes.size else float("nan"),
            "pct_ambiguous": float((sizes > 1).mean()) if sizes.size else float("nan"),
            "pct_empty_novel": float((sizes == 0).mean()) if sizes.size else float("nan"),
            "alpha": float(alpha),
            "n_branches": int(len(qhat_by_branch)),
        },
        "donor_overlap_warning": False,
        "overlapping_donors": [],
    }

    if donor_cal is not None and donor_query is not None:
        dc = {str(d) for d in donor_cal}
        dq = {str(d) for d in donor_query}
        ov = sorted(dc & dq)
        out["overlapping_donors"] = ov
        out["donor_overlap_warning"] = bool(len(ov) > 0)

    if y_query is not None:
        yq = check_labels(y_query)
        if len(yq) != len(closed_sets):
            raise ValueError("y_query length must match proba_query rows")
        cov_arr = np.array([yq[i] in closed_sets[i] for i in range(len(yq))], dtype=bool)
        per_t = {
            c: float(np.mean(cov_arr[yq == c])) for c in sorted(np.unique(yq))
        }
        out["coverage"] = float(cov_arr.mean()) if cov_arr.size else float("nan")
        out["per_type_coverage"] = per_t
        out["covgap"] = (
            float(np.mean([abs(v - (1.0 - alpha)) for v in per_t.values()])) if per_t else float("nan")
        )
    return out
