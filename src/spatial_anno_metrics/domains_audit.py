"""Spatial domain construct-validity, entropy, seed-reproducibility, and integration-ranking metrics.

Implements pure-CPU metrics from:
  * ``SACCELERATOR`` (MIT-0, Sun et al. 2026): ``SE`` (Smoothness Entropy) and ``CME`` (Hungarian
    Cross-Method Entropy).
  * ``SpaBEAT`` (MIT, Zhao et al. 2026): permutation z-scored O'Neill edge entropy ``SCS`` (lower /
    more negative = stronger coherence) and hierarchical coverage-adjusted ranking.
  * ``spatial-domain-audit`` (MIT): ``rare-F1`` with Stirling attainability check, ``boundary-F1``,
    Hungarian ``churn``, and halo edge retention.
  * ``spatial-domain-seed-reproducibility`` (MIT): ``iso-accuracy``, ``score_map_decoupling``,
    and co-association consensus split-half gain.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from ._validate import check_labels, skip
from .thresholds import value as _thr

__all__ = [
    "smoothness_entropy",
    "cross_method_entropy",
    "spatial_coherence_score_scs",
    "domain_construct_validity",
    "halo_edge_retention",
    "seed_reproducibility_audit",
    "integration_coverage_ranking",
]


def _shannon_entropy_counts(counts: np.ndarray) -> float:
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log(p)))


def _align_to_ref(ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    u_r, inv_r = np.unique(ref, return_inverse=True)
    u_o, inv_o = np.unique(other, return_inverse=True)
    mat = np.zeros((u_r.size, u_o.size), dtype=np.int64)
    np.add.at(mat, (inv_r, inv_o), 1)
    r_ind, c_ind = linear_sum_assignment(-mat)
    mapping = {u_o[c]: u_r[r] for r, c in zip(r_ind, c_ind)}
    return np.asarray([mapping.get(x, x) for x in other], dtype=object).astype(str)


def smoothness_entropy(
    xy: np.ndarray,
    labels: Sequence[Any],
    *,
    k: int = _thr("domains_audit", "se_k"),
) -> dict[str, Any]:
    """Compute ``SACCELERATOR`` Smoothness Entropy (SE): mean spot-wise k-NN label entropy."""
    coords = np.asarray(xy, dtype=np.float64)
    labs = check_labels(labels)
    if coords.shape[0] != labs.size or labs.size < 3:
        return skip("need >= 3 aligned spots for smoothness_entropy")
    _, inv = np.unique(labs, return_inverse=True)
    kk = min(max(1, int(k)) + 1, labs.size)
    nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(
        coords[:, :2], return_distance=False
    )
    ent = np.empty(labs.size, dtype=np.float64)
    for i in range(labs.size):
        _, cnts = np.unique(inv[nn_idx[i]], return_counts=True)
        ent[i] = _shannon_entropy_counts(cnts)
    return {
        "status": "ok",
        "se_mean": float(np.mean(ent)),
        "se_per_spot": ent,
        "k": int(kk - 1),
        "direction": "minimize",
    }


def cross_method_entropy(labelings: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Compute ``SACCELERATOR`` Cross-Method Entropy (CME) across equal-K labelings via Hungarian matching."""
    if len(labelings) < 2:
        return skip("cross_method_entropy requires at least 2 labelings")
    arrs = [check_labels(lb) for lb in labelings]
    n = arrs[0].size
    if any(a.size != n for a in arrs):
        raise ValueError("all labelings must have the same length")
    ks = [np.unique(a).size for a in arrs]
    if len(set(ks)) != 1:
        return skip(f"cross_method_entropy requires identical K across labelings, got {ks}")

    m = len(arrs)
    spot_ent = np.zeros(n, dtype=np.float64)
    for r in range(m):
        ref = arrs[r]
        aligned = [ref] + [_align_to_ref(ref, arrs[j]) for j in range(m) if j != r]
        stacked = np.vstack(aligned)
        for i in range(n):
            _, cnts = np.unique(stacked[:, i], return_counts=True)
            spot_ent[i] += _shannon_entropy_counts(cnts)
    spot_ent /= float(m)
    return {
        "status": "ok",
        "cme_mean": float(np.mean(spot_ent)),
        "cme_per_spot": spot_ent,
        "n_methods": int(m),
        "k": int(ks[0]),
        "direction": "minimize",
    }


def _oneill_edge_entropy(inv_labels: np.ndarray, src: np.ndarray, dst: np.ndarray, k_classes: int) -> float:
    pair_ids = inv_labels[src] * k_classes + inv_labels[dst]
    _, cnts = np.unique(pair_ids, return_counts=True)
    return _shannon_entropy_counts(cnts)


def spatial_coherence_score_scs(
    xy: np.ndarray,
    labels: Sequence[Any],
    *,
    k: int = _thr("domains_audit", "scs_k"),
    n_perm: int = _thr("domains_audit", "scs_n_perm"),
    seed: int = 0,
) -> dict[str, Any]:
    """Compute ``SpaBEAT`` SCS: permutation z-scored O'Neill edge entropy.

    Lower (more negative) ``scs`` indicates **stronger** spatial coherence.
    """
    coords = np.asarray(xy, dtype=np.float64)
    labs = check_labels(labels)
    if coords.shape[0] != labs.size or labs.size < 4:
        return skip("need >= 4 aligned spots for spatial_coherence_score_scs")
    uniq, inv = np.unique(labs, return_inverse=True)
    if uniq.size < 2:
        return skip("need >= 2 predicted domains for spatial_coherence_score_scs")
    kk = min(max(1, int(k)) + 1, labs.size)
    nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(
        coords[:, :2], return_distance=False
    )[:, 1:]
    src = np.repeat(np.arange(labs.size), nn_idx.shape[1])
    dst = nn_idx.ravel()
    h_obs = _oneill_edge_entropy(inv, src, dst, int(uniq.size))
    rng = np.random.default_rng(seed)
    h_null = np.empty(max(10, int(n_perm)), dtype=np.float64)
    for pi in range(h_null.size):
        perm = rng.permutation(inv)
        h_null[pi] = _oneill_edge_entropy(perm, src, dst, int(uniq.size))
    mu = float(np.mean(h_null))
    sd = float(np.std(h_null, ddof=1))
    if sd < 1e-12:
        return skip("zero permutation variance for O'Neill edge entropy")
    return {
        "status": "ok",
        "scs": float((h_obs - mu) / sd),
        "edge_entropy": h_obs,
        "null_mean": mu,
        "null_sd": sd,
        "direction": "minimize",
    }


def _dedup_undirected_knn_edges(xy: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = xy.shape[0]
    kk = min(max(1, int(k)) + 1, n)
    nn_idx = NearestNeighbors(n_neighbors=kk).fit(xy[:, :2]).kneighbors(xy[:, :2], return_distance=False)[:, 1:]
    edges: set[tuple[int, int]] = set()
    for i in range(n):
        for j in nn_idx[i]:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            if a != b:
                edges.add((a, b))
    arr = np.asarray(sorted(edges), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def domain_construct_validity(
    xy: np.ndarray,
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    y_init: Sequence[Any] | None = None,
    k: int = _thr("domains_audit", "boundary_k"),
    rare_frac: float = _thr("domains_audit", "rare_frac"),
) -> dict[str, Any]:
    """Compute ``spatial-domain-audit`` construct-validity metrics (rare-F1, boundary-F1, churn)."""
    coords = np.asarray(xy, dtype=np.float64)
    yt = check_labels(y_true)
    yp = check_labels(y_pred)
    if coords.shape[0] != yt.size or yp.size != yt.size or yt.size < 4:
        return skip("need >= 4 aligned observations for domain_construct_validity")
    n = yt.size

    # Rare-F1: truth share <= rare_frac AND predicted cluster share <= rare_frac
    tu, tc = np.unique(yt, return_counts=True)
    pu, pc = np.unique(yp, return_counts=True)
    true_rare_labels = set(tu[tc <= rare_frac * n])
    pred_rare_labels = set(pu[pc <= rare_frac * n])
    true_rare = np.isin(yt, list(true_rare_labels))
    pred_rare = np.isin(yp, list(pred_rare_labels))

    tp = int(np.sum(true_rare & pred_rare))
    fp = int(np.sum((~true_rare) & pred_rare))
    fn = int(np.sum(true_rare & (~pred_rare)))
    denom = 2 * tp + fp + fn
    rare_f1 = float(2 * tp / denom) if denom > 0 else 0.0
    n_true_rare = int(np.sum(true_rare))
    n_pred_rare = int(np.sum(pred_rare))
    rare_enrichment = (
        float((tp / n_pred_rare) / (n_true_rare / n))
        if (n_pred_rare > 0 and n_true_rare > 0)
        else 0.0
    )
    rare_attainable = bool(n_true_rare == 0 or n_pred_rare > 0)

    # Boundary-F1 on deduplicated undirected k-NN edges
    e_u, e_v = _dedup_undirected_knn_edges(coords, k=k)
    tb = yt[e_u] != yt[e_v]
    pb = yp[e_u] != yp[e_v]
    btp = int(np.sum(tb & pb))
    bfp = int(np.sum((~tb) & pb))
    bfn = int(np.sum(tb & (~pb)))
    btn = int(np.sum((~tb) & (~pb)))
    b_denom = 2 * btp + bfp + bfn
    boundary_f1 = float(2 * btp / b_denom) if b_denom > 0 else 0.0
    boundary_erasure = float(bfn / (btp + bfn)) if (btp + bfn) > 0 else float("nan")
    truth_crossing_within = float(bfn / (btn + bfn)) if (btn + bfn) > 0 else float("nan")

    churn = float("nan")
    if y_init is not None:
        yi = check_labels(y_init)
        if yi.size != n:
            raise ValueError("y_init length must match y_true")
        aligned = _align_to_ref(yi, yp)
        churn = float(1.0 - np.mean(aligned == yi))

    return {
        "status": "ok",
        "rare_f1": rare_f1,
        "rare_enrichment": rare_enrichment,
        "rare_attainable": rare_attainable,
        "n_true_rare_cells": n_true_rare,
        "n_pred_rare_cells": n_pred_rare,
        "boundary_f1": boundary_f1,
        "boundary_erasure": boundary_erasure,
        "truth_crossing_within_cluster": truth_crossing_within,
        "churn": churn,
        "n_edges": int(e_u.size),
    }


def halo_edge_retention(
    xy: np.ndarray,
    batch_ids: Sequence[Any],
    core_masks: Sequence[Sequence[bool]] | None = None,
    *,
    k: int = _thr("domains_audit", "boundary_k"),
) -> dict[str, Any]:
    """Compute intra-batch and 1-hop-halo core-incident k-NN edge retention."""
    coords = np.asarray(xy, dtype=np.float64)
    bids = np.asarray(batch_ids).astype(str)
    if coords.shape[0] != bids.size or bids.size < 3:
        return skip("need >= 3 aligned spots for halo_edge_retention")
    n = bids.size
    kk = min(max(1, int(k)) + 1, n)
    nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords[:, :2]).kneighbors(
        coords[:, :2], return_distance=False
    )[:, 1:]
    src = np.repeat(np.arange(n), nn_idx.shape[1])
    dst = nn_idx.ravel()
    intra = float(np.mean(bids[src] == bids[dst]))

    core_ret = float("nan")
    if core_masks is not None:
        retained, total_inc = 0, 0
        for cm in core_masks:
            m = np.asarray(cm, dtype=bool)
            if m.size != n:
                raise ValueError("each core_mask must match len(batch_ids)")
            inc = m[src]
            total_inc += int(np.sum(inc))
            # Core-incident edge is retained if dst is in the same batch (incl. halo) or core
            same_b = bids[src] == bids[dst]
            retained += int(np.sum(inc & (same_b | m[dst])))
        core_ret = float(retained / total_inc) if total_inc > 0 else float("nan")

    return {
        "status": "ok",
        "intra_batch_edge_retention": intra,
        "core_incident_edge_retention": core_ret,
        "n_directed_edges": int(src.size),
    }


def seed_reproducibility_audit(
    labelings_by_seed: Mapping[Any, Sequence[Any]],
    *,
    y_true: Sequence[Any] | None = None,
    iso_tol: float = _thr("domains_audit", "iso_tol"),
    decouple_instability: float = _thr("domains_audit", "decouple_instability"),
) -> dict[str, Any]:
    """Compute within-method seed stability, ``score_map_decoupling``, and co-association consensus gain."""
    if len(labelings_by_seed) < 2:
        return skip("seed_reproducibility_audit requires at least 2 seeds")
    seeds = sorted(labelings_by_seed.keys(), key=lambda x: str(x))
    arrs = [check_labels(labelings_by_seed[s]) for s in seeds]
    n = arrs[0].size
    if any(a.size != n for a in arrs):
        raise ValueError("all seed labelings must have the same length")
    m = len(arrs)

    pair_aris = []
    for i in range(m):
        for j in range(i + 1, m):
            pair_aris.append(float(adjusted_rand_score(arrs[i], arrs[j])))
    med_pair_ari = float(np.median(pair_aris))
    instability = float(1.0 - med_pair_ari)

    ref_ari_sd = float("nan")
    decoupled = False
    iso_div_frac = float("nan")
    if y_true is not None:
        yt = check_labels(y_true)
        if yt.size != n:
            raise ValueError("y_true length must match seed labelings")
        ref_aris = [float(adjusted_rand_score(yt, a)) for a in arrs]
        ref_ari_sd = float(np.std(ref_aris, ddof=1)) if m >= 2 else 0.0
        decoupled = bool(ref_ari_sd <= float(iso_tol) and instability >= float(decouple_instability))
        iso_total, iso_div = 0, 0
        pidx = 0
        for i in range(m):
            for j in range(i + 1, m):
                if abs(ref_aris[i] - ref_aris[j]) <= float(iso_tol):
                    iso_total += 1
                    if pair_aris[pidx] < 0.50:
                        iso_div += 1
                pidx += 1
        iso_div_frac = float(iso_div / iso_total) if iso_total > 0 else 0.0

    # Split-half co-association consensus ARI gain (guard O(N^2) matrix size to <= 4000 cells)
    split_half_ari = float("nan")
    consensus_gain = float("nan")
    if m >= 4 and n <= 4000:
        half = m // 2
        k_cons = int(round(np.median([np.unique(a).size for a in arrs])))
        if 2 <= k_cons < n:
            def _consensus(group: list[np.ndarray]) -> np.ndarray:
                C = np.zeros((n, n), dtype=np.float64)
                for a in group:
                    C += (a[:, None] == a[None, :]).astype(np.float64)
                C /= float(len(group))
                dist = np.clip(1.0 - C, 0.0, 1.0)
                return AgglomerativeClustering(
                    n_clusters=k_cons, metric="precomputed", linkage="average"
                ).fit_predict(dist)

            c_a = _consensus(arrs[:half])
            c_b = _consensus(arrs[half:])
            split_half_ari = float(adjusted_rand_score(c_a, c_b))
            consensus_gain = float(split_half_ari - med_pair_ari)

    return {
        "status": "ok",
        "median_pairwise_ari": med_pair_ari,
        "partition_instability": instability,
        "reference_ari_sd": ref_ari_sd,
        "score_map_decoupling": decoupled,
        "iso_accuracy_divergent_frac": iso_div_frac,
        "split_half_consensus_ari": split_half_ari,
        "consensus_gain": consensus_gain,
        "n_seeds": int(m),
    }


def integration_coverage_ranking(
    task_scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    batch_weight: float = 0.6,
    bio_weight: float = 0.4,
    perf_weight: float = 0.7,
) -> dict[str, Any]:
    """Compute ``SpaBEAT`` coverage-adjusted hierarchical integration ranking.

    ``task_scores[method][task] = {"batch": float, "bio": float}`` (higher = better). Exposes
    ``rank_batch``, ``rank_bio``, ``coverage_ratio``, ``performance_score``, and ``final_score``
    separately so heuristic weights are never opaque.
    """
    methods = sorted(task_scores.keys())
    all_tasks = sorted({t for m in methods for t in task_scores[m].keys()})
    if not methods or not all_tasks:
        return skip("empty task_scores for integration_coverage_ranking")
    n_m = len(methods)
    n_t = len(all_tasks)
    bw = float(batch_weight)
    biw = float(bio_weight)
    w_sum = max(bw + biw, 1e-12)
    bw, biw = bw / w_sum, biw / w_sum
    pw = float(perf_weight)
    cw = 1.0 - pw

    # Per-task ranks (1 = best; higher score = better rank)
    rank_batch_acc: dict[str, list[float]] = {m: [] for m in methods}
    rank_bio_acc: dict[str, list[float]] = {m: [] for m in methods}
    overall_rank_acc: dict[str, list[float]] = {m: [] for m in methods}
    for t in all_tasks:
        present = [m for m in methods if t in task_scores[m]]
        if not present:
            continue
        b_vals = np.array([float(task_scores[m][t].get("batch", np.nan)) for m in present])
        bi_vals = np.array([float(task_scores[m][t].get("bio", np.nan)) for m in present])
        valid = np.isfinite(b_vals) & np.isfinite(bi_vals)
        if not np.any(valid):
            continue
        v_methods = [m for m, ok in zip(present, valid) if ok]
        # Average rank descending (best = 1.0)
        from scipy.stats import rankdata

        rb = rankdata(-b_vals[valid], method="average")
        rbi = rankdata(-bi_vals[valid], method="average")
        for idx, m in enumerate(v_methods):
            rank_batch_acc[m].append(float(rb[idx]))
            rank_bio_acc[m].append(float(rbi[idx]))
            overall_rank_acc[m].append(float(bw * rb[idx] + biw * rbi[idx]))

    summary: dict[str, dict[str, float]] = {}
    for m in methods:
        done = len(overall_rank_acc[m])
        cov = float(done / n_t)
        r_b = float(np.mean(rank_batch_acc[m])) if done else float("nan")
        r_bi = float(np.mean(rank_bio_acc[m])) if done else float("nan")
        r_ov = float(np.mean(overall_rank_acc[m])) if done else float("nan")
        perf = float((n_m - r_ov + 1.0) / n_m) if done else 0.0
        final = float(pw * perf + cw * cov)
        summary[m] = {
            "rank_batch": r_b,
            "rank_bio": r_bi,
            "overall_rank": r_ov,
            "coverage_ratio": cov,
            "performance_score": perf,
            "final_score": final,
            "n_tasks_completed": float(done),
        }

    return {
        "status": "ok",
        "weights": {"batch": bw, "bio": biw, "performance": pw, "coverage": cw},
        "n_methods": int(n_m),
        "n_tasks": int(n_t),
        "per_method": summary,
    }
