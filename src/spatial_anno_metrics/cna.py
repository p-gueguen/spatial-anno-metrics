"""Spatial copy number alteration (CNA) evaluation metrics from ``ST-CNABench`` (MIT, Han et al. 2026).

Covers four complementary evaluation views:
  1. GT-centered segment accuracy (``MatchingRate``, ``BoundaryError_norm``, ``altered_iou``);
  2. Tumor-vs-normal classification audit (``MCC`` catching label inversion, ``call_rate``, coherence);
  3. Dual-view in-slice subclone evaluation (cluster ARI/NMI/V-measure + clone-wise max PCC/F1);
  4. Zero-centered 100-kb bin signal fidelity, cnLOH PR-AUC, focal sensitivity, and diploid RMSE.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    normalized_mutual_info_score,
    roc_auc_score,
    v_measure_score,
)
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr

from ._validate import skip
from .thresholds import value as _thr

__all__ = [
    "cna_segment_matching",
    "cna_tumor_classification_audit",
    "cna_dual_view_subclone_eval",
    "cna_signal_and_specificity",
]


def _seg_len(s: int, e: int) -> int:
    return max(0, int(e) - int(s) + 1)


def _overlap(s1: int, e1: int, s2: int, e2: int) -> int:
    return max(0, min(int(e1), int(e2)) - max(int(s1), int(s2)) + 1)


def cna_segment_matching(
    gt_segments: Sequence[tuple[Any, ...]],
    pred_segments: Sequence[tuple[Any, ...]],
    *,
    min_reciprocal_overlap: float = _thr("cna", "min_reciprocal_overlap"),
) -> dict[str, Any]:
    """Compute ``ST-CNABench`` GT-centered ``MatchingRate``, ``BoundaryError_norm``, and ``altered_iou``.

    Each segment tuple is ``(chrom, start, end)`` or ``(chrom, start, end, state)``. When both GT
    and predicted segments carry a 4th ``state`` element, matches must agree on state as well.
    """
    if not gt_segments:
        return skip("gt_segments is empty")
    thr = float(min_reciprocal_overlap)
    matched = 0
    b_errs: list[float] = []

    for g in gt_segments:
        gc, gs, ge = str(g[0]), int(g[1]), int(g[2])
        gst = str(g[3]) if len(g) >= 4 else None
        glen = _seg_len(gs, ge)
        if glen <= 0:
            continue
        best_err: float | None = None
        for p in pred_segments:
            pc, ps, pe = str(p[0]), int(p[1]), int(p[2])
            pst = str(p[3]) if len(p) >= 4 else None
            if pc != gc:
                continue
            if gst is not None and pst is not None and pst != gst:
                continue
            plen = _seg_len(ps, pe)
            if plen <= 0:
                continue
            ov = _overlap(gs, ge, ps, pe)
            if ov / glen >= thr and ov / plen >= thr:
                err = min(1.0, (abs(ps - gs) + abs(pe - ge)) / (2.0 * glen))
                if best_err is None or err < best_err:
                    best_err = err
        if best_err is not None:
            matched += 1
            b_errs.append(float(best_err))

    # Altered-region IoU over merged intervals per chromosome
    def _union_len(segs: Sequence[tuple[Any, ...]]) -> dict[str, list[tuple[int, int]]]:
        by_c: dict[str, list[tuple[int, int]]] = {}
        for s in segs:
            c, a, b = str(s[0]), int(s[1]), int(s[2])
            if b >= a:
                by_c.setdefault(c, []).append((a, b))
        merged: dict[str, list[tuple[int, int]]] = {}
        for c, ivs in by_c.items():
            ivs.sort()
            cur = [ivs[0]]
            for a, b in ivs[1:]:
                if a <= cur[-1][1] + 1:
                    cur[-1] = (cur[-1][0], max(cur[-1][1], b))
                else:
                    cur.append((a, b))
            merged[c] = cur
        return merged

    mg = _union_len(gt_segments)
    mp = _union_len(pred_segments)
    inter = 0
    tot_g = sum(_seg_len(a, b) for ivs in mg.values() for a, b in ivs)
    tot_p = sum(_seg_len(a, b) for ivs in mp.values() for a, b in ivs)
    for c in set(mg) & set(mp):
        for gs, ge in mg[c]:
            for ps, pe in mp[c]:
                inter += _overlap(gs, ge, ps, pe)
    union = tot_g + tot_p - inter
    iou = float(inter / union) if union > 0 else 0.0

    n_gt = len(gt_segments)
    return {
        "status": "ok",
        "matching_rate": float(matched / n_gt),
        "boundary_error_norm": float(np.mean(b_errs)) if b_errs else float("nan"),
        "altered_iou": iou,
        "n_gt_segments": int(n_gt),
        "n_matched": int(matched),
    }


def cna_tumor_classification_audit(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    xy: np.ndarray | None = None,
    k: int = _thr("cna", "coherence_k"),
    valid_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute ``ST-CNABench`` tumor-vs-normal audit (``MCC``, ``call_rate``, spatial coherence)."""
    yt_all = np.asarray(y_true, dtype=bool).ravel()
    yp_all = np.asarray(y_pred, dtype=bool).ravel()
    if yt_all.size == 0 or yp_all.size != yt_all.size:
        return skip("empty or misaligned labels for cna_tumor_classification_audit")
    vm = np.ones(yt_all.size, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).ravel()
    if vm.size != yt_all.size:
        raise ValueError("valid_mask length must match y_true")
    call_rate = float(np.mean(vm))
    if int(np.sum(vm)) < 2:
        return skip("fewer than 2 called spots in valid_mask")

    yt = yt_all[vm]
    yp = yp_all[vm]
    mcc = float(matthews_corrcoef(yt, yp)) if (np.unique(yt).size >= 2 and np.unique(yp).size >= 2) else 0.0
    f1 = float(f1_score(yt, yp, zero_division=0))
    bacc = float(balanced_accuracy_score(yt, yp)) if np.unique(yt).size >= 2 else float("nan")

    coherence = float("nan")
    if xy is not None:
        coords = np.asarray(xy, dtype=np.float64)[vm, :2]
        if coords.shape[0] >= 3:
            kk = min(max(1, int(k)) + 1, coords.shape[0])
            nn_idx = NearestNeighbors(n_neighbors=kk).fit(coords).kneighbors(coords, return_distance=False)[:, 1:]
            coherence = float(np.mean(yp[nn_idx] == yp[:, None]))

    return {
        "status": "ok",
        "mcc": mcc,
        "label_inversion_flag": bool(mcc < 0.0),
        "f1": f1,
        "balanced_accuracy": bacc,
        "call_rate": call_rate,
        "spatial_coherence": coherence,
        "n_called": int(np.sum(vm)),
    }


def _safe_pcc(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    na, nb = float(np.linalg.norm(ac)), float(np.linalg.norm(bc))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(ac, bc) / (na * nb))


def cna_dual_view_subclone_eval(
    true_clones: Sequence[Any],
    pred_clones: Sequence[Any],
    true_clone_profiles: dict[str, np.ndarray],
    pred_clone_profiles: dict[str, np.ndarray],
    *,
    valid_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute dual-view in-slice subclone evaluation (cluster agreement + clonal profile fidelity).

    Prevents diploid-neutral fake clusters (high ARI, low ``clone_max_pcc``) and blended clones
    (high global PCC, low ARI) from gaming single-view evaluation.
    """
    tc = np.asarray(true_clones).astype(str)
    pc = np.asarray(pred_clones).astype(str)
    if tc.size == 0 or pc.size != tc.size:
        return skip("empty or misaligned clone arrays for cna_dual_view_subclone_eval")
    vm = np.ones(tc.size, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).ravel()
    if vm.size != tc.size:
        raise ValueError("valid_mask length must match true_clones")
    call_rate = float(np.mean(vm))
    if int(np.sum(vm)) < 2:
        return skip("fewer than 2 called spots for subclone evaluation")

    ari = float(adjusted_rand_score(tc[vm], pc[vm]))
    nmi = float(normalized_mutual_info_score(tc[vm], pc[vm]))
    vm_sc = float(v_measure_score(tc[vm], pc[vm]))

    if not true_clone_profiles or not pred_clone_profiles:
        return skip("true_clone_profiles and pred_clone_profiles must be non-empty")

    max_pccs, max_f1s = [], []
    per_clone: dict[str, dict[str, float]] = {}
    for t_name, t_prof in true_clone_profiles.items():
        tp = np.asarray(t_prof, dtype=np.float64).ravel()
        t_alt = np.abs(tp) > 0
        best_pcc, best_f1 = -1.0, 0.0
        for p_prof in pred_clone_profiles.values():
            pp = np.asarray(p_prof, dtype=np.float64).ravel()
            if pp.size != tp.size:
                raise ValueError("clone profile lengths must match")
            r = _safe_pcc(tp, pp)
            p_alt = np.abs(pp) > 0
            f1 = float(f1_score(t_alt, p_alt, zero_division=0)) if (t_alt.any() or p_alt.any()) else 1.0
            if r > best_pcc:
                best_pcc = r
            if f1 > best_f1:
                best_f1 = f1
        max_pccs.append(best_pcc)
        max_f1s.append(best_f1)
        per_clone[str(t_name)] = {"max_pcc": float(best_pcc), "max_f1": float(best_f1)}

    return {
        "status": "ok",
        "ari": ari,
        "nmi": nmi,
        "v_measure": vm_sc,
        "call_rate": call_rate,
        "clone_max_pcc": float(np.mean(max_pccs)),
        "clone_max_f1": float(np.mean(max_f1s)),
        "per_true_clone": per_clone,
    }


def _max_f1_over_thresholds(y_bin: np.ndarray, scores: np.ndarray) -> float:
    if y_bin.size == 0 or not np.any(y_bin):
        return float("nan")
    uniq = np.unique(scores)
    if uniq.size > 200:
        uniq = np.quantile(scores, np.linspace(0.0, 1.0, 200))
    best = 0.0
    for thr in uniq:
        f = float(f1_score(y_bin, scores >= thr, zero_division=0))
        if f > best:
            best = f
    return best


def cna_signal_and_specificity(
    gt_bins: np.ndarray,
    pred_bins: np.ndarray,
    *,
    focal_mask: Sequence[bool] | None = None,
    diploid_pred_bins: np.ndarray | None = None,
    cnloh_gt: Sequence[bool] | None = None,
    cnloh_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute zero-centered 100-kb CNA signal fidelity, cnLOH PR-AUC, focal recall, and diploid RMSE."""
    g = np.asarray(gt_bins, dtype=np.float64).ravel()
    p = np.asarray(pred_bins, dtype=np.float64).ravel()
    if g.size < 3 or p.size != g.size:
        return skip("need >= 3 aligned genomic bins for cna_signal_and_specificity")
    g_c = g - float(np.median(g))
    p_c = p - float(np.median(p))

    gain_y = g_c > 0.0
    loss_y = g_c < 0.0
    gain_auroc = float(roc_auc_score(gain_y, p_c)) if (gain_y.any() and (~gain_y).any()) else float("nan")
    loss_auroc = float(roc_auc_score(loss_y, -p_c)) if (loss_y.any() and (~loss_y).any()) else float("nan")
    max_f1_gain = _max_f1_over_thresholds(gain_y, p_c)
    max_f1_loss = _max_f1_over_thresholds(loss_y, -p_c)
    pcc = _safe_pcc(g_c, p_c)
    scc = float(spearmanr(g_c, p_c).statistic) if (np.std(g_c) > 1e-12 and np.std(p_c) > 1e-12) else 0.0
    if not np.isfinite(scc):
        scc = 0.0

    focal_recall = float("nan")
    if focal_mask is not None:
        fm = np.asarray(focal_mask, dtype=bool).ravel()
        if fm.size != g.size:
            raise ValueError("focal_mask length must match gt_bins")
        if np.any(fm):
            correct = ((g_c[fm] > 0) & (p_c[fm] > 0)) | ((g_c[fm] < 0) & (p_c[fm] < 0))
            focal_recall = float(np.mean(correct))

    diploid_rmse = float("nan")
    if diploid_pred_bins is not None:
        dp = np.asarray(diploid_pred_bins, dtype=np.float64).ravel()
        if dp.size > 0:
            diploid_rmse = float(np.sqrt(np.mean(dp * dp)))

    cnloh_prauc = float("nan")
    if cnloh_gt is not None and cnloh_score is not None:
        cy = np.asarray(cnloh_gt, dtype=bool).ravel()
        cs = np.asarray(cnloh_score, dtype=np.float64).ravel()
        if cy.size != cs.size:
            raise ValueError("cnloh_gt and cnloh_score lengths must match")
        if cy.any() and (~cy).any():
            cnloh_prauc = float(average_precision_score(cy.astype(int), cs))

    return {
        "status": "ok",
        "gain_auroc": gain_auroc,
        "loss_auroc": loss_auroc,
        "max_f1_gain": max_f1_gain,
        "max_f1_loss": max_f1_loss,
        "pcc": pcc,
        "scc": scc,
        "focal_recall": focal_recall,
        "diploid_rmse": diploid_rmse,
        "cnloh_prauc": cnloh_prauc,
    }
