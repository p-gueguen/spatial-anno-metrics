"""CLI runner to verify metric behavioral contracts across local datasets and report Top-5 ROI status."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/sam_mpl")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/sam_numba")
Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "augmentation"))

import datasets as ds_reg  # noqa: E402
import spatial_anno_metrics as sam  # noqa: E402

_HAS_IGRAPH = importlib.util.find_spec("igraph") is not None
_HAS_SQUIDPY = importlib.util.find_spec("squidpy") is not None


def _build_knn_obsp(target: Any, n_neighs: int = 10) -> Any:
    """Attach a 10-NN cKDTree spatial connectivity graph when squidpy is unavailable."""
    from scipy.spatial import cKDTree

    xy = np.asarray(target.obsm["spatial"], dtype=np.float64)
    k = min(int(n_neighs), target.n_obs - 1)
    if k < 1:
        return None
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    rows = np.repeat(np.arange(target.n_obs), k)
    cols = idx[:, 1:].ravel()
    conn = sp.csr_matrix((np.ones(rows.size, dtype=float), (rows, cols)), shape=(target.n_obs, target.n_obs))
    t_graph = target.copy()
    t_graph.obsp["spatial_connectivities"] = conn
    t_graph.uns.pop("spatial_neighbors", None)
    return t_graph


def _spatial_coherence_with_fallback(target: Any, label_key: str) -> dict[str, Any]:
    """Run ``sam.spatial_coherence``, falling back to a 10-NN cKDTree graph if squidpy is absent."""
    res = sam.spatial_coherence(target, label_key=label_key)
    if res.get("status") == "skipped" and "squidpy" in res.get("reason", ""):
        t_graph = _build_knn_obsp(target, n_neighs=10)
        if t_graph is not None:
            res = sam.spatial_coherence(t_graph, label_key=label_key, graph="obsp")
    return res


def _neighbor_contam_with_fallback(target: Any, markers: dict[str, list[str]], label_key: str, layer: str | None, seed: int) -> dict[str, Any]:
    """Run ``sam.neighbor_contamination``, falling back to a 10-NN cKDTree graph if squidpy is absent."""
    res = sam.neighbor_contamination(target, markers, label_key=label_key, layer=layer, n_perm=10, seed=seed)
    if res.get("status") == "skipped" and "squidpy" in res.get("reason", ""):
        t_graph = _build_knn_obsp(target, n_neighs=6)
        if t_graph is not None:
            res = sam.neighbor_contamination(t_graph, markers, label_key=label_key, layer=layer, graph="obsp", n_perm=10, seed=seed)
    return res


def _marker_feature_matrix(adata: Any, markers: dict[str, list[str]], layer: str | None) -> tuple[np.ndarray, list[str]]:
    """Return log1p-normalized per-class mean marker score matrix (cells x classes)."""
    mat = adata.layers[layer] if (layer and layer in adata.layers) else adata.X
    X = mat.toarray() if sp.issparse(mat) else np.asarray(mat, dtype=np.float64)
    tot = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    log_norm = np.log1p(X / tot * 1e4)
    var_idx = {str(g): i for i, g in enumerate(adata.var_names)}
    classes = sorted(markers)
    cols = []
    for cls in classes:
        g_idx = [var_idx[g] for g in markers[cls] if g in var_idx]
        cols.append(log_norm[:, g_idx].mean(axis=1) if g_idx else np.zeros(adata.n_obs, dtype=np.float64))
    return np.column_stack(cols), classes


def _fit_calibration_model(adata: Any, markers: dict[str, list[str]], layer: str | None) -> tuple[Any, list[str]] | None:
    """Fit a regularized logistic classifier on marker scores for non-degenerate probability calibration."""
    if "truth" not in adata.obs or not set(adata.obs["truth"].astype(str)).issubset(markers.keys()):
        return None
    from sklearn.linear_model import LogisticRegression

    feats, classes = _marker_feature_matrix(adata, markers, layer)
    y = adata.obs["truth"].astype(str).to_numpy()
    if len(set(y)) < 2:
        return None
    # Moderate regularization keeps baseline accuracy realistic (typically 0.70-0.95) and non-degenerate.
    clf = LogisticRegression(C=0.25, max_iter=500, random_state=0)
    clf.fit(feats, y)
    return clf, classes


def _predict_proba(
    adata: Any,
    markers: dict[str, list[str]],
    layer: str | None,
    cal_model: tuple[Any, list[str]] | None,
) -> tuple[np.ndarray, list[str]]:
    """Predict class probabilities from the fitted logistic model (or marker softmax fallback)."""
    feats, classes = _marker_feature_matrix(adata, markers, layer)
    if cal_model is None:
        logits = feats - feats.max(axis=1, keepdims=True)
        exp_l = np.exp(2.0 * logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True), classes
    clf, m_classes = cal_model
    raw_p = clf.predict_proba(feats)
    out = np.zeros((adata.n_obs, len(m_classes)), dtype=np.float64)
    cls_to_col = {str(c): j for j, c in enumerate(m_classes)}
    for k, c in enumerate(clf.classes_):
        if str(c) in cls_to_col:
            out[:, cls_to_col[str(c)]] = raw_p[:, k]
    out = np.clip(out, 1e-12, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out, m_classes


def _has_controls(adata: Any) -> bool:
    if "control" in adata.var.columns:
        return bool(np.asarray(adata.var["control"], dtype=bool).any())
    if "feature_type" in adata.var.columns:
        ft = adata.var["feature_type"].astype(str).str.lower()
        return bool(ft.str.contains("control|blank|negative").any())
    return False


def _run_orchestrator_smoke(cohort: dict[str, Any]) -> list[str]:
    """Run lightweight smoke assertions for ``annotation_quality`` and ``run_signal_qc``."""
    notes: list[str] = []
    a = cohort["adata"]
    lk = cohort["label_key"]
    layer = cohort["layer"]
    markers = cohort["marker_sets"]

    if lk and lk in a.obs:
        aq_no_m = sam.annotation_quality(a, label_key=lk, marker_sets=None, embedding="X_pca", subsample=500, compute_aqi=True)
        if aq_no_m.get("status") != "ok":
            notes.append(f"{cohort['name']}: annotation_quality(marker_sets=None) status={aq_no_m.get('status')}")
        elif (aq_no_m.get("aqi") or {}).get("aqi") is not None:
            notes.append(f"{cohort['name']}: annotation_quality(marker_sets=None) returned non-None AQI")
        if markers:
            aq = sam.annotation_quality(a, label_key=lk, marker_sets=markers, embedding="X_pca", subsample=500, compute_aqi=True)
            if aq.get("status") != "ok":
                notes.append(f"{cohort['name']}: annotation_quality status={aq.get('status')}")

    sq = sam.run_signal_qc(a, do_moran=False, layer=layer)
    if sq.get("status") != "ok":
        notes.append(f"{cohort['name']}: run_signal_qc status={sq.get('status')}")
    return notes


def _spatial_target(a: Any, has_spatial: bool, sample_key: str | None) -> Any:
    """Return single-section view for multi-section spatial cohorts, else ``a``."""
    if has_spatial and sample_key and sample_key in a.obs:
        sec0 = sorted(a.obs[sample_key].astype(str).unique())[0]
        return a[a.obs[sample_key].astype(str) == sec0].copy()
    return a


def _subsample_adata(
    adata: Any,
    *,
    label_key: str | None,
    marker_sets: dict[str, list[str]] | None,
    max_cells: int | None,
    max_genes: int | None,
    layer: str | None,
    seed: int = 0,
) -> Any:
    """Deterministically subsample cells (stratified by label_key) and top-expressed genes."""
    out = adata
    rng = np.random.default_rng(seed)

    if max_cells is not None and out.n_obs > max_cells:
        if label_key and label_key in out.obs:
            labels = out.obs[label_key].astype(str).to_numpy()
            uniq, counts = np.unique(labels, return_counts=True)
            frac = max_cells / float(out.n_obs)
            alloc = np.maximum(1, np.floor(counts * frac).astype(int))
            alloc = np.minimum(alloc, counts)
            # Adjust total to match max_cells exactly.
            while int(alloc.sum()) > max_cells:
                cand = np.where(alloc > 1)[0]
                if cand.size == 0:
                    break
                drop_i = cand[int(np.argmax(alloc[cand]))]
                alloc[drop_i] -= 1
            while int(alloc.sum()) < max_cells:
                cand = np.where(alloc < counts)[0]
                if cand.size == 0:
                    break
                rem = counts[cand] * frac - alloc[cand]
                add_i = cand[int(np.argmax(rem))]
                alloc[add_i] += 1
            keep_idx = []
            for lab, n_take in zip(uniq, alloc):
                pos = np.flatnonzero(labels == lab)
                if n_take >= pos.size:
                    keep_idx.append(pos)
                else:
                    keep_idx.append(np.sort(rng.choice(pos, size=int(n_take), replace=False)))
            idx = np.sort(np.concatenate(keep_idx))
        else:
            idx = np.sort(rng.choice(out.n_obs, size=int(max_cells), replace=False))
        out = out[idx].copy()

    if max_genes is not None and out.n_vars > max_genes:
        mat = out.layers[layer] if (layer and layer in out.layers) else out.X
        if sp.issparse(mat):
            gene_sum = np.asarray(mat.sum(axis=0)).ravel()
        else:
            gene_sum = np.asarray(np.sum(mat, axis=0), dtype=np.float64).ravel()
        top_idx = list(np.argsort(-gene_sum)[: int(max_genes)])
        if marker_sets:
            var_to_i = {str(g): i for i, g in enumerate(out.var_names)}
            keep_set = set(top_idx)
            for genes in marker_sets.values():
                for g in genes:
                    gi = var_to_i.get(str(g))
                    if gi is not None:
                        keep_set.add(gi)
            g_idx = np.array(sorted(keep_set), dtype=int)
        else:
            g_idx = np.array(sorted(top_idx), dtype=int)
        out = out[:, g_idx].copy()

    return out


def _make_evaluator(cohort: dict[str, Any]) -> dict[str, Any]:
    label_key = cohort["label_key"]
    sample_key = cohort["sample_key"]
    layer = cohort["layer"]
    markers = cohort["marker_sets"]
    base_a = cohort["adata"]
    has_ctrl = _has_controls(base_a)
    has_area = "cell_area" in base_a.obs.columns
    has_labels = bool(label_key and label_key in base_a.obs.columns)
    has_truth = has_labels and "truth" in base_a.obs.columns
    has_spatial = "spatial" in base_a.obsm
    cal_model = _fit_calibration_model(base_a, markers, layer) if (markers and has_truth) else None

    def _eval_det(a: Any, ref: Any) -> dict[str, float]:
        out: dict[str, float] = {}

        # Annotation-independent signal QC metrics
        sp_res = sam.sparsity(a, layer=layer)
        if sp_res.get("status") == "ok":
            out["signal_qc.sparsity"] = float(sp_res["zero_fraction"])
        de_res = sam.detection_entropy(a, layer=layer)
        if de_res.get("status") == "ok":
            out["signal_qc.detection_entropy"] = float(de_res["median_detection_entropy"])
        tpc_res = sam.tx_per_cell(a, layer=layer)
        if tpc_res.get("status") == "ok":
            out["signal_qc.tx_per_cell"] = float(tpc_res["median_tx_per_cell"])
        if has_area and "cell_area" in a.obs.columns:
            tpa_res = sam.tx_per_area(a, layer=layer)
            if tpa_res.get("status") == "ok":
                out["signal_qc.tx_per_area"] = float(tpa_res["median_tx_per_area"])
        if has_ctrl:
            snr_res = sam.signal_to_noise(a, method="spatialqm", layer=layer)
            if snr_res.get("status") == "ok" and snr_res.get("mean_signal_ratio_log10") is not None:
                out["signal_qc.snr"] = float(snr_res["mean_signal_ratio_log10"])

        target = _spatial_target(a, has_spatial, sample_key)
        if has_spatial and has_ctrl:
            ms_res = sam.moran_signal(target, method="spatialqm", layer=layer)
            if ms_res.get("status") == "ok" and ms_res.get("median_gene_moran") is not None:
                out["signal_qc.moran"] = float(ms_res["median_gene_moran"])

        # Deterministic label-free marker metrics
        if markers:
            pc = sam.per_cell_confidence(a, markers, layer=layer)
            if pc.get("status") == "ok":
                out["per_cell_conf.margin"] = float(pc["mean_margin"])
                out["per_cell_conf.entropy"] = float(pc["mean_entropy"])

        if ref is not None:
            ncp_res = sam.ncp(a, ref, layer=layer)
            if ncp_res.get("status") == "ok" and ncp_res.get("ncp") is not None:
                out["ncp"] = float(ncp_res["ncp"])
            cs_res = sam.coexpression_similarity(
                a, ref, label_key=label_key if has_labels else None, ref_label_key="cell_type", layer=layer
            )
            if cs_res.get("status") == "ok" and cs_res.get("coexpression_similarity") is not None:
                out["coexpression_similarity"] = float(cs_res["coexpression_similarity"])

        if not has_labels:
            return out

        # External label metrics
        if has_truth:
            y_t = a.obs["truth"].astype(str).to_numpy()
            y_p = a.obs[label_key].astype(str).to_numpy()
            ext = sam.external_scores(y_true=y_t, y_pred=y_p)
            out["ext.macro_f1"] = float(ext["macro_f1"])
            ecs = sam.element_centric_similarity(y_t, y_p)
            if ecs.get("status") == "ok":
                out["ext.ecs"] = float(ecs["ecs"])
            comp = sam.composition_accuracy(y_true=y_t, y_pred=y_p)
            if comp.get("status") == "ok":
                out["composition.l1"] = float(comp["l1"])
                out["composition.jsd"] = float(comp["jsd"])
            if "X_pca" in a.obsm:
                ab = sam.avg_bio(a, label_key, "truth", embedding="X_pca")
                if ab.get("status") == "ok":
                    out["avg_bio"] = float(ab["avg_bio"])

        # Deterministic internal metric
        if "X_pca" in a.obsm:
            cl = sam.clisi(a, label_key, embedding="X_pca")
            if cl.get("status") == "ok":
                out["clisi"] = np.nan if cl.get("clisi") is None else float(cl["clisi"])

        # Marker-based deterministic label metrics + calibration
        if markers:
            fid = sam.marker_program_fidelity(a, label_key, markers, layer=layer)
            out["fid.mean_auc"] = np.nan if fid.get("mean_auc") is None else float(fid["mean_auc"])
            mgo = sam.marker_gene_overlap(a, label_key, markers, layer=layer)
            if mgo.get("status") == "ok" and mgo.get("mean_overlap") is not None:
                out["marker_gene_overlap"] = float(mgo["mean_overlap"])
            pmp = sam.pmp(a, markers, label_key, layer=layer)
            out["pmp"] = np.nan if pmp.get("mean_pmp") is None else float(pmp["mean_pmp"])
            if has_truth and set(a.obs["truth"].astype(str)).issubset(markers.keys()):
                proba, classes = _predict_proba(a, markers, layer, cal_model)
                y_t = a.obs["truth"].astype(str).to_numpy()
                y_p = a.obs[label_key].astype(str).to_numpy()
                conf = proba.max(axis=1)
                ece_res = sam.calibration_error(proba, classes, y_t)
                out["calibration_error"] = np.nan if ece_res.get("ece") is None else float(ece_res["ece"])
                out["multiclass_brier_score"] = float(sam.multiclass_brier_score(y_t, proba, classes))
                out["multiclass_brier_skill_score"] = float(sam.multiclass_brier_skill_score(y_t, proba, classes))
                out["binary_top1_brier"] = float(sam.binary_top1_brier(y_t, y_p, conf))
                out["smooth_ece"] = float(sam.smooth_ece(y_t, y_p, conf))
                out["signed_cal_bias_abs"] = abs(float(sam.signed_calibration_bias(y_t, y_p, conf)))
                out["risk_coverage_aurc"] = float(sam.risk_coverage_aurc(y_t, y_p, conf))

        if ref is not None:
            rel = sam.relative_pairwise_ct_expression(
                a, ref, label_key=label_key, ref_label_key="cell_type", layer=layer
            )
            val = rel.get("relative_pairwise_ct_expression")
            out["rel_pw_ct"] = np.nan if val is None else float(val)

        if sample_key and sample_key in a.obs and a.obs[sample_key].nunique() >= 2:
            isc = sam.inter_sample_consistency(a, label_key, sample_key, layer=layer)
            if isc.get("status") == "ok":
                out["isc.integrated"] = float(isc["integrated"])

        if has_spatial:
            sc = _spatial_coherence_with_fallback(target, label_key=label_key)
            if sc.get("status") == "ok":
                out["sc.mean_coherence"] = float(sc["mean_coherence"])
                out["sc.pas"] = float(sc["pas"])
                out["sc.chaos"] = float(sc["chaos"])
            rm = sam.residual_spatial_autocorrelation(
                target,
                label_key=label_key,
                layer=layer,
                exclude_controls=(layer is not None and has_ctrl),
            )
            out["resid_moran.explained"] = (
                np.nan if rm.get("explained_fraction") is None else float(rm["explained_fraction"])
            )
            out["resid_moran.residual"] = (
                np.nan if rm.get("residual_median_moran") is None else float(rm["residual_median_moran"])
            )
            if sample_key and sample_key in a.obs and a.obs[sample_key].nunique() >= 2:
                org = sam.spatial_organization_consistency(a, label_key=label_key, sample_key=sample_key)
                out["spatial_org.corr"] = np.nan if org.get("mean_corr") is None else float(org["mean_corr"])
                out["spatial_org.offdiag"] = (
                    np.nan if org.get("offdiag_mean_corr") is None else float(org["offdiag_mean_corr"])
                )
        return out

    def _eval_stoch(a: Any, ref: Any, seed: int = 0) -> dict[str, float]:
        out: dict[str, float] = {}

        if markers:
            cp = sam.crisp_purity(a, markers, layer=layer, n_null=10, seed=seed)
            if cp.get("status") == "ok":
                out["crisp_purity"] = float(cp["crisp_purity"])
            mc = sam.mecr(a, markers, layer=layer, n_null=10, seed=seed)
            if mc.get("status") == "ok":
                out["mecr"] = float(mc["mecr"])

        if not has_labels:
            return out

        if has_truth and has_spatial:
            y_t = a.obs["truth"].astype(str).to_numpy()
            y_p = a.obs[label_key].astype(str).to_numpy()
            sari = sam.spatial_ari(
                y_true=y_t,
                y_pred=y_p,
                coords=np.asarray(a.obsm["spatial"], dtype=np.float64),
                max_cells=1000,
                seed=seed,
            )
            if sari.get("status") == "ok":
                out["spatial_ari"] = float(sari["spari"])

        iv = None
        if "X_pca" in a.obsm:
            iv = sam.internal_validity(a, label_key, embedding="X_pca", subsample=1000, seed=seed)
            out["iv.integrated"] = np.nan if iv.get("integrated") is None else float(iv["integrated"])
            iso = sam.isolated_label_scores(a, label_key, embedding="X_pca", subsample=1000, seed=seed)
            if iso.get("status") == "ok":
                out["isolated_label.asw"] = np.nan if iso.get("asw") is None else float(iso["asw"])
                out["isolated_label.f1"] = np.nan if iso.get("f1") is None else float(iso["f1"])
            km = sam.kmeans_label_agreement(a, label_key, embedding="X_pca", seed=seed)
            if km.get("status") == "ok":
                out["kmeans_agreement.nmi"] = float(km["nmi"])
            if _HAS_IGRAPH:
                ld = sam.leiden_label_agreement(a, label_key, embedding="X_pca", seed=seed)
                if ld.get("status") == "ok":
                    out["leiden_agreement.nmi"] = float(ld["nmi"])

        if markers:
            aqi_res = sam.annotation_quality_index(a, label_key, markers, internal_validity_result=iv)
            out["annotation_quality_index"] = np.nan if aqi_res.get("aqi") is None else float(aqi_res["aqi"])

        if ref is not None:
            nmp = sam.nmp(a, ref, label_key, "cell_type", n_permutations=20, layer=layer, seed=seed)
            out["nmp"] = np.nan if nmp.get("nmp") is None else float(nmp["nmp"])

        if has_spatial:
            target = _spatial_target(a, has_spatial, sample_key)
            if markers:
                nc = _neighbor_contam_with_fallback(target, markers, label_key=label_key, layer=layer, seed=seed)
                if nc.get("status") == "ok" and nc.get("mean_contamination") is not None:
                    out["neighbor_contamination"] = float(nc["mean_contamination"])
            if _HAS_SQUIDPY:
                ns = sam.neighborhood_sanity(target, label_key=label_key, seed=seed)
                if ns.get("status") == "ok" and ns.get("self_enrichment"):
                    out["neighborhood_sanity"] = float(np.nanmean(ns["self_enrichment"]))

        return out

    return {"deterministic": _eval_det, "stochastic": _eval_stoch}


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [
            f"{row[c]:.4f}" if isinstance(row[c], (float, np.floating)) and pd.notna(row[c]) else str(row[c])
            for c in cols
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def classify_invariance_rows(report_df: pd.DataFrame) -> pd.DataFrame:
    """Tag invariance contract rows to separate structural exact identity (v0 == v_end) from non-trivial checks."""
    out = report_df.copy()
    if out.empty:
        out["invariance_kind"] = pd.Series(dtype=str)
        return out
    v0_num = pd.to_numeric(out["v0"], errors="coerce")
    ve_num = pd.to_numeric(out["v_end"], errors="coerce")
    exact_eq = v0_num.notna() & ve_num.notna() & (v0_num == ve_num)
    inv_role = out["role"].astype(str).isin(["must_be_invariant", "known_caveat"])
    out["invariance_kind"] = np.where(
        ~inv_role,
        "directional",
        np.where(
            ve_num.isna(),
            "nan_v_end",
            np.where(exact_eq, "structural_exact_eq", "nontrivial_check"),
        ),
    )
    return out


def main() -> None:
    """Execute behavioral contract checks on local (and optional ROI) cohorts and write report files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--include-roi", action="store_true", help="Include staged OpenProblems ROI cohorts from cache-dir.")
    ap.add_argument("--roi-only", action="store_true", help="Run only staged OpenProblems ROI cohorts (implies --include-roi).")
    ap.add_argument("--max-cells", type=int, default=None, help="Optional deterministic cell cap per cohort (stratified by label_key).")
    ap.add_argument("--max-genes", type=int, default=None, help="Optional deterministic gene cap per cohort (top expressed + markers).")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "augmentation" / "results")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cohorts: list[dict[str, Any]] = []
    if not args.roi_only:
        cohorts.extend(ds_reg.load_local_cohorts())
    if args.include_roi or args.roi_only:
        cohorts.extend(ds_reg.load_roi_cohorts(args.cache_dir))

    if args.max_cells is not None or args.max_genes is not None:
        for cohort in cohorts:
            cohort["adata"] = _subsample_adata(
                cohort["adata"],
                label_key=cohort["label_key"],
                marker_sets=cohort["marker_sets"],
                max_cells=args.max_cells,
                max_genes=args.max_genes,
                layer=cohort["layer"],
                seed=0,
            )

    all_summaries = []
    cohort_rows = []
    smoke_notes: list[str] = []

    for cohort in cohorts:
        smoke_notes.extend(_run_orchestrator_smoke(cohort))
        ev = _make_evaluator(cohort)
        lk = cohort["label_key"] or "cell_type"
        res = sam.verify_metric_contracts(
            cohort["adata"],
            ev,
            reference=cohort["reference"],
            seeds=tuple(range(args.seeds)),
            label_key=lk,
            sample_key=cohort["sample_key"],
            layer=cohort["layer"],
            perturbation_kwargs=cohort["perturbation_kwargs"],
        )
        if res.get("status") == "skipped":
            cohort_rows.append(
                {
                    "dataset": cohort["name"],
                    "independence_class": cohort["independence_class"],
                    "tier": cohort["tier"],
                    "status": "skipped",
                    "n_checks": 0,
                    "n_passed": 0,
                    "n_failed": 0,
                    "n_caveats": 0,
                    "n_skipped": 0,
                }
            )
            continue
        s = res["summary"].copy()
        s.insert(0, "dataset", cohort["name"])
        s["independence_class"] = cohort["independence_class"]
        s["tier"] = cohort["tier"]
        all_summaries.append(s)
        cohort_rows.append(
            {
                "dataset": cohort["name"],
                "independence_class": cohort["independence_class"],
                "tier": cohort["tier"],
                "status": res["status"],
                "n_checks": res["n_checks"],
                "n_passed": res["n_passed"],
                "n_failed": res["n_failed"],
                "n_caveats": res["n_caveats"],
                "n_skipped": res["n_skipped"],
            }
        )

    report_df = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()
    report_df = classify_invariance_rows(report_df)
    report_df.to_csv(args.out / "contract_report.csv", index=False)
    cohort_df = pd.DataFrame(cohort_rows)
    roi_df = ds_reg.roi_inventory(args.cache_dir)

    md = [
        "# Metric Augmentation & Behavioral Contract Report (v2 Tier A)",
        "",
        "## Cohort Summary (Stratified by Ground-Truth Independence Class)",
        "",
    ]
    for ind_cls, sub_c in cohort_df.groupby("independence_class", sort=True):
        md.extend([f"### `{ind_cls}`", "", _md_table(sub_c), ""])

    if not report_df.empty:
        n_inv_triv = int(((report_df["role"] == "must_be_invariant") & (report_df["invariance_kind"] == "structural_exact_eq")).sum())
        n_inv_nt = int(((report_df["role"] == "must_be_invariant") & (report_df["invariance_kind"] == "nontrivial_check")).sum())
        n_cav_triv = int(((report_df["role"] == "known_caveat") & (report_df["invariance_kind"] == "structural_exact_eq")).sum())
        n_cav_nan = int(((report_df["role"] == "known_caveat") & report_df["v_end"].isna()).sum())
        fb_df = report_df[report_df["verdict"] == "fail_blind"]
        md.extend(
            [
                "## Invariance Non-Triviality & Fail-Blind Audit (`INT-NEW-12`)",
                "",
                f"- `must_be_invariant` exact `v0 == v_end` (structural): {n_inv_triv}",
                f"- `must_be_invariant` non-trivial (`v0 != v_end`): {n_inv_nt}",
                f"- `known_caveat` exact `v0 == v_end` (structural): {n_cav_triv}",
                f"- `known_caveat` NaN `v_end`: {n_cav_nan}",
                f"- `fail_blind` count: {len(fb_df)}",
                "",
            ]
        )
        if not fb_df.empty:
            md.extend([_md_table(fb_df[["dataset", "metric", "perturbation", "role", "v0", "v_end", "rho", "threshold"]]), ""])

    if smoke_notes:
        md.extend(["## Orchestrator Smoke Notes", "", *[f"- {n}" for n in smoke_notes], ""])
    else:
        md.extend(["## Orchestrator Smoke Checks", "", "- All `annotation_quality` and `run_signal_qc` smoke assertions passed.", ""])

    md.extend(
        [
            "## Top 5 Highest-ROI OpenProblems Dataset Picks",
            "",
            _md_table(roi_df),
            "",
            "## Per-Contract Verdicts",
            "",
            _md_table(
                report_df[
                    [
                        "dataset",
                        "independence_class",
                        "metric",
                        "perturbation",
                        "role",
                        "verdict",
                        "v0",
                        "v_end",
                        "rho",
                        "sd0",
                        "thr_source",
                        "first_level",
                    ]
                ]
            )
            if len(report_df)
            else "_No contracts executed._",
            "",
        ]
    )
    (args.out / "summary.md").write_text("\n".join(md))
    print(cohort_df.to_string(index=False))
    if smoke_notes:
        print("SMOKE NOTES:", smoke_notes)


if __name__ == "__main__":
    main()
