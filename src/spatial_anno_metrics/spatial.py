"""Spatial label-quality metrics: does the cell-type label make SPATIAL sense.

The reference-free spatial regime the package was named for but only covered on the *signal* side
(``signal_qc.moran_signal`` scores the data, not the labels). These score the LABELS against the
tissue geometry:

* :func:`spatial_coherence` - per-cell fraction of spatial neighbors sharing the label, the dataset PAS
  (Percentage of Abnormal Spots) and CHAOS, both as defined by Shang & Zhou 2022.
* :func:`neighborhood_sanity` - flags cell types whose strongest neighborhood-enrichment partner is
  a DIFFERENT type (a systematic-mislabeling smell), via a squidpy permutation null.
* :func:`neighbor_contamination` - per-cell share of counts on markers of the ADJACENT cell types
  (spillover from neighbors) + a directed source x target matrix (SegTraQ ``contamination_strength``),
  with a baseline from same-type cells away from the source and a permutation p-value.

Per-cell values go to ``obs[key_added]`` (default ``sam_<name>``) and the scalar summary to
``uns['sam'][<function name>]``. A spatial graph these functions build is cached in
``obsp['spatial_connectivities']`` when none is there (see ``graph=`` in each function).

**Caveat (load-bearing):** coherence, PAS and CHAOS detect *random* label noise only. They are blind to a
compact mislabelled patch, they *rise* when two neighbouring types are merged into one label, and they fall
for correctly labelled infiltrating cells. Use them to DOWN-WEIGHT / flag, never to hard-delete. Source:
SpatialScribe QC Layer-6; grounded in Salas et al. Nat Methods 2025. Depends on: numpy, scipy; squidpy
(builds the spatial graph). See ``docs/cell-annotation-quality-metrics.md`` §3e.
"""
from __future__ import annotations

import numpy as np

from ._utils import _squidpy, _store
from ._validate import check_labels, dictionary_coverage, get_counts, skip
from .thresholds import value as _thr

__all__ = [
    "spatial_coherence",
    "neighborhood_sanity",
    "neighbor_contamination",
    "residual_spatial_autocorrelation",
    "spatial_organization_consistency",
]
_GRAPH_TAG = "sam_graph"          # uns['spatial_neighbors'][_GRAPH_TAG]: which graph this module cached


def _spatial_graph(adata, n_neighs: int, graph: str | None = None):
    """``(CSR connectivities, description)``; row i lists cell i's neighbours.

    ``graph=None``: a graph in ``obsp['spatial_connectivities']`` that was put there by hand (no
    ``uns['spatial_neighbors']``) is used as it is; one this module cached with the same settings is reused;
    otherwise a squidpy kNN graph of ``n_neighs`` is built. ``"delaunay"``: a squidpy Delaunay graph.
    ``"obsp"``: ``obsp['spatial_connectivities']`` as it is. A built graph is cached on ``adata`` only when
    ``obsp`` holds none, so a graph built elsewhere (another ``n_neighs``, ``moran_signal``) is never reused
    by mistake nor overwritten.
    """
    import anndata as ad
    import pandas as pd
    from scipy.sparse import csr_matrix

    if graph not in (None, "delaunay", "obsp"):
        raise ValueError(f"graph must be None, 'delaunay' or 'obsp', got {graph!r}")
    have = "spatial_connectivities" in adata.obsp
    meta = adata.uns.get("spatial_neighbors", {}) if have else {}
    if graph == "obsp" or (have and graph is None and not meta):
        if not have:
            raise ValueError("graph='obsp' needs adata.obsp['spatial_connectivities']")
        return csr_matrix(adata.obsp["spatial_connectivities"]), "obsp"
    want = "delaunay" if graph == "delaunay" else f"knn(n_neighs={n_neighs})"
    if have and meta.get(_GRAPH_TAG) == want:
        return csr_matrix(adata.obsp["spatial_connectivities"]), want
    if "spatial" not in adata.obsm:
        return None, "no obsm['spatial'] or reusable obsp['spatial_connectivities']"
    xy = np.asarray(adata.obsm["spatial"], dtype=float)
    if xy.ndim != 2 or xy.shape[0] != adata.n_obs or xy.shape[1] < 1 or not np.all(np.isfinite(xy)):
        return None, "obsm['spatial'] must be a finite 2D coordinate matrix"
    if graph == "delaunay":
        if adata.n_obs < 4 or xy.shape[1] < 2:
            return None, "delaunay graph needs >= 4 cells in >= 2D coordinates"
        kw = {"delaunay": True}
    else:
        if adata.n_obs < 2 or n_neighs < 1:
            return None, "knn graph needs >= 2 cells and n_neighs >= 1"
        kw = {"n_neighs": int(min(n_neighs, adata.n_obs - 1))}
    target = (ad.AnnData(obs=pd.DataFrame(index=adata.obs_names), obsm={"spatial": adata.obsm["spatial"]})
              if have else adata)
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            _squidpy().gr.spatial_neighbors(target, coord_type="generic", **kw)
    except Exception as e:
        return None, f"spatial_neighbors failed: {e}"
    if target is adata:
        adata.uns["spatial_neighbors"][_GRAPH_TAG] = want
    return csr_matrix(target.obsp["spatial_connectivities"]), want


def _chaos(adata, labels: np.ndarray) -> float:
    """Shang & Zhou 2022 CHAOS (Methods; SpatialPCA ``fx_CHAOS``).

    Coordinates scaled per axis (mean 0, sd 1), then the mean over all cells of the distance to the nearest
    cell with the same label; a label held by one cell adds 0 but counts in N. Re-implemented from the
    paper's definition (no code copied). NaN without ``obsm['spatial']``.
    """
    from scipy.spatial import cKDTree

    if "spatial" not in adata.obsm:
        return float("nan")
    xy = np.asarray(adata.obsm["spatial"], dtype=float)
    if xy.ndim != 2 or xy.shape[0] != len(labels) or xy.shape[1] < 1 or not np.all(np.isfinite(xy)):
        return float("nan")
    sd = xy.std(axis=0, ddof=1)
    z = (xy - xy.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    tot = 0.0
    for t in np.unique(labels):
        p = z[labels == t]
        if len(p) > 1:
            tot += float(cKDTree(p).query(p, k=2)[0][:, 1].sum())
    return tot / len(labels)


def spatial_coherence(adata, label_key: str = "cell_type", n_neighs: int = _thr("spatial", "coherence_n_neighs"),
                      pas_threshold: float = _thr("spatial", "pas_threshold"), *, graph: str | None = None,
                      key_added: str = "sam_spatial_coherence") -> dict:
    """Per-cell fraction of same-label spatial neighbours, plus the dataset PAS and CHAOS.

    PAS (Percentage of Abnormal Spots; Shang & Zhou 2022, doi 10.1038/s41467-022-34879-1) is the fraction of
    cells whose same-label neighbour fraction is ``<= pas_threshold``; the defaults (10 nearest neighbours,
    0.4) are the paper's "label differs from at least six of its ten neighbours". A cell with no neighbour
    counts as normal. CHAOS (same paper) is the mean distance from each cell to its nearest same-label cell
    on per-axis standardised coordinates. Lower PAS and CHAOS = spatially smoother labels.

    These detect *random* label noise only: they are blind to a compact mislabelled patch, they rise
    (look better) when two neighbouring types are merged into one label, and they fall for correctly
    labelled infiltrating cells. Use them to down-weight or flag, never to drop cells or to rank
    annotations by correctness.

    Parameters
    ----------
    adata : anndata.AnnData
        Cells with ``obs[label_key]`` and ``obsm['spatial']`` (or a graph in ``obsp``, see ``graph``).
    label_key : str
        Label column in ``adata.obs``.
    n_neighs : int
        Size of the kNN graph built when one is needed (Shang & Zhou: 10; 0.6.x: 15).
    pas_threshold : float
        Same-label fraction at or below which a cell is abnormal (inclusive; 0.6.x used ``< 0.2``).
    graph : {None, "delaunay", "obsp"}
        ``None``: a hand-made ``obsp['spatial_connectivities']`` (no ``uns['spatial_neighbors']``) is used as
        it is and ``n_neighs`` is then ignored; otherwise a kNN graph of ``n_neighs`` (a cached graph with
        other settings is not reused). ``"delaunay"``: squidpy Delaunay. ``"obsp"``: the obsp graph as it is.
    key_added : str
        ``obs`` column for the per-cell fraction (NaN for a cell without neighbours).

    Returns
    -------
    dict
        ``{status, pas, chaos, mean_coherence, n_neighs, pas_threshold, graph}``; ``chaos`` is NaN without
        ``obsm['spatial']``; ``graph`` names the graph used. Fewer than 2 labels -> a skip.
        Writes ``obs[key_added]`` and ``uns['sam']['spatial_coherence']``, and caches the graph it builds when
        ``obsp`` holds none.
    """
    from scipy.sparse import csr_matrix

    labels = check_labels(adata, label_key)
    if len(np.unique(labels)) < 2:
        return skip(f"need >= 2 labels in adata.obs[{label_key!r}], found {len(np.unique(labels))}")
    A, how = _spatial_graph(adata, n_neighs, graph)
    if A is None:
        return skip(how)

    cats = {c: i for i, c in enumerate(np.unique(labels))}
    lab_idx = np.array([cats[lb] for lb in labels])
    onehot = csr_matrix((np.ones(adata.n_obs), (np.arange(adata.n_obs), lab_idx)),
                        shape=(adata.n_obs, len(cats)))
    same = np.asarray((A @ onehot)[np.arange(adata.n_obs), lab_idx]).ravel()
    deg = np.asarray(A.sum(1)).ravel()
    if not (deg > 0).any():
        return skip("spatial graph has no edges (all cells have degree 0)")
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(deg > 0, same / deg, np.nan)
    adata.obs[key_added] = frac

    pas = float(np.mean(np.nan_to_num(frac, nan=1.0) <= pas_threshold))
    out = {"status": "ok", "pas": pas, "chaos": _chaos(adata, labels), "mean_coherence": float(np.nanmean(frac)),
           "n_neighs": n_neighs, "pas_threshold": pas_threshold, "graph": how}
    _store(adata, "spatial_coherence", out, key_added)
    return out


def neighborhood_sanity(adata, label_key: str = "cell_type", n_neighs: int = _thr("spatial", "sanity_n_neighs"),
                        seed: int = 0, *, graph: str | None = None) -> dict:
    """Flag cell types whose strongest spatial neighbourhood-enrichment partner is another type.

    A healthy annotation self-associates spatially. Runs squidpy's neighbourhood enrichment (permutation
    z-score) and flags any type whose STRONGEST partner is a different type - a mild systematic-mislabeling
    smell (two labels that are really one, a swap, or two types forced together). Reference-free (labels +
    coords). Runs on a copy of the label column with unused levels dropped, so the caller's column is left as
    it is.

    Parameters
    ----------
    adata : anndata.AnnData
        Cells with ``obs[label_key]`` and ``obsm['spatial']`` (or a graph in ``obsp``).
    label_key : str
        Label column in ``adata.obs``.
    n_neighs : int
        Size of the kNN graph built when one is needed.
    seed : int
        Seed of squidpy's permutations.
    graph : {None, "delaunay", "obsp"}
        Which spatial graph to use, as in :func:`spatial_coherence`.

    Returns
    -------
    dict
        ``{status, categories, self_enrichment (diagonal z), suspicious [{type, stronger_with, self_z,
        cross_z}], graph}``. Fewer than 2 labels -> a skip. Writes nothing but the graph cache
        (``obsp['spatial_connectivities']``, ``obsp['spatial_distances']``, ``uns['spatial_neighbors']``) when
        it builds a graph and ``obsp`` holds none.
    """
    import anndata as ad
    import pandas as pd

    labels = check_labels(adata, label_key)
    if len(np.unique(labels)) < 2:
        return skip(f"need >= 2 labels in adata.obs[{label_key!r}], found {len(np.unique(labels))}")
    sq = _squidpy()
    A, how = _spatial_graph(adata, n_neighs, graph)
    if A is None:
        return skip(how)
    col = adata.obs[label_key]
    col = (col.cat.remove_unused_categories() if isinstance(col.dtype, pd.CategoricalDtype)
           else col.astype("category"))
    tmp = ad.AnnData(obs=pd.DataFrame({label_key: col}))
    tmp.obsp["spatial_connectivities"] = A
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        z = np.asarray(sq.gr.nhood_enrichment(tmp, cluster_key=label_key, seed=seed, show_progress_bar=False,
                                              copy=True)[0])
    cats = list(col.cat.categories)
    diag = np.diag(z) if z.ndim == 2 and z.shape[0] == z.shape[1] else np.array([])

    suspicious = []
    if z.ndim == 2 and z.shape[0] > 1:
        for i, c in enumerate(cats):
            if not np.isfinite(z[i][i]):
                continue
            j = int(np.nanargmax(z[i]))
            if j != i and z[i][j] > z[i][i]:
                suspicious.append({"type": str(c), "stronger_with": str(cats[j]),
                                   "self_z": float(z[i][i]), "cross_z": float(z[i][j])})
    return {"status": "ok", "categories": [str(c) for c in cats],
            "self_enrichment": [float(x) for x in diag], "suspicious": suspicious, "graph": how}


def _perm_p(v1: np.ndarray, v0: np.ndarray, n_perm: int, rng) -> float:
    """One-sided permutation p of ``mean(v1) - mean(v0) > 0``.

    The group labels are shuffled over the pooled values; ``(1 + #null >= observed) / (1 + n_perm)``. NaN
    when ``n_perm`` is 0 or a group is empty.
    """
    if n_perm <= 0 or not len(v1) or not len(v0):
        return float("nan")
    pool = np.concatenate([v1, v0])
    n1, n0, n_all, tot = len(v1), len(v0), len(pool), float(pool.sum())
    obs = v1.mean() - v0.mean()
    idx = rng.permuted(np.broadcast_to(np.arange(n_all), (n_perm, n_all)), axis=1)[:, :n1]
    s1 = pool[idx].sum(axis=1)
    null = s1 / n1 - (tot - s1) / n0
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))


def _marker_sets(marker_sets: dict, panel) -> tuple[dict, dict]:
    """``(positive, negative)`` on-panel gene sets keyed by ``str(label)``.

    ``negative`` holds only the types given in SegTraQ's ``{"positive": [...], "negative": [...]}`` form with
    a ``"negative"`` list.
    """
    pos, neg = {}, {}
    for ct, mk in marker_sets.items():
        if isinstance(mk, dict):
            pos[str(ct)] = {g for g in mk.get("positive", []) if g in panel}
            if "negative" in mk:
                neg[str(ct)] = {g for g in mk["negative"] if g in panel}
        else:
            pos[str(ct)] = {g for g in mk if g in panel}
    return pos, neg


def neighbor_contamination(adata, marker_sets: dict, label_key: str = "cell_type",
                           n_neighs: int = _thr("spatial", "contamination_n_neighs"),
                           require_neighbor_expression: bool = True, *, graph: str | None = None,
                           n_perm: int = _thr("spatial", "contamination_n_perm"), seed: int = 0,
                           layer: str | None = "counts", key_added: str = "sam_neighbor_contamination") -> dict:
    """Spillover from ADJACENT cells, per cell and per directed (source, target) type pair.

    For a cell of type t, a gene is a local contaminant when it is a marker of a type s touching the cell and
    a negative of t; with ``require_neighbor_expression`` a touching s cell must also detect it. A gene two
    touching sources share counts once. The per-cell value is the cell's counts on its local contaminants /
    its total counts. Re-implements SegTraQ's ``contamination_strength`` (github.com/LazDaria/SegTraQ),
    vectorised and sparse over cells; row i of the graph lists cell i's neighbours, as in SegTraQ.

    t's negatives are, by default, every marker of another type that is not a marker of t. A nested pair
    (one type's set inside the other's, e.g. ``T`` in ``CD4 T``) is hierarchical, not spillover, and is
    skipped, as ``purity.mecr`` skips it. SegTraQ's explicit form ``{type: {"positive": [...], "negative":
    [...]}}`` sets t's negatives to its list (contaminant = a listed negative of t that s lists as positive).

    The raw value cannot separate spillover from real co-expression: a gene t truly expresses scores the
    same next to s as anywhere. ``baseline`` is the same share in t cells with no s neighbour, ``excess`` the
    raw value minus that baseline, and ``p_value`` a one-sided permutation test of the excess (the "touches
    s" label shuffled over the t cells). The baseline counts all of s's contaminant genes while the raw value
    counts only those a neighbour detects, so the excess errs low; spatially clustered border cells make the
    p-value optimistic when expression drifts smoothly across the tissue.

    Parameters
    ----------
    adata : anndata.AnnData
        Cells with counts, ``obs[label_key]`` and ``obsm['spatial']`` (or a graph in ``obsp``).
    marker_sets : dict
        ``{label: [genes]}`` or ``{label: {"positive": [...], "negative": [...]}}`` (``"negative"`` optional;
        both forms may be mixed). Keys are matched to labels as strings, so int keys work for int labels.
        Off-panel genes are dropped.
    label_key : str
        Label column in ``adata.obs``.
    n_neighs : int
        Size of the kNN graph built when one is needed.
    require_neighbor_expression : bool
        Count a gene only when a touching source cell detects it (SegTraQ's default).
    graph : {None, "delaunay", "obsp"}
        Which spatial graph to use, as in :func:`spatial_coherence`; ``"delaunay"`` is SegTraQ's default.
    n_perm : int
        Permutations for ``p_value`` (0 = no test, NaN p-values).
    seed : int
        Seed of the permutations.
    layer : str or None
        Count matrix (see ``_validate.get_counts``).
    key_added : str
        ``obs`` column for the per-cell value (NaN when no other marker-set type that could spill into the
        cell touches it, when its type has no marker set, or when it has no counts).

    Returns
    -------
    dict
        ``{status, mean_contamination, n_evaluable, source_target, n_source_target, baseline, n_baseline,
        excess, p_value, split_slope, split_corr, distance_corr, distance_curve, no_dict_frac,
        labels_without_markers, graph, n_perm, matrix}``. The frames are source (rows) x target (columns):
        ``source_target`` the mean per-cell contamination over the ``n_source_target`` evaluable target cells
        (NaN, not 0, where no target cell touches the source, as in SegTraQ), ``baseline`` over the
        ``n_baseline`` target cells touching no source cell. ``split_slope`` and ``split_corr`` (after Bilous
        et al. *Nat Methods* 2026, SPLIT) regress/correlate each target cell's ``(s, t)`` contaminant marker
        share against ``s``'s share of the cell's spatial neighbours (> 0 under spillover, ~0 under uniform
        co-expression). When ``obsm['spatial']`` is present, ``distance_corr`` (Spearman r) and
        ``distance_curve`` (4 quantile distance bins) track contaminant marker share vs Euclidean distance to
        the nearest ``s`` cell (CellSPA readout: < 0 and decaying with distance under spillover).
        ``no_dict_frac`` / ``labels_without_markers`` disclose the cells whose label has no on-panel marker
        set: they are never scored. Fewer than 2 labels with an on-panel marker set, or no evaluable cell,
        -> a skip (nothing written; the coverage keys are added).
    """
    import pandas as pd
    import scipy.sparse as sps
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr

    labels = check_labels(adata, label_key)
    mat, matrix = get_counts(adata, layer)
    panel = {g: i for i, g in enumerate(adata.var_names)}
    pos, neg = _marker_sets(marker_sets, panel)
    cov = dictionary_coverage(labels, pos)
    types = [t for t in np.unique(labels) if pos.get(t)]
    if len(types) < 2:
        return {**skip(f"need >= 2 labels in adata.obs[{label_key!r}] with an on-panel marker set, "
                       f"found {len(types)}"), **cov}
    A, how = _spatial_graph(adata, n_neighs, graph)
    if A is None:
        return {**skip(how), **cov}

    def pair_genes(s, t):
        if t in neg:
            return pos[s] & neg[t]
        return pos[s] - pos[t] if pos[t] - pos[s] else set()     # nested (t inside s): hierarchical, skip

    pairs = {(s, t): sorted(pair_genes(s, t)) for s in types for t in types if s != t}
    pairs = {k: g for k, g in pairs.items() if g}
    genes = sorted(set().union(*pairs.values())) if pairs else []
    col = {g: j for j, g in enumerate(genes)}
    Xm = sps.csr_matrix(mat[:, [panel[g] for g in genes]])          # cells x contaminant genes, sparse
    total = np.asarray(mat.sum(axis=1)).ravel().astype(float)
    A_bin = (A > 0).astype(float).tocsc()
    deg = np.asarray(A_bin.sum(axis=1)).ravel()
    xy = np.asarray(adata.obsm["spatial"], dtype=float) if "spatial" in adata.obsm else None
    if xy is not None and (xy.ndim != 2 or xy.shape[0] != adata.n_obs or xy.shape[1] < 1 or not np.all(np.isfinite(xy))):
        xy = None
    rng = np.random.default_rng(seed)

    frames = {k: pd.DataFrame(np.nan, index=types, columns=types)
              for k in ("source_target", "n_source_target", "baseline", "n_baseline", "excess", "p_value",
                        "split_slope", "split_corr", "distance_corr")}
    curve_rows = []
    rows, cols = [], []                                # (cell, gene) local contaminants, OR-ed over sources
    for s in types:
        src = np.flatnonzero(labels == s)
        As = A_bin[:, src]
        s_nb_all = np.asarray(As.sum(axis=1)).ravel()
        adj = s_nb_all > 0                             # touches an s cell
        tree_s = cKDTree(xy[src]) if xy is not None and len(src) > 0 else None
        nb = (As @ (Xm[src] > 0).astype(float)).tocsr() if require_neighbor_expression else None
        for t in types:
            g = [col[x] for x in pairs.get((s, t), [])]
            if not g:
                continue
            tgt = np.flatnonzero((labels == t) & (total > 0))
            if not len(tgt):
                continue
            xs = Xm[tgt][:, g]
            y_all = np.asarray(xs.sum(axis=1)).ravel() / total[tgt]
            deg_t = deg[tgt]
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.where(deg_t > 0, s_nb_all[tgt] / deg_t, np.nan)
            m_sh = np.isfinite(share) & np.isfinite(y_all)
            if m_sh.sum() >= 3 and share[m_sh].std() > 0:
                sh_c = share[m_sh] - share[m_sh].mean()
                y_c = y_all[m_sh] - y_all[m_sh].mean()
                denom_sh = float(np.dot(sh_c, sh_c))
                frames["split_slope"].loc[s, t] = float(np.dot(sh_c, y_c) / denom_sh)
                y_norm = float(np.sqrt(np.dot(y_c, y_c)))
                frames["split_corr"].loc[s, t] = (float(np.dot(sh_c, y_c) / (np.sqrt(denom_sh) * y_norm))
                                                  if y_norm > 0 else 0.0)
            if tree_s is not None:
                d_st = tree_s.query(xy[tgt], k=1)[0]
                m_d = np.isfinite(d_st) & np.isfinite(y_all)
                if m_d.sum() >= 3 and d_st[m_d].std() > 0:
                    frames["distance_corr"].loc[s, t] = (
                        float(spearmanr(d_st[m_d], y_all[m_d]).statistic) if y_all[m_d].std() > 0 else 0.0)
                if m_d.sum() >= 4 and d_st[m_d].max() > d_st[m_d].min():
                    edges = np.unique(np.quantile(d_st[m_d], np.linspace(0.0, 1.0, 5)))
                    if len(edges) >= 2:
                        b_idx = np.clip(np.searchsorted(edges[1:-1], d_st[m_d], side="left"), 0, len(edges) - 2)
                        for b in range(len(edges) - 1):
                            in_b = b_idx == b
                            if in_b.any():
                                curve_rows.append({
                                    "source": s, "target": t, "bin": int(b),
                                    "r_min": float(edges[b]), "r_max": float(edges[b + 1]),
                                    "mean_distance": float(d_st[m_d][in_b].mean()),
                                    "mean_contamination": float(y_all[m_d][in_b].mean()),
                                    "n_cells": int(in_b.sum()),
                                })
            if require_neighbor_expression:           # an s neighbour detects the gene
                hit = nb[tgt][:, g] > 0
            else:                                      # any s neighbour
                hit = sps.csr_matrix(np.repeat(adj[tgt, None], len(g), axis=1))
            ok = hit.getnnz(axis=1) > 0
            if not ok.any():
                continue
            v1 = np.asarray(xs.multiply(hit).sum(axis=1)).ravel()[ok] / total[tgt][ok]
            far = ~adj[tgt]
            v0 = np.asarray(xs[far].sum(axis=1)).ravel() / total[tgt][far]
            base = float(v0.mean()) if len(v0) else float("nan")
            for k, v in (("source_target", v1.mean()), ("n_source_target", ok.sum()), ("baseline", base),
                         ("n_baseline", len(v0)), ("excess", v1.mean() - base),
                         ("p_value", _perm_p(v1, v0, n_perm, rng))):
                frames[k].loc[s, t] = v
            r, c = hit.nonzero()
            rows.append(tgt[r])
            cols.append(np.asarray(g)[c])

    if not rows:
        return {**skip("no cell touches another marker-set type that could spill into it"), **cov}
    distance_curve = pd.DataFrame(
        curve_rows,
        columns=["source", "target", "bin", "r_min", "r_max", "mean_distance", "mean_contamination", "n_cells"],
    )
    r, c = np.concatenate(rows), np.concatenate(cols)
    local = sps.csr_matrix((np.ones(len(r)), (r, c)), shape=Xm.shape) > 0   # duplicates (two sources) -> once
    evaluable = local.getnnz(axis=1) > 0
    frac = np.full(adata.n_obs, np.nan)
    frac[evaluable] = np.asarray(Xm.multiply(local).sum(axis=1)).ravel()[evaluable] / total[evaluable]
    adata.obs[key_added] = frac
    out = {"status": "ok", "mean_contamination": float(np.nanmean(frac)), "n_evaluable": int(evaluable.sum()),
           **frames, "distance_curve": distance_curve, **cov, "graph": how, "n_perm": int(n_perm),
           "matrix": matrix}
    _store(adata, "neighbor_contamination", out, key_added)
    return out


def _knn_weight_matrix(xy: np.ndarray, n_neighs: int):
    """Row-standardized spatial k-NN CSR weight matrix (zero self-loops) using cKDTree.

    Explicitly excludes self index ``i`` and splits boundary-shell distance ties
    symmetrically across all equidistant neighbors at the ``k``-th distance so results
    are invariant to row ordering even with duplicate coordinates or regular grids.
    """
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    xy = np.asarray(xy, dtype=np.float64)
    n = xy.shape[0]
    if n <= 1 or n_neighs < 1:
        return csr_matrix((n, n), dtype=np.float64)
    k_eff = min(int(n_neighs), n - 1)
    tree = cKDTree(xy)
    k_q = min(k_eff + 2, n)
    dists, indices = tree.query(xy, k=k_q)
    cand = indices[:, : k_eff + 1]
    hit = cand == np.arange(n)[:, None]
    if n <= k_eff + 1:
        pos = hit.argmax(axis=1)
        col = np.broadcast_to(np.arange(k_eff), (n, k_eff))
        nbrs = np.take_along_axis(cand, col + (col >= pos[:, None]), axis=1)
        rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
        cols = nbrs.ravel().astype(np.int32)
        data = np.full(rows.size, 1.0 / float(k_eff), dtype=np.float64)
        return csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)

    d_k = dists[:, k_eff]
    d_next = dists[:, k_eff + 1]
    tol = 1e-12 * np.maximum(1.0, d_k)
    fast = hit.any(axis=1) & (d_next > d_k + tol)

    row_parts, col_parts, val_parts = [], [], []
    if fast.any():
        fast_idx = np.flatnonzero(fast).astype(np.int32)
        pos = hit[fast].argmax(axis=1)
        col = np.broadcast_to(np.arange(k_eff), (fast_idx.size, k_eff))
        nbrs = np.take_along_axis(cand[fast], col + (col >= pos[:, None]), axis=1)
        row_parts.append(np.repeat(fast_idx, k_eff))
        col_parts.append(nbrs.ravel().astype(np.int32))
        val_parts.append(np.full(fast_idx.size * k_eff, 1.0 / float(k_eff), dtype=np.float64))

    tied_idx = np.flatnonzero(~fast)
    if tied_idx.size:
        balls = tree.query_ball_point(xy[tied_idx], r=d_k[tied_idx] + tol[tied_idx])
        for pos_i, i in enumerate(tied_idx):
            nbr = np.asarray([j for j in balls[pos_i] if j != i], dtype=np.int32)
            if nbr.size == 0:
                continue
            d = np.linalg.norm(xy[nbr] - xy[i], axis=1)
            strict = d < d_k[i] - tol[i]
            n_strict = int(strict.sum())
            n_tie = int(nbr.size - n_strict)
            if n_tie == 0 or n_strict >= k_eff:
                sel = nbr[strict] if n_strict >= k_eff else nbr
                w = np.full(sel.size, 1.0 / float(sel.size), dtype=np.float64)
            else:
                sel = nbr
                w = np.empty(nbr.size, dtype=np.float64)
                w[strict] = 1.0 / float(k_eff)
                w[~strict] = (1.0 - float(n_strict) / float(k_eff)) / float(n_tie)
            row_parts.append(np.full(sel.size, i, dtype=np.int32))
            col_parts.append(sel)
            val_parts.append(w)

    if not row_parts:
        return csr_matrix((n, n), dtype=np.float64)
    return csr_matrix(
        (np.concatenate(val_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(n, n),
        dtype=np.float64,
    )


def _row_standardize_graph(A):
    """Return binary-or-weighted CSR copy of ``A`` with zero diagonal and row sums normalized to 1."""
    from scipy.sparse import csr_matrix, diags

    W = csr_matrix(A, dtype=np.float64).copy()
    W.setdiag(0.0)
    W.eliminate_zeros()
    rs = np.asarray(W.sum(axis=1)).ravel()
    inv = np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 0)
    return diags(inv) @ W


def _morans_i_matrix(X: np.ndarray, W) -> np.ndarray:
    """Vectorized Moran's I across all columns of ``X`` via one sparse ``W @ Xc`` product."""
    n, g = X.shape
    if n < 3 or g == 0 or W.nnz == 0:
        return np.full(g, np.nan, dtype=np.float64)
    s0 = float(W.sum())
    if s0 <= 1e-12:
        return np.full(g, np.nan, dtype=np.float64)
    xc = X.astype(np.float64, copy=False) - np.mean(X, axis=0, keepdims=True)
    denom = np.sum(xc * xc, axis=0)
    ptp = np.ptp(X, axis=0)
    num = np.sum(xc * (W @ xc), axis=0)
    out = np.full(g, np.nan, dtype=np.float64)
    valid = (denom > 1e-12) & (ptp > 1e-12)
    out[valid] = (float(n) / s0) * (num[valid] / denom[valid])
    return out


def residual_spatial_autocorrelation(
    adata,
    label_key: str = "cell_type",
    n_neighs: int = _thr("spatial", "residual_moran_n_neighs"),
    min_cells: int = _thr("spatial", "residual_moran_min_cells"),
    *,
    layer: str | None = "counts",
    graph: str | None = None,
    exclude_controls: bool = True,
    min_raw_moran: float = _thr("spatial", "residual_moran_min_raw"),
) -> dict:
    """Spatial autocorrelation remaining after subtracting per-cell-type mean expression.

    Complements :func:`spatial_coherence`: merging two spatially structured types inflates
    spatial coherence/PAS/CHAOS, whereas merging leaves unmodeled spatial autocorrelation in
    the within-label expression residuals (higher ``residual_median_moran``, lower
    ``explained_fraction``). Requires ``obsm['spatial']`` (or ``graph='obsp'``) and counts.
    ``explained_fraction`` is gated on ``raw_median_moran > min_raw_moran`` (default 0.05) and
    capped at 1.0 when ``residual_median_moran < 0`` (unclipped value is preserved in
    ``explained_raw``).
    """
    from .purity import _lognorm_cols
    from .signal_qc import _control_mask

    if min_raw_moran < 0:
        raise ValueError(f"min_raw_moran must be >= 0, got {min_raw_moran}")

    labels = check_labels(adata, label_key)
    if len(np.unique(labels)) < 2:
        return skip(f"need >= 2 labels in adata.obs[{label_key!r}], found {len(np.unique(labels))}")
    if adata.n_obs < 3:
        return skip("need >= 3 cells to compute Moran's I")

    if graph == "obsp":
        if "spatial_connectivities" not in adata.obsp:
            return skip("no obsp['spatial_connectivities']")
        W = _row_standardize_graph(adata.obsp["spatial_connectivities"])
        how = "obsp"
        xy = None
    elif graph is None:
        if "spatial" not in adata.obsm:
            return skip("no obsm['spatial'] coordinates")
        xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        if xy.ndim != 2 or xy.shape[0] != adata.n_obs or xy.shape[1] < 1 or not np.all(np.isfinite(xy)):
            return skip("obsm['spatial'] must be a finite 2D coordinate matrix")
        W = _knn_weight_matrix(xy, n_neighs)
        how = f"knn(n_neighs={min(int(n_neighs), adata.n_obs - 1)})"
    else:
        raise ValueError(f"graph must be None or 'obsp', got {graph!r}")

    if W.nnz == 0:
        return skip("spatial graph has no edges")

    ctrl = _control_mask(adata) if exclude_controls else np.zeros(adata.n_vars, dtype=bool)
    gene_cols = np.flatnonzero(~ctrl)
    if gene_cols.size == 0:
        return skip("no biological gene columns after excluding controls")
    gene_names = [str(adata.var_names[i]) for i in gene_cols]

    mat, matrix = get_counts(adata, layer)
    L_sub = _lognorm_cols(mat, gene_cols.tolist())
    L = L_sub.toarray() if hasattr(L_sub, "toarray") else np.asarray(L_sub, dtype=np.float64)

    I_raw = _morans_i_matrix(L, W)
    L_resid = L.copy()
    for t in np.unique(labels):
        m = labels == t
        L_resid[m] -= L[m].mean(axis=0, keepdims=True)
    I_resid = _morans_i_matrix(L_resid, W)

    raw_med = float(np.nanmedian(I_raw)) if np.isfinite(I_raw).any() else float("nan")
    res_med = float(np.nanmedian(I_resid)) if np.isfinite(I_resid).any() else float("nan")
    # Gate on raw_med > min_raw_moran (default 0.05) so weak/shuffled baseline Moran's I does not
    # blow up 1 - res_med / raw_med, and clamp explained <= 1.0 when res_med < 0 (within-label
    # spatial repulsion) would push 1 - res_med / raw_med above 1.0; keep raw value in explained_raw.
    if np.isfinite(raw_med) and np.isfinite(res_med) and raw_med > max(float(min_raw_moran), 1e-12):
        explained_raw = float(1.0 - res_med / raw_med)
        explained = min(1.0, explained_raw) if res_med < 0 else explained_raw
    else:
        explained_raw = float("nan")
        explained = float("nan")

    per_type: dict[str, float] = {}
    for t in np.unique(labels):
        idx = np.flatnonzero(labels == t)
        if idx.size < max(int(min_cells), 3):
            continue
        if xy is not None:
            W_t = _knn_weight_matrix(xy[idx], n_neighs)
        else:
            W_t = _row_standardize_graph(W[idx][:, idx])
        I_t = _morans_i_matrix(L[idx], W_t)
        per_type[str(t)] = float(np.nanmedian(I_t)) if np.isfinite(I_t).any() else float("nan")

    per_gene = {g: (float(v) if np.isfinite(v) else float("nan")) for g, v in zip(gene_names, I_resid)}
    out = {
        "status": "ok",
        "raw_median_moran": raw_med,
        "residual_median_moran": res_med,
        "explained_fraction": explained,
        "explained_raw": explained_raw,
        "per_type_residual_moran": per_type,
        "per_gene": per_gene,
        "n_genes": int(len(gene_names)),
        "graph": how,
        "matrix": matrix,
    }
    _store(adata, "residual_spatial_autocorrelation", out, ())
    return out


def spatial_organization_consistency(
    adata,
    label_key: str = "cell_type",
    sample_key: str = "sample",
    n_neighs: int = _thr("spatial", "org_consistency_n_neighs"),
    min_cells: int = _thr("spatial", "org_consistency_min_cells"),
    min_samples: int = _thr("spatial", "org_consistency_min_samples"),
) -> dict:
    """Cross-sample consistency of spatial cell-type neighborhood organization.

    Within each sample, builds a spatial ``n_neighs``-NN graph and computes the composition-
    adjusted neighbor affinity ``A[a, b] = P(neighbor = b | cell = a) - P_sample(b)`` across
    eligible cell types, then correlates flattened affinity matrices across sample pairs
    (overall and off-diagonal).
    """
    from scipy.spatial import cKDTree
    from scipy.stats import pearsonr, spearmanr

    labels = check_labels(adata, label_key)
    samples = check_labels(adata, sample_key)
    if "spatial" not in adata.obsm:
        return skip("no obsm['spatial'] coordinates")
    xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] != adata.n_obs or xy.shape[1] < 1 or not np.all(np.isfinite(xy)):
        return skip("obsm['spatial'] must be a finite 2D coordinate matrix")

    uniq_samples = sorted(set(samples))
    uniq_types = sorted(set(labels))
    type_sample_counts: dict[str, int] = {}
    for t in uniq_types:
        n_ok = sum(1 for s in uniq_samples if int(np.sum((samples == s) & (labels == t))) >= min_cells)
        type_sample_counts[t] = n_ok
    eligible_types = [t for t in uniq_types if type_sample_counts[t] >= min_samples]
    if len(eligible_types) < 2:
        return skip(f"fewer than 2 cell types with >= {min_cells} cells in >= {min_samples} samples")

    eligible_set = set(eligible_types)
    sample_affinities: dict[str, tuple[list[str], np.ndarray]] = {}
    for s in uniq_samples:
        s_idx = np.flatnonzero(samples == s)
        if s_idx.size < 3:
            continue
        s_labels = labels[s_idx]
        present_types = [t for t in eligible_types if int(np.sum(s_labels == t)) >= min_cells]
        if len(present_types) < 2:
            continue
        k_eff = min(int(n_neighs), s_idx.size - 1)
        if k_eff < 1:
            continue
        _, indices = cKDTree(xy[s_idx]).query(xy[s_idx], k=k_eff + 1)
        nbrs = indices[:, 1:]

        k_t = len(present_types)
        t_map = {t: i for i, t in enumerate(present_types)}
        cell_tid = np.array([t_map.get(lb, -1) for lb in s_labels], dtype=np.int32)
        nbr_tid = cell_tid[nbrs]  # (n_s, k_eff)

        total_s = float(s_idx.size)
        prop_b = np.array([float(np.sum(s_labels == t)) / total_s for t in present_types], dtype=np.float64)
        aff = np.zeros((k_t, k_t), dtype=np.float64)
        for i in range(k_t):
            m_i = cell_tid == i
            nb_i = nbr_tid[m_i].ravel()
            # Denominator is all k_eff spatial neighbors of type-i cells (including ineligible neighbors)
            denom = float(nb_i.size)
            for j in range(k_t):
                aff[i, j] = float(np.sum(nb_i == j)) / denom - prop_b[j]
        sample_affinities[s] = (present_types, aff)

    ok_samples = sorted(sample_affinities)
    if len(ok_samples) < 2:
        return skip("fewer than 2 eligible samples with >= 2 eligible cell types")

    def _safe_corr(x: np.ndarray, y: np.ndarray, fn):
        if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
            return float("nan")
        r = fn(x, y).statistic
        return float(r) if np.isfinite(r) else float("nan")

    pair_corrs: dict[tuple[str, str], float] = {}
    pair_spears: dict[tuple[str, str], float] = {}
    offdiag_corrs: list[float] = []
    per_type_lists: dict[str, list[float]] = {t: [] for t in eligible_types if t in eligible_set}

    for i in range(len(ok_samples)):
        s1 = ok_samples[i]
        t1, a1 = sample_affinities[s1]
        idx1 = {t: k for k, t in enumerate(t1)}
        for j in range(i + 1, len(ok_samples)):
            s2 = ok_samples[j]
            t2, a2 = sample_affinities[s2]
            idx2 = {t: k for k, t in enumerate(t2)}
            common = [t for t in eligible_types if t in idx1 and t in idx2]
            if len(common) < 2:
                continue
            p1 = [idx1[t] for t in common]
            p2 = [idx2[t] for t in common]
            sub1 = a1[np.ix_(p1, p1)]
            sub2 = a2[np.ix_(p2, p2)]
            r_val = _safe_corr(sub1.ravel(), sub2.ravel(), pearsonr)
            sp_val = _safe_corr(sub1.ravel(), sub2.ravel(), spearmanr)
            pair_corrs[(s1, s2)] = r_val
            pair_spears[(s1, s2)] = sp_val
            if len(common) >= 3:
                off = ~np.eye(len(common), dtype=bool)
                off_r = _safe_corr(sub1[off], sub2[off], pearsonr)
                if np.isfinite(off_r):
                    offdiag_corrs.append(off_r)
            for row_k, t in enumerate(common):
                tr = _safe_corr(sub1[row_k], sub2[row_k], pearsonr)
                if np.isfinite(tr):
                    per_type_lists[t].append(tr)

    if not pair_corrs:
        return skip("no sample pair shared >= 2 eligible cell types")

    fin_r = [v for v in pair_corrs.values() if np.isfinite(v)]
    fin_sp = [v for v in pair_spears.values() if np.isfinite(v)]
    mean_corr = float(np.mean(fin_r)) if fin_r else float("nan")
    mean_spearman = float(np.mean(fin_sp)) if fin_sp else float("nan")
    offdiag_mean = float(np.mean(offdiag_corrs)) if offdiag_corrs else float("nan")
    per_type = {t: (float(np.mean(vs)) if vs else float("nan")) for t, vs in per_type_lists.items()}

    out = {
        "status": "ok",
        "mean_corr": mean_corr,
        "mean_spearman": mean_spearman,
        "offdiag_mean_corr": offdiag_mean,
        "per_pair": pair_corrs,
        "per_type": per_type,
        "n_samples": int(len(ok_samples)),
        "n_types": int(len(eligible_types)),
    }
    _store(adata, "spatial_organization_consistency", out, ())
    return out
