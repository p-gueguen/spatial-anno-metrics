"""Inter-sample consistency: is each cell type reproducible across biological samples.

Reference-free, needs biological replicates. The ISCG / ISCL axes and per-type refinement regimes of scTypeEval
(Garnica, Andreatta & Carmona 2026).
"""
from __future__ import annotations

import re

import numpy as np
import scipy.sparse as sp

from ._validate import _all_finite, check_labels, get_counts, matrix_name, skip
from .thresholds import value as _thr

__all__ = ["ISC_BLACKLIST_PATTERNS", "inter_sample_consistency", "isc_regime"]

# scTypeEval-style variable nuisance genes (TCR/IG receptor genes and Y-chromosome sex genes, human + mouse)
ISC_BLACKLIST_PATTERNS: dict[str, tuple[str, ...]] = {
    "tcr": (r"^(TRA|TRB|TRG|TRD)[VDJC]",),
    "ig": (r"^(IGH|IGK|IGL)[VDJC]", r"^IG(HA|HD|HE|HG|HM|KC|LC)"),
    "y_genes": (
        r"^(RPS4Y1|DDX3Y|KDM5D|USP9Y|UTY|ZFY|EIF1AY|TMSB4Y|NLGN4Y|PRKY|TXLNGY|SRY|EIF2S3Y|ZFY1|ZFY2|RBMY|RBMY1A1)$",
    ),
}
_DEFAULT_BLACKLIST_CATEGORIES = ("tcr", "ig", "y_genes")


def _resolve_blacklist_mask(var_names, blacklist) -> tuple[np.ndarray, int]:
    """Return boolean keep-mask over ``var_names`` and count of excluded genes."""
    names = np.asarray([str(g) for g in var_names], dtype=object)
    if blacklist is None:
        return np.ones(len(names), dtype=bool), 0

    if isinstance(blacklist, str):
        key = blacklist.strip().lower()
        if key in ("default", "sctypeeval"):
            cats = _DEFAULT_BLACKLIST_CATEGORIES
            explicit: set[str] = set()
        elif key in ISC_BLACKLIST_PATTERNS:
            cats = (key,)
            explicit = set()
        else:
            raise ValueError(
                f"blacklist string must be 'default', 'sctypeeval', or a category in {sorted(ISC_BLACKLIST_PATTERNS)}, got {blacklist!r}"
            )
    else:
        cats_list = []
        explicit = set()
        for item in blacklist:
            s = str(item)
            low = s.strip().lower()
            if low in ISC_BLACKLIST_PATTERNS:
                if low not in cats_list:
                    cats_list.append(low)
            else:
                explicit.add(s)
        cats = tuple(cats_list)

    regexes = [re.compile(pat, re.IGNORECASE) for cat in cats for pat in ISC_BLACKLIST_PATTERNS[cat]]
    drop = np.zeros(len(names), dtype=bool)
    for i, g in enumerate(names):
        if g in explicit or any(rx.search(g) for rx in regexes):
            drop[i] = True
    keep = ~drop
    return keep, int(drop.sum())


# --------------------------------------------------------------------------- #
# Inter-sample consistency (ISC) - reference-free, needs biological replicates
# --------------------------------------------------------------------------- #
def _pseudobulk_profiles(adata, label_key, sample_key, *, min_cells, min_samples, layer=None):
    """Build one profile per (sample, type) with >= ``min_cells`` cells.

    A type is kept only when it has >= ``min_samples`` such profiles (the rest are returned in ``dropped``). With a count ``layer`` (read by
    :func:`get_counts`) the paper's recipe is used (sum raw counts, then log1p of counts-per-10k); with
    ``layer=None`` ``X`` is averaged as it is. Also returns the name of the matrix read. Profiles are ordered by
    type, then sample; the sums are ``indicator.T @ X``, so a sparse matrix is never densified.
    """
    y = check_labels(adata, label_key)
    s = check_labels(adata, sample_key)
    if layer:
        mat, matrix = get_counts(adata, layer)
    else:
        if adata.X is None or not _all_finite(adata.X):
            raise ValueError("adata.X contains NaN or inf")
        mat, matrix = adata.X, "X"
    types, ti = np.unique(y, return_inverse=True)
    samps, si = np.unique(s, return_inverse=True)
    group = ti * len(samps) + si                                     # type-major, as the profiles are ordered
    n_groups = len(types) * len(samps)
    n_cells = np.bincount(group, minlength=n_groups)
    ok = (n_cells >= max(1, min_cells)).reshape(len(types), len(samps))
    keep_type = ok.sum(1) >= min_samples
    dropped = {t: int(k) for t, k, kt in zip(types, ok.sum(1), keep_type) if not kt}
    sel = np.flatnonzero((ok & keep_type[:, None]).ravel())
    ind = sp.csr_matrix((np.ones(len(group)), (np.arange(len(group)), group)), shape=(len(group), n_groups))
    S = ind[:, sel].T @ (mat if sp.issparse(mat) else np.asarray(mat))
    P = (S.toarray() if sp.issparse(S) else np.asarray(S)).astype(float)
    if not layer:
        P /= n_cells[sel][:, None]
    elif P.size:
        P = np.log1p(P / np.maximum(P.sum(1, keepdims=True), 1.0) * _SCALE)
    return P, types[sel // len(samps)], samps[sel % len(samps)], dropped, matrix


def _sample_profiles(adata, sample_key, samples, *, layer=None):
    """Build one profile per sample from ALL its cells, with the recipe of :func:`_pseudobulk_profiles`.

    The pseudobulk of a label made of random cells of each sample: the floor of the calibrated ISCG.
    """
    s = check_labels(adata, sample_key)
    mat = get_counts(adata, layer)[0] if layer else adata.X
    rows = [np.flatnonzero(s == smp) for smp in samples]
    ind = sp.csr_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows),
                         np.repeat(np.arange(len(rows)), [len(r) for r in rows]))), shape=(len(s), len(rows)))
    S = ind.T @ (mat if sp.issparse(mat) else np.asarray(mat))
    F = (S.toarray() if sp.issparse(S) else np.asarray(S)).astype(float)
    if not layer:
        return F / np.array([len(r) for r in rows], dtype=float)[:, None]
    return np.log1p(F / np.maximum(F.sum(1, keepdims=True), 1.0) * _SCALE)


def _reciprocal_partners(D, labels, samples):
    """Count reciprocal best hits per label from an RCM distance matrix (0 or 0.5 = a mutual hit).

    Every profile of label t is compared with each other sample that also holds t (a sample with < 2
    profiles never matches); hits inside samples without t are not counted, so a label present in few of
    many samples is not diluted. ``self_match`` = share of those comparisons that end in a mutual hit with a
    profile of t; ``partner`` = the other label t shares most mutual hits with (None if none) and
    ``partner_rate`` = that share. Two random halves of one type are each other's partner; a distinct type
    has none.
    """
    lab, lidx = np.unique(labels, return_inverse=True)
    smp, sidx = np.unique(samples, return_inverse=True)
    present = np.zeros((len(lab), len(smp)), dtype=bool)
    present[lidx, sidx] = True
    own = present[lidx][:, sidx]                                     # own[i, j]: j's sample holds i's label
    M = (D < 1) & (sidx[:, None] != sidx[None, :]) & own
    L = np.zeros((len(labels), len(lab)))
    L[np.arange(len(labels)), lidx] = 1.0
    C = L.T @ M.astype(float) @ L                                    # C[t, u]: mutual hits of t's with u's
    n_cmp = np.maximum(L.T @ (present[lidx].sum(1) - 1.0), 1.0)    # (profile, other sample holding t) pairs
    out = {}
    for k, t in enumerate(lab):
        row = C[k].copy()
        row[k] = -1.0
        u = int(np.argmax(row)) if len(lab) > 1 else k
        hit = len(lab) > 1 and row[u] > 0
        out[str(t)] = {"self_match": float(C[k, k] / n_cmp[k]), "partner": str(lab[u]) if hit else None,
                       "partner_rate": float(row[u] / n_cmp[k]) if hit else 0.0}
    return out


def _embed(P, reduction, n_pcs):
    """Return the ISCG space of ``P`` (first ``n_pcs`` centred PCs, or ``P``) and the number of PCs kept."""
    if reduction != "pca":
        return P, None
    k = int(min(n_pcs, max(1, min(P.shape) - 1)))
    U, S, _ = np.linalg.svd(P - P.mean(0), full_matrices=False)
    return U[:, :k] * S[:k], k


def _iscg_calibrated(P, plabels, F, reduction, n_pcs, min_gap, exclude=()):
    """Place each label's ISCG between a label of random cells (0) and this dataset's typical label (1).

    The per-sample all-cell profiles ``F`` are added to the pseudobulks as one more label, the floor; in that
    space g = (ISCG_t - floor) / (median ISCG of the other labels - floor), the median leaving out the labels in
    ``exclude`` (the two halves of an over-split type would count that type twice). Returns (floor, {t: g}); g
    is None when the median label is within ``min_gap`` of the floor (with identical composition in every
    sample, random cells are as replicable as a real type and ISCG cannot flag one) or no other label is left.
    """
    from scipy.spatial.distance import cdist

    codes = np.r_[np.unique(plabels, return_inverse=True)[1], np.full(len(F), -1)]
    E, _ = _embed(np.vstack([P, F]), reduction, n_pcs)
    D = np.nan_to_num(cdist(E, E, metric="cosine"), nan=1.0)
    np.fill_diagonal(D, 0.0)
    g = _two_label_silhouette(D, codes)
    types = np.unique(plabels)
    per = np.array([g[codes == k].mean() for k in range(len(types))])
    floor = float(g[codes == -1].mean())
    ref = np.array([t not in exclude for t in types])
    out = {}
    for k, t in enumerate(types):
        others = per[ref & (np.arange(len(types)) != k)]
        typical = float(np.median(others)) if len(others) else floor
        ok = typical - floor >= min_gap
        out[t] = float((per[k] - floor) / (typical - floor)) if ok else None
    return floor, out


def _mann_whitney(scores, is_a):
    """Return (U of the ``is_a`` scores over the others, number of pairs); ties count half."""
    from scipy.stats import rankdata

    n_a = int(is_a.sum())
    n_o = len(is_a) - n_a
    return float(rankdata(scores)[is_a].sum() - n_a * (n_a + 1) / 2), n_a * n_o


def _heldout_auc(M, lib, diffs, groups):
    """Leave-one-sample-out AUC of one group of cells against another, pooled over samples.

    ``diffs`` maps each sample to a log-pseudobulk difference (group a minus its reference). The cells of a
    sample, ``groups(sample) -> (index, is_a)``, are scored by their counts (``M`` rows / ``lib``) projected on
    the mean difference of the OTHER samples, so the direction never sees the scored cells; the Mann-Whitney U
    of the ``is_a`` cells over the rest is summed over samples. Within a sample, cells whose labels are
    exchangeable (random halves, random cells) give 0.5 whatever the direction. None with < 2 samples.
    """
    if len(diffs) < 2:
        return None
    D = np.array(list(diffs.values()))
    tot = D.sum(0)
    u = n = 0.0
    for k, x in enumerate(diffs):
        idx, is_a = groups(x)
        if is_a.any() and not is_a.all():
            sc = np.asarray(M[idx] @ ((tot - D[k]) / (len(D) - 1))).ravel() / lib[idx]
            du, dn = _mann_whitney(sc, is_a)
            u, n = u + du, n + dn
    return float(u / n) if n else None


def _separation(adata, label_key, sample_key, layer, P, plabels, psamples, F, partners):
    """Held-out separability of each label from the rest of its sample, and from its reciprocal partner.

    ``signature_auc``: the label's cells against all other cells of their sample, scored by the label's
    pseudobulk minus the sample's all-cell profile on the other samples (random cells: 0.5; a real type: near
    1, also under a batch effect, which shifts a whole sample). ``partner_auc``: the label's cells against its
    partner's, scored by the difference of the two pseudobulks on the other samples holding both (random halves
    of one type: 0.5; two distinct types: above). Both are None when fewer than 2 samples hold the profiles.
    """
    y, s = check_labels(adata, label_key), check_labels(adata, sample_key)
    M = adata.X if matrix_name(adata, layer) == "X" else adata.layers[layer]
    M = M.tocsr() if sp.issparse(M) else np.asarray(M)
    lib = np.maximum(np.asarray(M.sum(1)).ravel(), 1.0) if layer else np.ones(M.shape[0])
    samples = np.unique(psamples)
    cells = {x: np.flatnonzero(s == x) for x in samples}
    fpos = {x: i for i, x in enumerate(samples)}
    rows = {t: dict(zip(psamples[plabels == t], np.flatnonzero(plabels == t))) for t in np.unique(plabels)}
    sig, pair = {}, {}
    for t, rt in rows.items():
        sig[t] = _heldout_auc(M, lib, {x: P[i] - F[fpos[x]] for x, i in rt.items()},
                              lambda x, t=t: (cells[x], y[cells[x]] == t))
        u = partners[str(t)]["partner"]
        if u is not None and (u, t) not in pair:
            def grp(x, t=t, u=u):
                idx = cells[x][np.isin(y[cells[x]], [t, u])]
                return idx, y[idx] == t

            pair[(t, u)] = _heldout_auc(M, lib, {x: P[i] - P[rows[u][x]] for x, i in rt.items() if x in rows[u]},
                                        grp)
    partner_auc = {t: None if partners[str(t)]["partner"] is None else
                   pair.get((t, partners[str(t)]["partner"]), pair.get((partners[str(t)]["partner"], t)))
                   for t in rows}
    return sig, partner_auc


def _merge_pairs(partners, thr):
    """Return the labels in an over-partitioned pair: mutual partners that match each other like themselves.

    t and u qualify when each is the other's partner, the larger partner rate is >= ``regime_partner_rate``,
    on at least one side the partner is hit >= ``regime_partner_ratio`` times as often as the label's own
    profiles, and their cells are not told apart on held-out samples (``partner_auc`` <
    ``regime_pair_auc``; None, not computable, does not block). Random halves of one type: the larger ratio is
    >= 0.70 (about 1 expected) and partner_auc 0.47-0.57; two labels that share a contaminant: ratio <= 0.25;
    two distinct but similar types (T_CD4 / T_CD8 in the simulation worlds): partner_auc >= 0.70
    (benchmarks/isc_regimes_real.py, benchmarks/worlds/README.md).
    """
    out = set()
    for t, ev in partners.items():
        u = ev["partner"]
        if u is None or partners[u]["partner"] != t:
            continue
        pair = (ev, partners[u])
        ratio = max(e["partner_rate"] / e["self_match"] if e["self_match"] > 0 else np.inf for e in pair)
        auc = ev.get("partner_auc")
        if max(e["partner_rate"] for e in pair) >= thr["regime_partner_rate"] and \
                ratio >= thr["regime_partner_ratio"] and (auc is None or auc < thr["regime_pair_auc"]):
            out |= {t, u}
    return out


def _calibrated_regime(iscl, g_cal, merge_pair, thr, sig_auc=None) -> str:
    """Return the benchmarked refinement call of one label (see :func:`inter_sample_consistency`, Notes)."""
    if iscl is None or not np.isfinite(iscl):
        return "not_computable"
    if merge_pair:
        return "merge"
    low_l = iscl < thr["iscl"]
    if g_cal is not None and np.isfinite(g_cal):
        if g_cal < thr["regime_remove"] or (low_l and g_cal < thr["regime_low"]):
            real = sig_auc is not None and sig_auc >= thr["regime_signature_auc"]
            return "inconclusive" if real else "remove"
        if g_cal < thr["regime_low"]:
            return "inconclusive"
    return "inconclusive" if low_l else "consistent"


def _two_label_silhouette(D, labels):
    """Compute scTypeEval's ``2label_silhouette``.

    a(i) = mean distance to own label (excl. self); b(i) = mean distance to ALL other-label observations pooled
    (not the nearest other cluster).
    """
    n = len(labels)
    D_clean = np.nan_to_num(D, nan=1.0)
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(same, False)
    other = labels[:, None] != labels[None, :]
    n_same, n_other = same.sum(1), other.sum(1)
    a = np.divide(np.where(same, D_clean, 0.0).sum(1), n_same, out=np.zeros(n), where=n_same > 0)
    b = np.divide(np.where(other, D_clean, 0.0).sum(1), n_other, out=np.zeros(n), where=n_other > 0)
    denom = np.maximum(a, b)
    out = np.divide(b - a, denom, out=np.zeros(n), where=denom > 0)
    out[n_same == 0] = 0.0
    return out


def _classic_marker_n(n_labels):
    """SingleR classic ``de.n`` default: round(500 * (2/3)^log2(N)) genes per label pair."""
    return int(round(_MARKER_N * (2 / 3) ** np.log2(n_labels)))


def _classic_markers(Pk, n=None):
    """Return the union over ordered label pairs (a, b) of the top ``n`` genes by Pk[a] - Pk[b] (positive only).

    Re-implements the marker rule SingleR documents for ``de.method = "classic"`` (Aran et al. 2019; one profile
    per label here, so the median difference is the difference). No SingleR code is copied (GPL-3).
    """
    n = _classic_marker_n(len(Pk)) if n is None else n
    genes = set()
    for a in range(len(Pk)):
        for b in range(len(Pk)):
            if a != b:
                d = Pk[a] - Pk[b]
                top = np.argsort(-d, kind="stable")[:n]
                genes.update(top[d[top] > 0].tolist())
    return np.array(sorted(genes), dtype=int)


def _spearman(A, B):
    """Spearman correlation of every row of A with every row of B (average ranks for ties)."""
    from scipy.stats import rankdata

    def z(M):
        R = rankdata(M, axis=1).astype(float)
        R -= R.mean(1, keepdims=True)
        return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)

    return z(A) @ z(B).T


def _rcm_dissimilarity(P, samples, labels, genes=None):
    """Reciprocal-classification match (RCM) distance between (sample, type) pseudobulks.

    Classifier = nearest profile by Spearman correlation (a stand-in for the paper's SingleR classic mode, without
    its fine-tuning and pruning), over ``genes``: None = every column of ``P``, an index array = those columns,
    ``"markers"`` = SingleR's classic marker union of the training sample (recomputed per sample). As scTypeEval's
    ``recip_classif`` + ``match_pairs``: D[i, j] = 0 when i's best hit inside j's sample is j AND j's best hit
    inside i's sample is i and both labels occur in both samples; 0.5 for such a mutual hit when either label is
    absent from the other sample; 1 otherwise, and 1 for every pair touching a sample with < 2 profiles. A mutual
    cross-type swap also scores 0 - that is how RCM penalises confusable types (it lowers b(i) in the silhouette).
    """
    n = len(samples)
    uniq, sidx = np.unique(samples, return_inverse=True)
    lab, lidx = np.unique(labels, return_inverse=True)
    C = None if isinstance(genes, str) else _spearman(*(2 * [P if genes is None else P[:, genes]]))
    best = np.empty((n, len(uniq)), dtype=int)  # best hit of observation i inside each sample
    for k in range(len(uniq)):
        cols = np.flatnonzero(sidx == k)
        if len(cols) < 2:
            best[:, k] = cols[0] if len(cols) else 0
            continue
        if C is None:
            m = _classic_markers(P[cols])
            Ck = _spearman(P[:, m], P[cols][:, m]) if len(m) >= 2 else _spearman(P, P[cols])
        else:
            Ck = C[:, cols]
        best[:, k] = cols[np.argmax(Ck, axis=1)]
    hit = best[:, sidx]  # hit[i, j] = best hit of i inside j's sample
    idx = np.arange(n)
    match = (hit == idx[None, :]) & (hit.T == idx[:, None])
    present = np.zeros((len(lab), len(uniq)), dtype=bool)
    present[lidx, sidx] = True
    shared = present[lidx][:, sidx]                         # shared[i, j]: i's label occurs in j's sample
    one = np.bincount(sidx)[sidx] < 2
    D = np.where(match, np.where(shared & shared.T, 0.0, 0.5), 1.0)
    D[one[:, None] | one[None, :]] = 1.0
    np.fill_diagonal(D, 0.0)
    return D


# Garnica, Andreatta & Carmona 2026 (Fig. 5c): median - 1 IQR over a 9-atlas meta-study. Guides, not cut-offs.
ISC_THRESHOLDS = {"iscg": _thr("isc", "iscg"), "iscl": _thr("isc", "iscl")}
_REGIME_THRESHOLDS = {k: _thr("isc", k) for k in ("regime_partner_rate", "regime_partner_ratio", "regime_pair_auc",
                                                  "regime_remove", "regime_low", "regime_floor_gap",
                                                  "regime_signature_auc")}
_SCALE = _thr("isc", "pseudobulk_scale")
_MARKER_N = _thr("isc", "rcm_marker_n")


def isc_regime(iscg, iscl, thr_g: float = ISC_THRESHOLDS["iscg"], thr_l: float = ISC_THRESHOLDS["iscl"]) -> str:
    """Map a label's (ISCG, ISCL) to the Garnica 2026 refinement quadrant, as the paper defines it.

    A helper, not a metric: it returns the quadrant name as a ``str`` (not a result dict).
    :func:`inter_sample_consistency` reports it as ``quadrant`` for comparison; its ``regime`` is the call
    benchmarked on real data. On that benchmark the quadrant reads ``split`` for batch effects, label noise and
    contaminated labels and never for two pooled types (see :func:`inter_sample_consistency`, Notes).

    Parameters
    ----------
    iscg, iscl : float or None
        The label's global and local inter-sample consistency.
    thr_g, thr_l : float
        Guide thresholds (Garnica 2026 Fig. 5c: 0.74 and 0.45).

    Returns
    -------
    str
        ``consistent`` (keep) · ``remove`` (both low: multiplets, low-quality labels) · ``merge`` (high ISCG,
        low ISCL: compact but not replicable = over-partitioned) · ``split`` (low ISCG, high ISCL: matchable
        but no strong shared signature = too coarse / heterogeneous). ``not_computable`` if either is missing.
    """
    if iscg is None or iscl is None or not (np.isfinite(iscg) and np.isfinite(iscl)):
        return "not_computable"
    hi_g, hi_l = iscg >= thr_g, iscl >= thr_l
    if hi_g and hi_l:
        return "consistent"
    if not hi_g and not hi_l:
        return "remove"
    return "merge" if hi_g else "split"


def inter_sample_consistency(adata, label_key: str, sample_key: str, metric: str = "cosine", *,
                             min_cells: int = _thr("isc", "min_cells"), min_samples: int = _thr("isc", "min_samples"),
                             layer: str | None = None, thresholds: dict | None = None,
                             reduction: str | None = "pca", n_pcs: int = _thr("isc", "n_pcs"),
                             rcm_genes=None, blacklist=None) -> dict:
    """Score how reproducible each cell type is across biological samples.

    scTypeEval inter-sample consistency (Garnica, Andreatta & Carmona 2026, bioRxiv 10.64898/2026.06.10.731285),
    checked against scTypeEval 1.0.0 on a Yerly 2022 subsample (``tests/goldens/isc_yerly2022``). One pseudobulk
    per (sample, type) with >= ``min_cells`` cells; a type needs >= ``min_samples`` of them or it is listed under
    ``dropped_types`` instead of being scored (the paper's defaults, 10 / 5; 3 % of atlas labels fell below them).

    Parameters
    ----------
    adata : AnnData
        Cells x genes.
    label_key, sample_key : str
        ``adata.obs`` columns with the labels being judged and the biological sample (replicate).
    metric : str
        Distance for the legacy ``consistency`` / ``per_type`` silhouette (any ``sklearn`` metric).
    min_cells, min_samples : int
        Cells per (sample, type) pseudobulk; pseudobulks a type needs to be scored.
    layer : str or None
        Raw-count layer: sum counts, then log1p of counts-per-10k (the paper's recipe; a missing layer falls back
        to ``X`` only when ``X`` holds counts). ``None`` (default) averages ``X`` as it is, so hand it
        log-normalised HVGs. Aggregation is ``indicator.T @ X``: a sparse matrix is never densified.
    thresholds : dict, optional
        Overrides for the regime calls: ``iscg`` / ``iscl`` (paper guides 0.74 / 0.45), ``regime_partner_rate``
        (0.05), ``regime_partner_ratio`` (1/3), ``regime_pair_auc`` (0.65), ``regime_remove`` (0.25),
        ``regime_low`` (0.5), ``regime_floor_gap`` (0.1), ``regime_signature_auc`` (0.85); see Notes and
        :data:`~spatial_anno_metrics.thresholds.THRESHOLDS`.
    reduction : {"pca", None}
        Space of the ISCG cosine. ``"pca"`` (default, scTypeEval's ``reduction = TRUE``): the first ``n_pcs``
        principal components of the centred, unscaled pseudobulk matrix (exact SVD; scTypeEval uses irlba, which
        differs by <= 1.4e-6 on the golden). ``None``: the pseudobulks themselves (scTypeEval
        ``reduction = FALSE``; the pre-0.7.0 space, which reads 0.012-0.073 lower on the golden, mean 0.03).
    n_pcs : int
        Components kept, capped at ``min(n_profiles, n_genes) - 1`` as scTypeEval does.
    rcm_genes : None, "markers" or sequence of str
        Genes of the reciprocal classifier. ``None`` (default): every gene. ``"markers"``: SingleR's classic
        marker union of each training sample (the paper's classifier, without fine-tuning). A list of var names
        (e.g. HVGs): those genes. ISCG always uses every gene.
    blacklist : None, "default", "sctypeeval", or sequence of str
        Optional gene filter applied before pseudobulking (scTypeEval ``black_list``). ``"default"`` /
        ``"sctypeeval"`` excludes TCR, immunoglobulin, and Y-chromosome genes (``ISC_BLACKLIST_PATTERNS``).
        A sequence may mix category keys (``"tcr"``, ``"ig"``, ``"y_genes"``) and explicit gene symbols.

    Returns
    -------
    dict
        ``status``; ``iscg`` - GLOBAL: 2-label silhouette on pseudobulk cosine distance, mean over labels
        (compactness against all other types pooled; the most sensitive detector of signal degradation);
        ``iscl`` - LOCAL: silhouette on the reciprocal-classification match distance, mean over labels
        (replicability; the detector of over-partitioning, least batch-sensitive); ``integrated`` - mean over
        labels of ISCG x ISCL (the paper's dataset score; R^2 > 0.98 with macro-F1); ``per_type_iscg`` /
        ``per_type_iscl`` / ``per_type_integrated``; ``iscg_profile_mean`` / ``iscl_profile_mean`` - the same
        silhouettes averaged over pseudobulks (a label weighs by its number of samples; the pre-0.7.0
        headline); ``regime`` per type: ``consistent`` / ``merge`` / ``remove`` / ``inconclusive`` /
        ``not_computable`` (Notes; never ``split``), ``regime_status`` = ``"benchmarked"``, ``regime_evidence``
        per type (``iscg_calibrated``: 0 = a label of random cells, 1 = the median other label, None when the
        two cannot be told apart; ``self_match``, ``partner``, ``partner_rate``: reciprocal best hits across
        samples; ``partner_auc``: held-out AUC of the label's cells against its partner's, None without a
        partner; ``signature_auc``: held-out AUC of the label's cells against the rest of their sample),
        ``quadrant`` per type (the paper's fixed-threshold call, :func:`isc_regime`), ``iscg_floor``
        (ISCG of the per-sample all-cell profile) and ``low_global_signal`` (median label ISCG < 0.74: batch
        effect, label noise or weak signal; the per-label calls are relative to this dataset);
        ``consistency`` / ``per_type`` - silhouette on pseudobulk ``metric`` distance in the raw space (the
        pre-0.5 headline); ``thresholds``, ``reduction``, ``n_pcs`` (None without reduction), ``rcm_genes``
        (``"all"``, ``"markers"`` or the number of genes), ``n_profiles``, ``dropped_types``, ``matrix``.
        Fewer than 2 scorable types -> a skip that keeps ``n_profiles`` / ``dropped_types``.

    Notes
    -----
    **Regime calls** (``regime``), benchmarked on real cohorts with planted errors
    (``benchmarks/isc_regimes_real.py``: Yerly 2022, Ganier 2024 with two label sets, Joanito 2022 held out;
    1,945 label scorings) and checked in three realistic simulation worlds (``benchmarks/worlds/README.md``, ISC
    regime calls). The paper's quadrant (``quadrant``: fixed 0.74 / 0.45 guides) misreads three cases, because
    ISCG falls for every label under batch effects and label noise while ISCL stays near 1: it calls ``split``
    for 164 / 980 untouched labels (all 81 at batch log-sd 1.0), for 59 / 163 labels under label noise and for
    47 / 63 planted bad labels (development sets). Two held-out AUCs back the calls; each scores the cells of
    one sample by a pseudobulk difference learned on the OTHER samples (leave one sample out), so labels whose
    cells are exchangeable within a sample (random halves, random cells) read 0.5 whatever the data:
    ``partner_auc`` (the label's cells against its partner's) and ``signature_auc`` (against the rest of their
    sample; a batch effect shifts the whole sample and cancels). The rules, in order:

    1. ``merge``: two labels are each other's reciprocal partner (the other label they share most mutual best
       hits with across samples), at a rate >= ``regime_partner_rate`` (0.05) of comparisons, on one side the
       partner is hit >= ``regime_partner_ratio`` (1/3) as often as the label's own profiles, and their cells
       are not told apart on held-out samples (``partner_auc`` < ``regime_pair_auc``, 0.65). Random halves of
       one type: rate 0.095-0.38, larger ratio >= 0.70, partner_auc 0.47-0.54 (real) and 0.47-0.57 (worlds);
       labels that share a contaminant (22 of 1,849 other scorings reach rate 0.05): ratio <= 0.25; the
       worlds' T_CD4 / T_CD8, whose markers differ 1.5-1.6-fold and which become reciprocal partners under
       label noise or batch: partner_auc 0.70-0.93.
    2. ``iscg_calibrated`` g places ISCG between a label of random cells (0: the per-sample all-cell profile
       added as one more label, ``iscg_floor``) and the median other label (1), the median leaving out the
       labels of a ``merge`` pair (two halves count one type twice and lifted it, so weak correct labels landed
       near 0). g < ``regime_remove`` (0.25), or g < ``regime_low`` (0.5) with ISCL < 0.45 -> ``remove``,
       unless the label's cells are told apart from the rest of their sample (``signature_auc`` >=
       ``regime_signature_auc``, 0.85): then ``inconclusive``, a real population that is no more compact than
       random cells. g < 0.5 otherwise -> ``inconclusive``. A batch effect lowers the floor with the labels,
       so g stays near 1 on the real cohorts.
    3. ISCL < 0.45 without a partner -> ``inconclusive``; else ``consistent``.

    Accuracy (development sets / held-out Joanito 2022, 189 samples): untouched labels ``consistent``
    980 / 980 and 417 / 417 (quadrant: 816 and 398); under 20-40 % label noise, and for labels a contamination
    left < 90 % pure, no ``merge`` or ``split`` (257 / 257, 95 / 95; quadrant: 104 and 55 of them); over-split halves ``merge`` 72 / 72 and 24 / 24 (quadrant 61,
    24); planted bad labels ``remove`` 39 / 63 and 15 / 21 (quadrant 10, 15), the rest ``inconclusive``
    (16, 3) or missed (8, 3), never another action. The misses: randomising a large label (13-30 % of cells)
    spreads it over the other labels, so little is clean to calibrate against; half-contaminated large types
    (g 0.26-0.49) read ``inconclusive``. Planted bad labels reach signature_auc <= 0.75 (half of a label
    replaced by random cells; 0.47-0.60 for labels of random cells), correct labels >= 0.88, so rules 1 and 2's
    held-out checks change no real call. In the worlds they remove every wrong call but one (64 -> 1 over 9
    variants; the one is an over-split half whose twin was not scored).

    **Not identifiable from ISC: under-partitioning.** Two distinct types pooled under one label read
    ``consistent`` in 16 / 16 real merge scorings (14 distinct pairs; ISCG 0.64-0.92, ISCL 0.71-1.00), including
    Melanocyte+Tcell, whose ratio varies 1.1-13-fold between Yerly patients, and in the synthetic sweep (ISCG
    rises 0.937 -> 0.978). The pooled label is compact and replicable when its parts are; the paper also finds
    ISC robust to coarser labels. ``split`` is therefore never returned; test a suspected mixture with
    cell-level markers or subclustering.

    **What the worlds still show** (scDesign3, SRTsim and scCube, 3 seeds each): a correct but weak label
    under batch (scCube B, SRTsim Fibro) is no more compact than random cells and reads ``inconclusive``, not
    ``consistent``; sibling labels confused by label noise read ``inconclusive`` or ``remove`` (a degraded
    label, not a wrong call), and in one scDesign3 Dirichlet seed the clean T_CD4 / T_CD8 (ISCL 0.20-0.31)
    read ``inconclusive``.

    **Identical composition in every sample** (the synthetic world) makes random cells as compact as a type
    (floor 0.99): ``iscg_calibrated`` is None (``regime_floor_gap``) and only rules 1 and 3 apply, so a label
    of random cells can read ``consistent``. ``low_global_signal`` flags a dataset whose median label ISCG is
    under 0.74 (batch, label noise, weak signal). The thresholds were set on the development sets; one held-out
    cohort confirmed them after one fix (partner rates counted over the samples that hold the label: rare
    Neutrophil halves, scorable in 14 of 189 samples, read ``inconclusive`` before). ``regime_pair_auc`` and
    ``regime_signature_auc`` were set on the development sets and the worlds, then the held-out cohort was
    scored once: no call moved.

    ISCL on a toy fixture of flat, low-noise background genes is not informative: with Spearman ranks a single
    foreign cell in a pseudobulk lifts its type's genes above the flat background, so two pseudobulks that hold
    one cell of each other's type become mutual best hits (8 types x 64 genes: ISCL 0.92 -> 0.14 at 10 %
    relabelling). With a graded per-gene baseline, as real genes have, or with Pearson, ISCL stays 1.00; on real
    data (golden) our classifier makes the same mutual hits as SingleR on 1,128 / 1,128 pseudobulk pairs.
    """
    from scipy.spatial.distance import cdist
    from sklearn.metrics import silhouette_samples

    if reduction not in ("pca", None):
        raise ValueError(f"reduction must be 'pca' or None, got {reduction!r}")
    keep_mask, n_blacklisted = _resolve_blacklist_mask(adata.var_names, blacklist)
    adata_use = adata if n_blacklisted == 0 else adata[:, keep_mask]
    if adata_use.n_vars < 2:
        return {**skip("need >= 2 genes after blacklist filtering"),
                "consistency": None, "iscg": None, "iscl": None, "integrated": None,
                "n_profiles": 0, "dropped_types": {}, "n_blacklisted_genes": n_blacklisted}
    P, plabels, psamples, dropped, matrix = _pseudobulk_profiles(
        adata_use, label_key, sample_key, min_cells=min_cells, min_samples=min_samples, layer=layer)
    genes = rcm_genes
    if rcm_genes is not None and not isinstance(rcm_genes, str):
        rcm_list = list(rcm_genes)
        if n_blacklisted > 0:
            kept_set = set(map(str, adata_use.var_names))
            orig_set = set(map(str, adata.var_names))
            unknown_rcm = [g for g in rcm_list if str(g) not in orig_set]
            if unknown_rcm:
                raise KeyError(f"rcm_genes not in adata.var_names: {unknown_rcm[:5]}")
            rcm_list = [g for g in rcm_list if str(g) in kept_set]
        if len(rcm_list) < 2:
            raise ValueError(f"rcm_genes must contain >= 2 genes, got {len(rcm_list)}")
        genes = adata_use.var_names.get_indexer(rcm_list)
        if (genes < 0).any():
            raise KeyError(f"rcm_genes not in adata.var_names: {[g for g, i in zip(rcm_list, genes) if i < 0][:5]}")
    elif rcm_genes not in (None, "markers"):
        raise ValueError(f"rcm_genes must be None, 'markers' or a list of genes, got {rcm_genes!r}")
    unknown = set(thresholds or {}) - set(ISC_THRESHOLDS) - set(_REGIME_THRESHOLDS)
    if unknown:
        raise KeyError(f"unknown ISC threshold(s) {sorted(unknown)}")
    thr = {**ISC_THRESHOLDS, **_REGIME_THRESHOLDS, **(thresholds or {})}
    types = np.unique(plabels)
    if len(types) < 2 or len(plabels) <= len(types):
        return {**skip(f"need >= 2 types with >= {min_samples} samples of >= {min_cells} cells"),
                "consistency": None, "iscg": None, "iscl": None, "integrated": None,
                "n_profiles": int(len(plabels)), "dropped_types": dropped,
                "n_blacklisted_genes": n_blacklisted}

    def _per_type(v):
        return {t: float(v[plabels == t].mean()) for t in types}

    sil = silhouette_samples(P, plabels, metric=metric)
    E, k = _embed(P, reduction, n_pcs)
    D_cos = np.nan_to_num(cdist(E, E, metric="cosine"), nan=1.0)
    np.fill_diagonal(D_cos, 0.0)
    glob = _two_label_silhouette(D_cos, plabels)
    D_rcm = _rcm_dissimilarity(P, psamples, plabels, genes)
    partners = _reciprocal_partners(D_rcm, plabels, psamples)
    D_rcm[D_rcm == 0.5] = 1.0                                      # scTypeEval get_consistency reads 0.5 as 1
    loc = silhouette_samples(D_rcm, plabels, metric="precomputed")
    per_g, per_l = _per_type(glob), _per_type(loc)
    per_int = {t: per_g[t] * per_l[t] for t in types}
    F = _sample_profiles(adata_use, sample_key, np.unique(psamples), layer=layer)
    sig_auc, pair_auc = _separation(adata_use, label_key, sample_key, layer, P, plabels, psamples, F, partners)
    merge = _merge_pairs({str(t): {**partners[str(t)], "partner_auc": pair_auc[t]} for t in types}, thr)
    floor, g_cal = _iscg_calibrated(P, plabels, F, reduction, n_pcs, thr["regime_floor_gap"], exclude=merge)
    evidence = {t: {"iscg_calibrated": g_cal[t], **partners[str(t)], "partner_auc": pair_auc[t],
                    "signature_auc": sig_auc[t]} for t in types}
    return {
        "status": "ok", "consistency": float(sil.mean()), "per_type": _per_type(sil),
        "iscg": float(np.mean(list(per_g.values()))), "iscl": float(np.mean(list(per_l.values()))),
        "integrated": float(np.mean(list(per_int.values()))),
        "per_type_iscg": per_g, "per_type_iscl": per_l, "per_type_integrated": per_int,
        "iscg_profile_mean": float(glob.mean()), "iscl_profile_mean": float(loc.mean()),
        "regime": {t: _calibrated_regime(per_l[t], g_cal[t], str(t) in merge, thr, sig_auc[t]) for t in types},
        "regime_status": "benchmarked", "regime_evidence": evidence,
        "quadrant": {t: isc_regime(per_g[t], per_l[t], thr["iscg"], thr["iscl"]) for t in types},
        "iscg_floor": floor, "low_global_signal": bool(np.median(list(per_g.values())) < thr["iscg"]),
        "thresholds": thr, "reduction": reduction, "n_pcs": k,
        "rcm_genes": "all" if rcm_genes is None else rcm_genes if isinstance(rcm_genes, str) else int(len(genes)),
        "n_profiles": int(len(plabels)), "dropped_types": dropped, "matrix": matrix,
        "n_blacklisted_genes": n_blacklisted,
    }
