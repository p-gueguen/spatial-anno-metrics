"""Every hard-coded constant the metrics use, with where it comes from.

``THRESHOLDS[module][name] = {"value": ..., "source": "...", "provisional": bool}``. ``provisional`` is True for a
package choice that no study has validated for this use, and False for a value taken as is from the cited
method. The metric modules read these values once, at import, as their defaults: editing this dict does not
change a function's behaviour (pass the parameter instead, where there is one). Results that report the
thresholds they used (``inter_sample_consistency``'s ``thresholds``) echo these values.
"""
from __future__ import annotations

__all__ = ["THRESHOLDS", "thresholds_for"]

_PKG = "package default"


def _e(value, source, provisional=True):
    return {"value": value, "source": source, "provisional": provisional}


#: ``THRESHOLDS[module][name] = {"value": ..., "source": "...", "provisional": bool}``: every
#: hard-coded constant, keyed by the module that reads it. Editing it does not change any default
#: (see the module docstring).
THRESHOLDS: dict[str, dict[str, dict]] = {
    "internal": {
        "n_neighbors": _e(30, f"{_PKG}: embedding kNN size for neighborhood purity"),
        "subsample": _e(2000, f"{_PKG}: cells used for the O(N^2) silhouettes"),
        "pca_n_components": _e(50, f"{_PKG}: PCA of X when obsm[embedding] is absent (also used by avg_bio)"),
        "clisi_n_neighbors": _e(90, "scib-metrics benchmark kNN size for cLISI (perplexity 90 / 3 = 30)", False),
        "isolated_f1_cuts_per_label": _e(2, f"{_PKG}: isolated-label F1 sweeps Ward cuts into 2 .. this x n_labels "
                                            "clusters (scib sweeps Leiden resolutions 0.1-2)"),
        "leiden_n_neighbors": _e(15, "scib-metrics 0.5.6 Benchmarker: nmi_ari_cluster_labels_leiden reads the "
                                     "15-neighbour result (self included) and its UMAP connectivities", False),
        "leiden_resolutions": _e((0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0),
                                 "scib-metrics 0.5.6 nmi_ari_cluster_labels_leiden(optimize_resolution=True): "
                                 "2 * x / 10 for x in 1..10; the resolution with the best NMI is kept", False),
        "kmeans_n_init": _e(1, "scib-metrics 0.5.6 nmi_ari_cluster_labels_kmeans: KMeans(n_clusters=n_labels) "
                               "with its defaults (k-means++, n_init=1, max_iter=300, tol=1e-4)", False),
    },
    "battery": {
        "n_neighbors": _e(30, f"{_PKG}: internal_validity kNN size inside annotation_quality"),
        "subsample": _e(5000, f"{_PKG}: internal_validity subsample inside annotation_quality"),
    },
    "isc": {
        "iscg": _e(0.74, "Garnica, Andreatta & Carmona 2026 (bioRxiv 10.64898/2026.06.10.731285), Fig. 5c: "
                         "median - 1 IQR over a 9-atlas meta-study; a guide, not a cut-off"),
        "iscl": _e(0.45, "Garnica, Andreatta & Carmona 2026, Fig. 5c (as iscg)"),
        "min_cells": _e(10, "Garnica et al. 2026 default: cells per (sample, type) pseudobulk", False),
        "min_samples": _e(5, "Garnica et al. 2026 default: pseudobulks a type needs to be scored", False),
        "pseudobulk_scale": _e(1e4, "Garnica et al. 2026 counts recipe: log1p of counts per 10k", False),
        "n_pcs": _e(30, "scTypeEval 1.0.0 README recipe (run_pca ndim = 30, run_dissimilarity reduction = TRUE): "
                        "ISCG on the first 30 centred PCs of the pseudobulks, the space the 0.74 guide comes from",
                    False),
        "rcm_marker_n": _e(500, "SingleR classic markers (Aran et al. 2019; scTypeEval's RCM classifier): "
                                "de.n = round(500 * (2/3)^log2(N labels)) per label pair", False),
        "regime_partner_rate": _e(0.05, f"{_PKG}: share of a label's (profile, other sample) comparisons ending in "
                                        "a reciprocal best hit with one other label that calls 'merge'. "
                                        "benchmarks/isc_regimes_real.py: random halves 0.095-0.38; 22 of 1,849 "
                                        "other label scorings reach 0.05 (shared contaminant, stopped by "
                                        "regime_partner_ratio)"),
        "regime_partner_ratio": _e(1 / 3, f"{_PKG}: in a 'merge' pair one label hits its partner at least this "
                                          "often relative to its own profiles. benchmarks/isc_regimes_real.py: "
                                          "random halves >= 0.70, labels sharing a contaminant <= 0.25"),
        "regime_pair_auc": _e(0.65, f"{_PKG}: a 'merge' pair's cells must not be told apart on held-out samples "
                                    "(leave-one-sample-out AUC of one label against its partner, scored by the "
                                    "pair's pseudobulk difference on the other samples) at this AUC or more. "
                                    "Random halves 0.47-0.54 (real development sets) and 0.47-0.57 (simulation "
                                    "worlds); T_CD4 / T_CD8 in the worlds >= 0.70"),
        "regime_remove": _e(0.25, f"{_PKG}: calibrated ISCG (0 = the per-sample average profile, a label of "
                                  "random cells; 1 = the median other label) below which a label is 'remove'"),
        "regime_low": _e(0.5, f"{_PKG}: calibrated ISCG below which a label is closer to random cells than to "
                              "a typical label: 'remove' with low ISCL, else 'inconclusive'"),
        "regime_signature_auc": _e(0.85, f"{_PKG}: a label whose held-out cells are told apart from the rest of "
                                         "their sample at this AUC or more (its signature learned on the other "
                                         "samples) is not random cells: 'remove' is demoted to 'inconclusive'. "
                                         "Planted bad labels <= 0.75 (real development sets); correct labels "
                                         ">= 0.88 (real) and the worlds' false 'remove' 0.91-0.99"),
        "regime_floor_gap": _e(0.1, f"{_PKG}: the median label ISCG must exceed the random-cell floor by this "
                                    "much for the calibrated ISCG to be used (identical composition in every "
                                    "sample makes random cells replicable)"),
    },
    "fidelity": {
        "overlap_n_top": _e(25, f"{_PKG}: top DE genes per label in marker_gene_overlap"),
    },
    "external": {
        "ecs_alpha": _e(0.9, "Gates & Ahn 2019 element-centric similarity; clusim's default", False),
        "hierarchical_partial": _e(0.5, f"{_PKG}: credit for a shared root under "
                                        "credit='lineage' (the pre-0.7.0 rule; the default credit='lca' "
                                        "scores by LCA depth)"),
        "spari_alpha": _e(0.8, "Yan, Feng & Luo 2025 (Biometrics, doi 10.1093/biomtc/ujaf127): spARI default",
                          False),
        "spari_max_cells": _e(5000, f"{_PKG}: cells sampled for spARI (the pair sums are O(n^2))"),
    },
    "panel": {
        "target_depth": _e(50.0, f"{_PKG}: counts per cell to thin the reference to"),
        "max_cells_per_type": _e(250, f"{_PKG}: reference cells sampled per type"),
        "cv_folds": _e(3, f"{_PKG}: cross-validation folds"),
        "min_shared_genes": _e(25, f"{_PKG}: fewer genes shared with the panel -> skip"),
        "min_cells_per_type": _e(10, f"{_PKG}: reference types with fewer cells are dropped"),
        "f1_resolvable": _e(0.5, f"{_PKG}: raw-F1 cut for 'resolvable' of the pre-0.7 tiers "
                                 "(null_adjusted=False; docs/ROADMAP.md 8h: lenient)"),
        "f1_weak": _e(0.3, f"{_PKG}: raw F1 below which a type is 'not_resolvable' in the pre-0.7 tiers "
                           "(null_adjusted=False)"),
        "confused_weak": _e(0.25, f"{_PKG}: share of a type called one other type that makes it 'weak'"),
        "confused_not_resolvable": _e(0.30, f"{_PKG}: share of a type called one other type that makes it "
                                            "'not_resolvable'"),
        "logreg_C": _e(0.3, f"{_PKG}: inverse regularisation of the logistic-regression classifier"),
        "logreg_max_iter": _e(300, f"{_PKG}: logistic-regression iterations"),
        "library_size_scale": _e(1e4, "counts-per-10k library-size normalisation before log1p", False),
        "f1_adjusted_resolvable": _e(0.8, f"{_PKG}: chance-corrected per-type F1, (F1 - prevalence) / "
                                          "(1 - prevalence), for 'resolvable' (docs/ROADMAP.md 8h); 0.833 raw F1 "
                                          "with 6 balanced types, 0.9 with 2"),
        "f1_adjusted_weak": _e(0.5, f"{_PKG}: chance-corrected per-type F1 below which a type is "
                                    "'not_resolvable'"),
    },
    "conformal": {
        "alpha": _e(0.1, "miscoverage rate: 90 % target coverage, the usual default", False),
        "min_class_calibration": _e(10, f"{_PKG}: with fewer calibration cells a class uses the marginal "
                                        "threshold (class_conditional=True)"),
        "ece_n_bins": _e(15, "Guo et al. 2017 (arXiv 1706.04599): 15 equal-width confidence bins", False),
        "clustered_quantiles": _e([0.5, 0.6, 0.7, 0.8, 0.9], "Ding et al. 2023 (arXiv 2306.09335) s. 3: score "
                                  "quantile levels (plus 1 - alpha) that embed a class for clustered conformal",
                                  False),
        "novelty_fdr": _e(0.1, "BH level for conformal novelty p-values (Bates et al. 2023 use 0.1)", False),
        "novelty_frac_train": _e(0.5, f"{_PKG}: reference share that fits the novelty scorer; the rest "
                                      "calibrates the p-values"),
        "novelty_n_components": _e(20, f"{_PKG}: PCA components for the reconstruction-error score"),
    },
    "consensus": {
        "min_share": _e(0.5, f"{_PKG}: vote share a label must exceed to be the consensus (strict majority; "
                             "popV takes the plurality, which ancestor votes would always hand to the root)"),
    },
    "purity": {
        "detection_threshold": _e(0, f"{_PKG}: a marker is detected when its count is > 0, i.e. one count "
                                     "(docs/ROADMAP.md 8e)"),
        "nmp_max_neg_frac": _e(0.05, "SegTraQ markers_from_reference rarity rule (github.com/LazDaria/SegTraQ): "
                                     "a negative is detected in <= 5 % of the type's reference cells", False),
        "nmp_min_other_frac": _e(0.25, f"{_PKG}: ... and in >= 25 % of another type's (SegTraQ's "
                                       "markers_from_reference uses min_pos_frac=0.1 plus a DE step; "
                                       "its 0.25 is MECR's detection floor)"),
        "ncp_coexpr_threshold": _e(0.1, f"{_PKG}: a gene pair co-detected in <= 10 % of the cells detecting "
                                        "either is non-coexpressed"),
        "ncp_moldia_threshold": _e(0.05, "Moldia Xenium_benchmarking negative_marker_purity_coexpression: "
                                         "(g, h) is negative when #(g & h) / #(h) < 0.05 in the reference",
                                   False),
        "ncp_max_genes": _e(400, f"{_PKG}: tractability cap on shared genes (top by reference mean)"),
        "ncp_max_pairs": _e(2000, f"{_PKG}: tractability cap on candidate pairs"),
        "null_draws": _e(20, f"{_PKG}: draws of the detection-matched null for crisp_purity / mecr "
                             "(docs/ROADMAP.md 8e)"),
        "nmp_salas_max_share": _e(0.005, "Salas et al. 2025 NMP as txsim negative_marker_purity_reads: "
                                         "(gene, type) is negative when the type holds < 0.5 % of the gene's "
                                         "type-balanced reference expression", False),
        "nmp_salas_min_cells": _e(10, "txsim negative_marker_purity_reads: types with >= 10 cells in both "
                                      "section and reference", False),
        "nmp_n_permutations": _e(20, "Salas et al. 2025 Methods: 0 = mean NMP over 20 random permutations of "
                                     "the cell-type labels", False),
        "coexpr_min_cells": _e(20, "txsim coexpression_similarity: a gene must be detected in >= 20 cells of "
                                   "each modality", False),
        "coexpr_target_sum": _e(1e4, f"{_PKG}: log1p(target_sum * counts / total) before the correlations "
                                     "(txsim reads a lognorm layer; OpenProblems normalises to the median "
                                     "total)"),
        "rel_pairwise_min_cells": _e(1, "txsim relative_pairwise_celltype_expression: minimum cells per shared "
                                        "cell type in both modalities (1 matches txsim exactly)", False),
    },
    "spatial": {
        "coherence_n_neighs": _e(10, "Shang & Zhou 2022 (10.1038/s41467-022-34879-1) PAS: the 10 nearest "
                                     "neighbours (0.6.x used 15)", False),
        "pas_threshold": _e(0.4, "Shang & Zhou 2022 PAS: abnormal when the label differs from >= 6 of 10 "
                                 "neighbours, i.e. same-label fraction <= 0.4 (0.6.x: < 0.2)", False),
        "sanity_n_neighs": _e(6, f"{_PKG}: spatial kNN graph for neighborhood_sanity"),
        "contamination_n_neighs": _e(6, f"{_PKG}: spatial kNN graph for neighbor_contamination"),
        "contamination_n_perm": _e(199, f"{_PKG}: permutations for neighbor_contamination's p_value "
                                        "(smallest p = 1/200)"),
        "residual_moran_n_neighs": _e(6, f"{_PKG}: spatial kNN graph for residual_spatial_autocorrelation"),
        "residual_moran_min_cells": _e(30, f"{_PKG}: minimum cells per cell type for per-type residual Moran's I"),
        "residual_moran_min_raw": _e(0.05, f"{_PKG}: minimum positive raw median Moran's I before computing "
                                           "explained_fraction (prevents near-zero denominator blow-up)"),
        "org_consistency_n_neighs": _e(10, f"{_PKG}: spatial kNN graph for spatial_organization_consistency"),
        "org_consistency_min_cells": _e(10, f"{_PKG}: minimum cells per (sample, type) for "
                                            "spatial_organization_consistency"),
        "org_consistency_min_samples": _e(2, f"{_PKG}: minimum samples a type must appear in for "
                                             "spatial_organization_consistency"),
    },
    "confidence": {
        "stability_drop_frac": _e(0.2, f"{_PKG} (SpatialScribe QC Layer-5): share of transcripts dropped"),
        "stability_reps": _e(5, f"{_PKG}: thinning repetitions"),
    },
    "signal_qc": {
        "moran_n_neighs": _e(6, f"{_PKG}: spatial kNN graph for Moran's I"),
        "snr_eps": _e(1e-9, f"{_PKG}: opt-in (eps=1e-9 restores 0.6; default eps=None): floor added to both "
                            "means, it sets the ratio when controls are near zero (docs/ROADMAP.md 8g)"),
        "single_gene_entropy": _e(0.1, f"{_PKG}: normalised detection entropy below which one gene dominates "
                                       "a cell"),
        "control_quantile": _e(0.95, f"{_PKG}: genes whose Moran's I exceeds this quantile of the controls'"),
        "spatialqm_moran_n_neighs": _e(20, "SpatialQM getMorans (Plummer et al. 2025, commit 36e1a59): "
                                           "20 nearest neighbours weighted 1/d, row-standardised", False),
        "spatialqm_pseudocount": _e(0.1, "SpatialQM getMeanSignalRatio (commit 36e1a59): pseudocount added to "
                                         "the per-feature means before log10", False),
    },
    "ontology": {
        "min_labels": _e(4, f"{_PKG}: labels with a CL id needed by ontology_consistency (6 label pairs)"),
        "min_cells": _e(10, f"{_PKG}: cells a label needs for its embedding centroid to be used"),
        "n_perm": _e(999, f"{_PKG}: label permutations for the Mantel-style p-value (floor 0.001)"),
        "rwr_restart": _e(0.5, "Wang et al. 2025 (Genome Biol, doi 10.1186/s13059-025-03781-6) scGraph-OntoRWR: "
                               "random-walk-with-restart probability on the ontology graph", False),
    },
    "virtual_st": {
        "partial_spearman_min_n": _e(30, "uncertainty-vst-2026 (MIT): minimum group size for partial Spearman "
                                         "(paper notebook uses N_MIN=60; 30 default balances smaller cohorts)"),
        "sparsification_fractions": _e(
            (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
             0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9),
            "uncertainty-vst-2026 (MIT): withholding fractions f in {0.0, 0.05, ..., 0.90}",
            False,
        ),
        "pit_n_levels": _e(19, "uncertainty-vst-2026 (MIT): 19 evenly spaced alpha in [0.05, 0.95]", False),
        "rsc_n_splits": _e(5, "stRSC (Ouyang et al. 2026, MIT): minimum binomial count-splitting replicates",
                           False),
    },
    "denoising": {
        "contrast_k_spatial": _e(10, "openproblems-bio/task_spatial_denoising (MIT): spatial contrast kNN",
                                 False),
        "contrast_k_within_pool": _e(30, "openproblems-bio/task_spatial_denoising (MIT): pool for same-type "
                                         "neighbors", False),
        "contrast_top_n_genes": _e(2000, "openproblems-bio/task_spatial_denoising (MIT): top training-mean "
                                         "genes weighted by 1/m_j", False),
        "boundary_k": _e(6, "openproblems-bio/task_spatial_denoising (MIT): kNN defining boundary cells",
                         False),
        "marker_min_cells": _e(20, "openproblems-bio/task_spatial_denoising (MIT): minimum cells per type",
                               False),
        "marker_min_det": _e(0.1, "openproblems-bio/task_spatial_denoising (MIT): minimum detection fraction",
                             False),
        "marker_fold_enrichment": _e(3.0, "openproblems-bio/task_spatial_denoising (MIT): marker mean share "
                                          "vs max other type", False),
        "mcv_bg_knn": _e(15, "openproblems-bio/task_spatial_denoising (MIT): kNN pooling for background MCV",
                         False),
        "cellspa_min_tx": _e(20.0, "Martinez-de-Morentin et al. 2026 (Nature Methods): HQ cell min transcripts",
                             False),
        "cellspa_max_tx": _e(2000.0, "Martinez-de-Morentin et al. 2026 (Nature Methods): HQ cell max transcripts",
                             False),
        "cellspa_min_genes": _e(20, "Martinez-de-Morentin et al. 2026 (Nature Methods): HQ cell min genes (>20)",
                                False),
    },
    "domains_audit": {
        "se_k": _e(6, "SACCELERATOR (Sun et al. 2026, MIT-0): kNN size for Smoothness Entropy (SE)", False),
        "scs_k": _e(6, "SpaBEAT (Zhao et al. 2026, MIT): kNN graph size for O'Neill edge entropy SCS"),
        "scs_n_perm": _e(100, "SpaBEAT (Zhao et al. 2026, MIT): label permutations for SCS z-score"),
        "boundary_k": _e(10, "spatial-domain-audit (MIT): undirected kNN graph size for boundary-F1", False),
        "rare_frac": _e(0.05, "spatial-domain-audit (MIT): rare-domain primary share threshold (<= 5%)", False),
        "iso_tol": _e(0.02, "spatial-domain-seed-reproducibility (MIT): iso-accuracy |delta ARI| tolerance",
                      False),
        "decouple_instability": _e(0.30, "spatial-domain-seed-reproducibility (MIT): partition instability "
                                         "threshold for score_map_decoupling", False),
    },
    "cna": {
        "min_reciprocal_overlap": _e(0.5, "ST-CNABench (Han et al. 2026, MIT): reciprocal overlap for "
                                          "MatchingRate", False),
        "coherence_k": _e(6, "ST-CNABench (Han et al. 2026, MIT): spatial neighbor count for coherence"),
    },
    "spatial_stats": {
        "cozi_k": _e(10, "COZIpy (Schiller et al. 2026, MIT): default spatial kNN graph size", False),
        "cozi_n_perm": _e(300, "COZIpy (Schiller et al. 2026, MIT): default label permutation count", False),
        "residual_moran_k": _e(6, "GBM-EV-spatial-pseudoreplication (clean-room): row-standardized kNN",
                               False),
        "ctsvg_fdr": _e(0.05, "Li et al. 2025: target FDR for ctSVG FDP/Power", False),
        "grid_coarse": _e(4, f"{_PKG}: coarse grid resolution for global anti-replication similarity"),
        "grid_fine": _e(16, f"{_PKG}: fine grid resolution for local anti-replication similarity"),
        "holdout_buffer_um": _e(200.0, "openproblems-bio/task_spatial_perturbation (MIT): spatial holdout "
                                       "buffer ring in um", False),
        "tile_size_um": _e(400.0, "openproblems-bio/task_spatial_perturbation (MIT): tile width for A/B "
                                  "reliability splits", False),
        "min_reliability": _e(0.8, "openproblems-bio/task_spatial_perturbation (MIT): Spearman-Brown "
                                   "reliability gate for observational contexts", False),
        "aggreg_min_unique_frac": _e(0.5, "AggReg-seq (MIT): provisional min unique mapped coordinate share "
                                          "before flagging registration collapse"),
    },
    # Recorded, not wired: aqi.py keeps these literals. tests/test_thresholds.py checks that its parameter
    # defaults agree; the body literals (w_coh_range, softmin_floor, default_target_depth,
    # coverage_limited_no_dict_frac) are recorded only.
    "aqi": {
        "min_type_n": _e(50, f"{_PKG} (aqi.py): a predicted type needs this many cells to be scored"),
        "p_softmin": _e(-4.0, f"{_PKG} (aqi.py): power of the soft-min over the purity and fidelity terms"),
        "w_coh_range": _e([0.85, 1.0], f"{_PKG} (aqi.py): range of the coherence multiplier"),
        "softmin_floor": _e(0.01, f"{_PKG} (aqi.py): terms are clipped to at least this before the soft-min"),
        "default_target_depth": _e(50.0, f"{_PKG} (aqi.py): panel depth when median_depth is not given"),
        "coverage_min_frac": _e(0.03, f"{_PKG} (aqi.py): share of confident cells that makes a lineage expected"),
        "coverage_min_cells": _e(50, f"{_PKG} (aqi.py): confident cells that make a lineage expected"),
        "coverage_margin": _e(0.25, f"{_PKG} (aqi.py): top-minus-second marker z-score of a confident call"),
        "reference_coverage_min_frac": _e(0.03, f"{_PKG} (aqi.py): reference share of an abundant lineage"),
        "coverage_limited_no_dict_frac": _e(0.5, f"{_PKG} (aqi.py): no_dict_frac above which coverage_limited "
                                                 "is flagged"),
    },
}


def value(module: str, name: str):
    """``THRESHOLDS[module][name]["value"]``: what the metric modules use as a default."""
    return THRESHOLDS[module][name]["value"]


def thresholds_for(module: str, **overrides) -> dict:
    """Return ``{name: value}`` of the thresholds registered for ``module``, with ``overrides`` applied.

    Parameters
    ----------
    module : str
        Key in :data:`THRESHOLDS` (e.g. ``'purity'``, ``'spatial'``, ``'panel'``).
    **overrides
        Caller-supplied parameter values that override the table defaults.

    Returns
    -------
    dict
        ``{name: value}`` mapping every registered threshold of ``module`` to its effective value.
    """
    if module not in THRESHOLDS:
        raise KeyError(f"unknown threshold module {module!r}; expected one of {sorted(THRESHOLDS)}")
    unknown = set(overrides) - set(THRESHOLDS[module])
    if unknown:
        raise KeyError(f"unknown threshold(s) {sorted(unknown)} for module {module!r}")
    return {k: overrides.get(k, e["value"]) for k, e in THRESHOLDS[module].items()}
