"""Tests for thresholds.py - one table of every hard-coded constant, with its source."""
from __future__ import annotations

import importlib
import inspect

import pytest

anndata = pytest.importorskip("anndata")

# (module, function, parameter) -> (THRESHOLDS module, name). aqi.py keeps its literals (only its PMP call may
# change), so its rows guard the table against drifting from the code.
DEFAULTS = {
    ("internal", "internal_validity", "n_neighbors"): ("internal", "n_neighbors"),
    ("internal", "internal_validity", "subsample"): ("internal", "subsample"),
    ("battery", "annotation_quality", "n_neighbors"): ("battery", "n_neighbors"),
    ("battery", "annotation_quality", "subsample"): ("battery", "subsample"),
    ("isc", "inter_sample_consistency", "min_cells"): ("isc", "min_cells"),
    ("isc", "inter_sample_consistency", "min_samples"): ("isc", "min_samples"),
    ("isc", "isc_regime", "thr_g"): ("isc", "iscg"),
    ("isc", "isc_regime", "thr_l"): ("isc", "iscl"),
    ("fidelity", "marker_gene_overlap", "n_top"): ("fidelity", "overlap_n_top"),
    ("external", "element_centric_similarity", "alpha"): ("external", "ecs_alpha"),
    ("external", "hierarchical_accuracy", "partial"): ("external", "hierarchical_partial"),
    ("panel", "panel_resolvability", "target_depth"): ("panel", "target_depth"),
    ("panel", "panel_resolvability", "max_cells_per_type"): ("panel", "max_cells_per_type"),
    ("panel", "panel_resolvability", "cv"): ("panel", "cv_folds"),
    ("conformal", "conformal_prediction_sets", "alpha"): ("conformal", "alpha"),
    ("purity", "nmp", "max_neg_frac"): ("purity", "nmp_max_neg_frac"),
    ("purity", "nmp", "min_other_frac"): ("purity", "nmp_min_other_frac"),
    ("purity", "ncp", "coexpr_threshold"): ("purity", "ncp_coexpr_threshold"),
    ("purity", "ncp", "moldia_threshold"): ("purity", "ncp_moldia_threshold"),
    ("purity", "ncp", "max_genes"): ("purity", "ncp_max_genes"),
    ("purity", "ncp", "max_pairs"): ("purity", "ncp_max_pairs"),
    ("spatial", "spatial_coherence", "n_neighs"): ("spatial", "coherence_n_neighs"),
    ("spatial", "spatial_coherence", "pas_threshold"): ("spatial", "pas_threshold"),
    ("spatial", "neighborhood_sanity", "n_neighs"): ("spatial", "sanity_n_neighs"),
    ("spatial", "neighbor_contamination", "n_neighs"): ("spatial", "contamination_n_neighs"),
    ("confidence", "label_stability", "drop_frac"): ("confidence", "stability_drop_frac"),
    ("confidence", "label_stability", "reps"): ("confidence", "stability_reps"),
    ("signal_qc", "moran_signal", "n_neighs"): ("signal_qc", "moran_n_neighs"),
    ("aqi", "annotation_quality_index", "min_type_n"): ("aqi", "min_type_n"),
    ("aqi", "annotation_quality_index", "p_softmin"): ("aqi", "p_softmin"),
    ("aqi", "_lineage_coverage", "min_frac"): ("aqi", "coverage_min_frac"),
    ("aqi", "_lineage_coverage", "min_cells"): ("aqi", "coverage_min_cells"),
    ("aqi", "_lineage_coverage", "margin"): ("aqi", "coverage_margin"),
    ("aqi", "_reference_coverage", "tau"): ("aqi", "reference_coverage_min_frac"),
    ("internal", "clisi", "n_neighbors"): ("internal", "clisi_n_neighbors"),
    ("internal", "isolated_label_scores", "subsample"): ("internal", "subsample"),
    ("internal", "leiden_label_agreement", "n_neighbors"): ("internal", "leiden_n_neighbors"),
    ("internal", "leiden_label_agreement", "resolutions"): ("internal", "leiden_resolutions"),
    ("internal", "kmeans_label_agreement", "n_init"): ("internal", "kmeans_n_init"),
    ("isc", "inter_sample_consistency", "n_pcs"): ("isc", "n_pcs"),
    ("purity", "crisp_purity", "n_null"): ("purity", "null_draws"),
    ("purity", "mecr", "n_null"): ("purity", "null_draws"),
    ("purity", "nmp", "n_permutations"): ("purity", "nmp_n_permutations"),
    ("purity", "coexpression_similarity", "min_cells"): ("purity", "coexpr_min_cells"),
    ("spatial", "neighbor_contamination", "n_perm"): ("spatial", "contamination_n_perm"),
    ("external", "spatial_ari", "alpha"): ("external", "spari_alpha"),
    ("external", "spatial_ari", "max_cells"): ("external", "spari_max_cells"),
    ("conformal", "calibration_error", "n_bins"): ("conformal", "ece_n_bins"),
    ("conformal", "conformal_novelty", "fdr"): ("conformal", "novelty_fdr"),
    ("conformal", "conformal_novelty", "n_components"): ("conformal", "novelty_n_components"),
    ("conformal", "conformal_novelty", "frac_train"): ("conformal", "novelty_frac_train"),
    ("consensus", "consensus_entropy", "min_share"): ("consensus", "min_share"),
    ("panel", "panel_resolvability", "f1_resolvable"): ("panel", "f1_adjusted_resolvable"),
    ("panel", "panel_resolvability", "f1_weak"): ("panel", "f1_adjusted_weak"),
    ("ontology", "ontology_consistency", "n_perm"): ("ontology", "n_perm"),
    ("ontology", "ontology_consistency", "min_cells"): ("ontology", "min_cells"),
    ("ontology", "ontology_consistency", "rwr_restart"): ("ontology", "rwr_restart"),
    ("purity", "relative_pairwise_ct_expression", "min_cells"): ("purity", "rel_pairwise_min_cells"),
    ("spatial", "residual_spatial_autocorrelation", "n_neighs"): ("spatial", "residual_moran_n_neighs"),
    ("spatial", "residual_spatial_autocorrelation", "min_cells"): ("spatial", "residual_moran_min_cells"),
    ("spatial", "residual_spatial_autocorrelation", "min_raw_moran"): ("spatial", "residual_moran_min_raw"),
    ("spatial", "spatial_organization_consistency", "n_neighs"): ("spatial", "org_consistency_n_neighs"),
    ("spatial", "spatial_organization_consistency", "min_cells"): ("spatial", "org_consistency_min_cells"),
    ("spatial", "spatial_organization_consistency", "min_samples"): ("spatial", "org_consistency_min_samples"),
    ("virtual_st", "partial_spearman_uncertainty", "min_n"): ("virtual_st", "partial_spearman_min_n"),
    ("virtual_st", "per_group_sparsification", "fractions"): ("virtual_st", "sparsification_fractions"),
    ("virtual_st", "nonrandomized_pit_calibration", "n_levels"): ("virtual_st", "pit_n_levels"),
    ("virtual_st", "marginal_baseline_pit", "n_levels"): ("virtual_st", "pit_n_levels"),
    ("virtual_st", "reproducible_signal_correlation", "n_splits"): ("virtual_st", "rsc_n_splits"),
    ("virtual_st", "normalized_pairwise_accuracy", "n_splits"): ("virtual_st", "rsc_n_splits"),
    ("denoising", "cross_split_contrast_slopes", "k_spatial"): ("denoising", "contrast_k_spatial"),
    ("denoising", "cross_split_contrast_slopes", "k_within_pool"): ("denoising", "contrast_k_within_pool"),
    ("denoising", "cross_split_contrast_slopes", "top_n_genes"): ("denoising", "contrast_top_n_genes"),
    ("denoising", "boundary_marker_leakage", "k"): ("denoising", "boundary_k"),
    ("denoising", "boundary_marker_leakage", "min_cells"): ("denoising", "marker_min_cells"),
    ("denoising", "boundary_marker_leakage", "min_det"): ("denoising", "marker_min_det"),
    ("denoising", "boundary_marker_leakage", "fold_enrichment"): ("denoising", "marker_fold_enrichment"),
    ("denoising", "background_aware_mcv", "k_knn"): ("denoising", "mcv_bg_knn"),
    ("denoising", "cellspa_coverage_adjusted_score", "min_tx"): ("denoising", "cellspa_min_tx"),
    ("denoising", "cellspa_coverage_adjusted_score", "max_tx"): ("denoising", "cellspa_max_tx"),
    ("denoising", "cellspa_coverage_adjusted_score", "min_genes"): ("denoising", "cellspa_min_genes"),
    ("domains_audit", "smoothness_entropy", "k"): ("domains_audit", "se_k"),
    ("domains_audit", "spatial_coherence_score_scs", "k"): ("domains_audit", "scs_k"),
    ("domains_audit", "spatial_coherence_score_scs", "n_perm"): ("domains_audit", "scs_n_perm"),
    ("domains_audit", "domain_construct_validity", "k"): ("domains_audit", "boundary_k"),
    ("domains_audit", "domain_construct_validity", "rare_frac"): ("domains_audit", "rare_frac"),
    ("domains_audit", "halo_edge_retention", "k"): ("domains_audit", "boundary_k"),
    ("domains_audit", "seed_reproducibility_audit", "iso_tol"): ("domains_audit", "iso_tol"),
    ("domains_audit", "seed_reproducibility_audit", "decouple_instability"): (
        "domains_audit",
        "decouple_instability",
    ),
    ("cna", "cna_segment_matching", "min_reciprocal_overlap"): ("cna", "min_reciprocal_overlap"),
    ("cna", "cna_tumor_classification_audit", "k"): ("cna", "coherence_k"),
    ("spatial_stats", "conditional_neighbor_preference_cozi", "k"): ("spatial_stats", "cozi_k"),
    ("spatial_stats", "conditional_neighbor_preference_cozi", "n_perm"): ("spatial_stats", "cozi_n_perm"),
    ("spatial_stats", "residual_moran_pseudoreplication_gate", "k"): ("spatial_stats", "residual_moran_k"),
    ("spatial_stats", "ctsvg_evaluation", "fdr"): ("spatial_stats", "ctsvg_fdr"),
    ("spatial_stats", "spatial_grid_antireplication", "coarse_grid"): ("spatial_stats", "grid_coarse"),
    ("spatial_stats", "spatial_grid_antireplication", "fine_grid"): ("spatial_stats", "grid_fine"),
    ("spatial_stats", "buffered_spatial_holdout_split", "buffer_um"): ("spatial_stats", "holdout_buffer_um"),
    ("spatial_stats", "reliability_gated_pearson_delta", "tile_size_um"): ("spatial_stats", "tile_size_um"),
    ("spatial_stats", "reliability_gated_pearson_delta", "min_reliability"): (
        "spatial_stats",
        "min_reliability",
    ),
    ("spatial_stats", "aggreg_mass_prior_diagnostic", "min_unique_frac"): (
        "spatial_stats",
        "aggreg_min_unique_frac",
    ),
}


def test_every_entry_has_a_value_a_source_and_a_provisional_flag():
    from spatial_anno_metrics.thresholds import THRESHOLDS

    for module, entries in THRESHOLDS.items():
        for name, e in entries.items():
            assert set(e) == {"value", "source", "provisional"}, (module, name)
            assert isinstance(e["provisional"], bool) and e["source"].strip(), (module, name)
    assert THRESHOLDS["isc"]["iscg"]["value"] == 0.74 and THRESHOLDS["isc"]["iscl"]["value"] == 0.45
    assert THRESHOLDS["isc"]["iscg"]["provisional"] is True


def test_function_defaults_are_the_table_values():
    from spatial_anno_metrics.thresholds import THRESHOLDS

    wrong = []
    for (mod, fn, param), (tm, tn) in DEFAULTS.items():
        f = getattr(importlib.import_module(f"spatial_anno_metrics.{mod}"), fn)
        default = inspect.signature(f).parameters[param].default
        if default != THRESHOLDS[tm][tn]["value"] or type(default) is not type(THRESHOLDS[tm][tn]["value"]):
            wrong.append((mod, fn, param, default, THRESHOLDS[tm][tn]["value"]))
    assert not wrong, wrong


def test_isc_thresholds_echo_the_table():
    from spatial_anno_metrics.isc import ISC_THRESHOLDS
    from spatial_anno_metrics.thresholds import THRESHOLDS, thresholds_for

    assert ISC_THRESHOLDS == {k: THRESHOLDS["isc"][k]["value"] for k in ("iscg", "iscl")}
    t_isc = thresholds_for("isc", min_cells=25)
    assert t_isc["min_cells"] == 25 and t_isc["iscg"] == 0.74
    with pytest.raises(KeyError, match="unknown threshold module"):
        thresholds_for("nonexistent")
    with pytest.raises(KeyError, match="unknown threshold"):
        thresholds_for("isc", bad_param=1)

    from spatial_anno_metrics.thresholds import value

    assert value("isc", "min_cells") == 10
    assert THRESHOLDS["isc"]["min_cells"]["value"] == 10
