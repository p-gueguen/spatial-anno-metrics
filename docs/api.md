# API

Every name below is importable from the top-level package, e.g.
`from spatial_anno_metrics import internal_validity`. Sections follow the metric catalog order.

```{eval-rst}
.. currentmodule:: spatial_anno_metrics
```

## `internal`

Reference-free internal validity of a labeling on an embedding.

```{eval-rst}
.. autosummary::
   :toctree: generated

   internal_validity
   isolated_label_scores
   clisi
   leiden_label_agreement
   kmeans_label_agreement
```

## `isc`

Inter-sample consistency: is each cell type reproducible across biological samples.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ISC_BLACKLIST_PATTERNS
   inter_sample_consistency
   isc_regime
```

## `fidelity`

Marker-program fidelity (reference-free, needs marker sets).

```{eval-rst}
.. autosummary::
   :toctree: generated

   marker_program_fidelity
   marker_gene_overlap
```

## `external`

External harness (needs ground truth).

```{eval-rst}
.. autosummary::
   :toctree: generated

   avg_bio
   external_scores
   element_centric_similarity
   spatial_ari
   hierarchical_accuracy
   composition_accuracy
   deconvolution_metrics
   deconvolution_rank_score
```

## `panel`

Panel adequacy: can a target gene panel resolve a reference's cell types at the panel's own depth.

```{eval-rst}
.. autosummary::
   :toctree: generated

   panel_resolvability
```

## `battery`

The reference-free quality battery in one guarded call.

```{eval-rst}
.. autosummary::
   :toctree: generated

   annotation_quality
```

## `aqi`

AQI: the single Annotation Quality Index headline, with its advisory lineage-coverage helpers.

```{eval-rst}
.. autosummary::
   :toctree: generated

   annotation_quality_index
```

## `conformal`

Conformal prediction sets, calibration error and conformal novelty p-values for cell-type annotation.

```{eval-rst}
.. autosummary::
   :toctree: generated

   conformal_prediction_sets
   ontology_fallback_conformal
   calibration_error
   conformal_novelty
   multiclass_brier_score
   binary_top1_brier
   risk_coverage_aurc
   smooth_ece
   signed_calibration_bias
   top1_brier_skill_score
   multiclass_brier_skill_score
```

## `consensus`

Multi-annotator consensus with ontology-path voting, and its entropy.

```{eval-rst}
.. autosummary::
   :toctree: generated

   consensus_entropy
```

## `purity`

Marker co-expression / contamination purity.

```{eval-rst}
.. autosummary::
   :toctree: generated

   crisp_purity
   mecr
   pmp
   nmp
   ncp
   coexpression_similarity
   relative_pairwise_ct_expression
```

## `spatial`

Spatial label-quality metrics: does the cell-type label make SPATIAL sense.

```{eval-rst}
.. autosummary::
   :toctree: generated

   spatial_coherence
   neighborhood_sanity
   neighbor_contamination
   residual_spatial_autocorrelation
   spatial_organization_consistency
```

## `confidence`

Per-cell confidence / uncertainty (reference-free, given marker sets).

```{eval-rst}
.. autosummary::
   :toctree: generated

   per_cell_confidence
   label_stability
```

## `signal_qc`

Annotation-independent signal / QC metrics, squidpy-compatible.

```{eval-rst}
.. autosummary::
   :toctree: generated

   moran_signal
   signal_to_noise
   sparsity
   detection_entropy
   tx_per_area
   tx_per_cell
   transcript_qc
   extended_spatialqm_metrics
   run_signal_qc
```

## `ontology`

Ontology-aware annotation metrics: whether labels sit in the embedding the way the Cell Ontology relates them.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ontology_consistency
```

## `decomposition`

Decomposition metrics: scores read from per-cell cell-type weights of a deconvolution (e.g. RCTD full mode).

```{eval-rst}
.. autosummary::
   :toctree: generated

   decomposition_purity
```

## `io`

Input adapters: get the AnnData the metrics read out of other containers.

```{eval-rst}
.. autosummary::
   :toctree: generated

   from_spatialdata
   segtraq_covariates
```

## `thresholds`

Every hard-coded constant the metrics use, with where it comes from.

```{eval-rst}
.. autosummary::
   :toctree: generated

   thresholds.THRESHOLDS
   thresholds.thresholds_for
```

## `augment`

Controlled AnnData data augmentation and behavioral contract verification.

```{eval-rst}
.. autosummary::
   :toctree: generated

   AUGMENTATIONS
   METRIC_CONTRACTS
   perturb_anndata
   verify_metric_contracts
```

## `metric_registry`

Machine-readable directionality, anti-Goodhart pairing, dual ``_qc_pass`` reporting, and spatial-proteomics QC.

```{eval-rst}
.. autosummary::
   :toctree: generated

   MetricDirection
   MetricStrength
   MetricInfo
   is_rankable_direction
   evaluate_with_qc_pass
   protein_qc_metrics
```

## `virtual_st`

Virtual spatial transcriptomics uncertainty, multiscale RSC, pairwise accuracy, and held-out-gene control ladders.

```{eval-rst}
.. autosummary::
   :toctree: generated

   partial_spearman_uncertainty
   per_group_sparsification
   nonrandomized_pit_calibration
   marginal_baseline_pit
   reproducible_signal_correlation
   normalized_pairwise_accuracy
   heldout_gene_control_ladder
```

## `denoising`

Spatial denoising and spillover calibration slopes, boundary leakage, background-aware MCV, and 3-view selection audits.

```{eval-rst}
.. autosummary::
   :toctree: generated

   cross_split_contrast_slopes
   boundary_marker_leakage
   background_aware_mcv
   three_view_selection_audit
   cellspa_coverage_adjusted_score
```

## `domains_audit`

Spatial domain entropy, SCS, construct validity, halo edge retention, seed reproducibility, and coverage-adjusted ranking.

```{eval-rst}
.. autosummary::
   :toctree: generated

   smoothness_entropy
   cross_method_entropy
   spatial_coherence_score_scs
   domain_construct_validity
   halo_edge_retention
   seed_reproducibility_audit
   integration_coverage_ranking
```

## `cna`

Spatial copy number alteration segment matching, tumor classification audit, dual-view subclones, and bin specificity.

```{eval-rst}
.. autosummary::
   :toctree: generated

   cna_segment_matching
   cna_tumor_classification_audit
   cna_dual_view_subclone_eval
   cna_signal_and_specificity
```

## `spatial_stats`

Directional neighbor preference, residual Moran pseudoreplication gate, ctSVG metrics, anti-replication, spatial holdout, and array geometry.

```{eval-rst}
.. autosummary::
   :toctree: generated

   conditional_neighbor_preference_cozi
   residual_moran_pseudoreplication_gate
   ctsvg_evaluation
   spatial_grid_antireplication
   buffered_spatial_holdout_split
   reliability_gated_pearson_delta
   energy_distance
   compute_witness_hmac
   verify_witness_hmac
   sampling_geometry_metrics
   aggreg_mass_prior_diagnostic
```


