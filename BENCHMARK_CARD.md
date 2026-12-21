# Benchmark Card - `spatial-anno-metrics` (`metrics_contracts` v2)

Summary card for the `spatial-anno-metrics` behavioral metric-contract verification harness (MIT open-source library).

## 1. Role and Maturity Target

- **Task / maturity target:** `targeted_study_or_meta_bench` (meta-benchmark verifying evaluation-metric behavior, not a competing-method leaderboard; exempt from cross-cohort leaderboard rank saturation).
- **Pre-registration:** [`docs/prereg/metrics_contracts_v2.md`](docs/prereg/metrics_contracts_v2.md) (v2.0: Tier A implemented; Tier B pre-registered).
- **Machine-readable contract:** [`api/contract.yaml`](api/contract.yaml).

## 2. Four-Part Ground-Truth Epistemology Standard

Every cohort and summary table enforces four separate axes:

1. **Ground-Truth Independence Class** (never pooled into one headline pass rate): `orthogonal_independent`, `cross_modality_consensus`, `same_modality_expert`, `causal_semisynthetic`.
2. **Modality Identifiability Ceiling:** `panel_resolvability` tracks the panel-limited Bayes ceiling alongside annotation contracts.
3. **Beyond-Hard-Label Truth:** Pre-registered extensions for soft posteriors, composite/doublet weights, continuous-state trajectories, and open-set unseen classes.
4. **Biological-Consequence Anchoring:** Rare-class (`< 2%`) sensitivity, genuine cross-lineage co-expression preservation, and downstream DE recovery checks (Tier B).

## 3. Public Export Coverage (`64` `__all__` Exports)

- **5 config/constants (exempt):** `AUGMENTATIONS`, `ISC_BLACKLIST_PATTERNS`, `METRIC_CONTRACTS`, `THRESHOLDS`, `thresholds_for`.
- **5 helpers/I/O/runners:** `from_spatialdata`, `segtraq_covariates`, `perturb_anndata`, `verify_metric_contracts`, `isc_regime` (Tier B unit boundary contract).
- **54 metric/scorer functions:**
  - **Tier A contracted (39 functions):** 14 previously contracted functions (`18` keys) plus 25 newly contracted functions covering calibration/proper scoring (`smooth_ece`, `signed_calibration_bias`, `multiclass_brier_skill_score`, `binary_top1_brier`), reference-free purity (`crisp_purity`, `mecr`, `ncp`, `coexpression_similarity`), spatial quality (`spatial_ari`, `neighbor_contamination`, `neighborhood_sanity`), internal/scIB (`isolated_label_scores`, `clisi`, `leiden_label_agreement`, `kmeans_label_agreement`), external/composition (`avg_bio`, `element_centric_similarity`, `composition_accuracy`), fidelity/confidence (`marker_gene_overlap`, `per_cell_confidence`), signal QC (`moran_signal`, `signal_to_noise`, `sparsity`, `detection_entropy`, `tx_per_area`, `tx_per_cell`, `run_signal_qc`), and `annotation_quality` orchestrator smoke coverage.
  - **Tier B pre-registered (15 functions):** `top1_brier_skill_score`, `conformal_prediction_sets`, `conformal_novelty`, `panel_resolvability`, `hierarchical_accuracy`, `ontology_consistency`, `consensus_entropy`, `label_stability`, `decomposition_purity`, `deconvolution_metrics`, `deconvolution_rank_score`, `transcript_qc`, plus companion fixture/operator expansions and `isc_regime` unit boundary checks.

## 4. Cohorts and Statistical Pass/Fail Gate

- **Default local cohorts (`same_modality_expert`):**
  - `xenium_breast_golden` (2,000 cells x 541 features, spatial + negative controls + markers)
  - `yerly2022_bcc_split` (BCC4-7 query / BCC1-3 reference, 2,000 HVGs + markers)
  - `yerly2022_bcc_full7` (all 7 BCC patients, exercises `inter_sample_consistency` with `min_samples = 5`)
  - `merfish_bregma4_allen_proxy` (optional local mount: 4 sections, spatial)
- **Optional staged OpenProblems ROI cohorts (`--cache-dir` / `SAM_ROI_CACHE_DIR`, `--include-roi`):**
  - Pick #1: `merfish_human_cortex_{2,3,4}` (multi-section hierarchical MERFISH)
  - Pick #2: `slidetags_{human_cortex,human_skin_melanoma,human_tonsil,mouse_embryo}` (nuclear WTA base)
  - Pick #5: `post_xenium_{human_colon_cancer,mouse_brain}` (unlabeled Visium signal QC)
- **Statistical gate (`verify_metric_contracts` v2):**
  - Default `--seeds 5` (CI/standard), `--seeds 10` (frozen prereg verification).
  - Evaluator `seed` threading into stochastic metrics (`internal_validity`, `nmp` with `n_permutations = 20`, `isolated_label_scores`, `leiden_label_agreement`, `kmeans_label_agreement`, `crisp_purity`, `mecr`, `neighbor_contamination`).
  - Redundant deterministic `(operator, evaluator)` seed loops skipped cleanly.
  - Threshold rule: `thr = max(t_{0.995, n-1} * sd0, 3.0 * 1.4826 * mad0, rel_tol * max(|v0|, 1e-3), abs_floor)` with `rel_tol = 0.02`, `abs_floor = 1e-3`, and `abs_tol = 0.01` for `must_not_degrade`.
  - Report schema persists `sd0`, `mad0`, `n_seeds`, `thr_source`, `independence_class`, and `tier`.

## 5. Known Limitations

- **`conformal_novelty` BH cliff:** Under realistic count distributions and finite calibration sets, unadapted BH at `fdr = 0.1` requires `k_min_bh = ceil(n_q / (fdr * (n_cal + 1)))` query cells strictly above `max(s_cal)`. Raw PCA reconstruction residuals correlate negatively with library size (`corr = -0.50` to `-0.70`), producing `0%` detection in realistic worlds despite ranking `AUROC = 0.83-0.90`. `summary` exposes `k_min_bh`, `n_query`, and optional `ranking_auroc`/`ranking_auprc` so ranking is read separately from BH-FDR calling.
- **`spatial_coherence` caveats:** `mean_coherence`, `pas`, and `chaos` invert on adjacent-type `merge` and compact `patch_error`, and false-alarm on correctly labeled `infiltration`.
- **`residual_spatial_autocorrelation` caveats:** `explained_fraction` rewards spatial smoothness/coarseness independently of label vocabulary fidelity and is gated to `NaN` when `raw_median_moran <= 0.05`.
- **Optional dependencies:** `neighborhood_sanity` requires `squidpy`; `leiden_label_agreement` requires `igraph` (`[leiden]` extra). Both skip cleanly when absent.

## 6. Verification Commands

```bash
pytest -q
ruff check src tests benchmarks
python benchmarks/augmentation/run_contracts.py --seeds 5
```
