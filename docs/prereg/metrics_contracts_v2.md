# Pre-Registration: `spatial-anno-metrics` Behavioral Contracts v2 (`metrics_contracts_v2`)

**Status:** Frozen Draft (awaiting promotion to `docs/prereg/metrics_contracts_v2.md` before implementation)
**Target repository:** `spatial-anno-metrics` (MIT open-source library; baseline `main` @ `a007e67`)
**Date:** 2026-12-21
**Scope:** Public behavioral contract verification harness (`augment.py`, `benchmarks/augmentation/`, `benchmarks/worlds/`, `tests/test_metric_metamorphic_laws.py`), `BENCHMARK_CARD.md`, and `api/contract.yaml`.

---

## 1. Purpose, Maturity Role, and Governance

`spatial-anno-metrics` is a **targeted study / meta-benchmark** that verifies the behavioral validity of spatial and single-cell cell-type annotation evaluation metrics (monotonic failure detection, negative-control invariance, and documented failure-mode caveats). It is **not** a competing-method leaderboard and is exempt from cross-cohort leaderboard rank-saturation checks.

### 1.1 Deliverables and Execution Boundary
- **Tier A (zero-recompute / existing-operator & metadata upgrades - gated and landed FIRST):**
  1. Expand `METRIC_CONTRACTS` and `benchmarks/augmentation/run_contracts.py` from `18` keys (`14/54` metric exports) to cover all `25` Tier-A-ready uncontracted public metrics (`39/54` total functions in Tier A).
  2. Fix `isc.integrated` `0`-row coverage blind spot by adding a `>= 5`-sample cohort (`isc.min_samples = 5`).
  3. Replace the degenerate `truth == label` (`acc = 1.0`) calibration baseline with a realistic non-degenerate probability baseline (`acc in (0.65, 0.90)`).
  4. Thread `seed` into stochastic evaluators, raise `nmp` `n_permutations` from `10` to package default `20`, raise default `--seeds` from `2` to `5` (`10` for frozen verification), skip redundant deterministic repeats, adopt the Student-t / MAD / `abs_floor = 1e-3` statistical gate, and persist `sd0`, `mad0`, `n_seeds`, `thr_source`, `independence_class`, and `tier` in `contract_report.csv`.
  5. Add Tier A diagnostics to `conformal_novelty`: separate ranking (`AUROC`/`PR-AUC`) from BH-FDR calling (`q <= fdr`), expose `k_min_BH = ceil(n_q / (fdr * (n_cal + 1)))` in `summary`, and update its stale toy-only docstring.
  6. Fix inaccurate caveat text (`fid.mean_auc` `depth_loss` drop; full-100% `type_swap` bijective invariance on `ecs`/ARI/NMI).
  7. Add public `BENCHMARK_CARD.md` and `api/contract.yaml`, wire locally staged public OpenProblems ROI Picks #1, #2, and #5 (`--cache-dir`), and regenerate `benchmarks/augmentation/results/{contract_report.csv,summary.md}`.
- **Tier B (targeted new operators, fixtures, lightweight High-K worlds, and orthogonal cohorts - executed AFTER Tier A passes):**
  1. Add `ambient_soup` (v2 default, keeping legacy `ambient` / `ambient_uniform`), `doublet` (`conserve_depth=True` default + `mode="homotypic"` control), `genuine_coexpression`, `open_set_holdout`, `state_gradient` (with smooth spatial-axis alignment) + `gradient_discretize`, `rare_class_drop`, `temp_scale`, and `confidence_shuffle` to `augment.py`.
  2. Contract the remaining `15` Tier-B-only metrics plus `isc_regime` unit/boundary contract (`54/54` metric coverage).
  3. Add lightweight, dependency-free parameterized synthetic worlds (`K = 6..40` cell types, `< 1%` rare classes, hierarchical clades, doublets, continuous gradients, open-set unseen types) under `benchmarks/worlds/` for fast CI/open reproducibility, retiring duplicate heavy R/GPU simulator forks inside this library.
  4. Run stratified contract verification across the public non-locked orthogonal-truth cohort roster at `--seeds 10` and add the lightweight DE-recovery biological-consequence check.

### 1.2 Parked Feature Branches
- `feat/leiden-agreement` is already merged into `main` (`a007e67`).
- `feat/consensus-countsplit` (`count_split` + Dawid-Skene EM weighting) and `feat/isc-split-merge` (`detect_splits=False`) remain parked out of v2 Tier A and are deferred to optional post-v2 v0.9.0 PRs.
- `feat/conformal-novelty` remains held (not merged) due to cross-patient FDP inflation (`0.11-0.36`), pooled calibration/query smoothing violating proven PRDS guarantees, and an inversion on Xenium breast `Epithelial` (`AUC = 0.1454`). Full algorithmic redesign of `conformal_novelty` is deferred beyond v2.

---

## 2. Four-Part Ground-Truth Epistemology Standard

Every contract cohort and verification table MUST declare and enforce all four axes:

1. **Ground-Truth Independence Class (never pooled into a single headline pass rate):**
   - `orthogonal_independent`: zero shared input features or co-expressed surrogates (e.g., RNA evaluated against strictly stripped orthogonal protein gates, adjacent-section CODEX grids, or orthogonal DNA/CNV + pathology truth).
   - `cross_modality_consensus`: multi-modality consensus or cross-platform paired RNA where features are coupled (e.g., WNN RNA+ADT consensus, paired dissociated scRNA DE anchor).
   - `same_modality_expert`: single-modality expert/author labels or RNA consensus.
   - `causal_semisynthetic`: controlled synthetic or semi-synthetic perturbation/injection truth.
2. **Modality Identifiability Ceiling:** Track panel resolvability (`panel_resolvability` Bayes ceiling) alongside annotation contracts so unresolvable panel-limited sibling confusions are separated from resolvable misclassifications.
3. **Beyond-Hard-Label Truth:** Extend contract testing beyond crisp single labels to `soft` posteriors (inter-rater/cross-modality uncertainty scored via proper scoring rules), `composite/doublet` weights (`obsm["sam_true_weights"]`), `continuous_state` trajectories (`obs["sam_gradient_t"]`), and `open_set_unseen` populations (`obs["sam_is_unseen"]`).
4. **Biological-Consequence Anchoring:** Pair every perturbation regime with (a) `< 2%` rare-class sensitivity (`rare_class_drop`), (b) genuine cross-lineage biological co-expression preservation (`genuine_coexpression`), and (c) a lightweight downstream DE-recovery check (`de_top20_overlap` and `de_logfc_spearman` via fast Wilcoxon/t-test against unperturbed truth; no full ligand-receptor or pathway pipeline inside this package).

---

## 3. Export Coverage Plan (`64` `__all__` Exports)

Classification of `spatial_anno_metrics.__all__` (`main` @ `a007e67`):
- **5 config/constants** (exempt): `AUGMENTATIONS`, `ISC_BLACKLIST_PATTERNS`, `METRIC_CONTRACTS`, `THRESHOLDS`, `thresholds_for`.
- **5 helpers/I/O/runners** (unit-tested, not `AnnData` metric contracts): `from_spatialdata`, `segtraq_covariates`, `perturb_anndata`, `verify_metric_contracts`, `isc_regime` (explicit boundary/quadrant unit contract).
- **54 metric/scorer functions:**
  - **Already contracted (14 functions / 18 keys):** `external_scores` (`ext.macro_f1`), `internal_validity` (`iv.integrated`), `marker_program_fidelity` (`fid.mean_auc`), `pmp`, `nmp`, `relative_pairwise_ct_expression` (`rel_pw_ct`), `residual_spatial_autocorrelation` (`resid_moran.explained`, `resid_moran.residual`), `spatial_organization_consistency` (`spatial_org.corr`, `spatial_org.offdiag`), `spatial_coherence` (`sc.mean_coherence`, `sc.pas`, `sc.chaos`), `inter_sample_consistency` (`isc.integrated` - currently `0` rows due to `< 5` samples, fixed in Tier A), `annotation_quality_index`, `calibration_error`, `risk_coverage_aurc`, `multiclass_brier_score`.
  - **Tier A additions (25 functions - zero new perturbation operators required):** `smooth_ece`, `signed_calibration_bias` (`|bias|` + signed check), `multiclass_brier_skill_score`, `binary_top1_brier`, `crisp_purity`, `mecr`, `ncp`, `coexpression_similarity`, `spatial_ari`, `neighbor_contamination`, `neighborhood_sanity`, `isolated_label_scores`, `clisi`, `leiden_label_agreement` (guarded by optional `igraph`), `kmeans_label_agreement`, `avg_bio`, `element_centric_similarity`, `composition_accuracy`, `marker_gene_overlap`, `per_cell_confidence`, `moran_signal`, `signal_to_noise`, `sparsity`, `detection_entropy`, `tx_per_area`, `tx_per_cell`, `run_signal_qc` (orchestrator smoke/delegation), `annotation_quality` (orchestrator smoke/graceful-degradation). *(25 metric functions + 2 orchestrators accounted for cleanly.)*
  - **Tier B additions (15 functions requiring new fixtures/operators):** `top1_brier_skill_score` (non-degenerate `acc in (0, 1)` fixture), `conformal_prediction_sets` (disjoint calibration split), `conformal_novelty` (`open_set_holdout` + ranking/BH split), `panel_resolvability` (reference-side depth/panel perturbations), `hierarchical_accuracy` (multi-level hierarchy fixture e.g. `cluster_L1..L3`), `ontology_consistency` (CL OBO + mapping fixture), `consensus_entropy` (multi-annotator panel fixture), `label_stability` (`annotate_fn` callable), `decomposition_purity` (`obsm[weights_key]` fixture), `deconvolution_metrics` and `deconvolution_rank_score` (pseudo-spot proportion-matrix fixture), `transcript_qc` (molecule-level DataFrame fixture), plus unit boundary contract for `isc_regime`.

---

## 4. Perturbation Operators Specification (`augment.py` v2)

All operators return a fresh `AnnData` copy, preserve sparse/dense matrices, refresh `obs["total_counts"]` and `obsm["X_pca"]` when counts change, clear stale `obsp` spatial graphs when coordinates change, and log parameters in `uns["sam_augmentation"]`.

1. **`ambient` (`ambient_uniform` alias) [Legacy v0.8.0]:** Preserved unchanged for regression parity (`X + Poisson(l)` int; `X + Exp(l * mean(X > 0))` float).
2. **`ambient_soup` [Tier B, v2 default ambient operator]:**
   - Bulk tissue-composition profile `p_soup = X.sum(axis=0) / X.sum()` over non-control genes (or full matrix if no control flags; optional `soup_weights` override).
   - Cell library `lib_i = X_i.sum()`.
   - Integer counts: `X'_i = Binomial(X_i, 1 - l) + Poisson(l * lib_i * p_soup)`.
   - Float counts: `X'_i = (1 - l) * X_i + l * lib_i * p_soup`.
   - Expected depth `E[lib'_i] = lib_i` (orthogonal to `depth_loss`); zero-count cells stay zero.
   - **Log-count guard:** If `layer is None` and `X` is non-integer with `X.max() < 30`, emit a `UserWarning` that input appears log-transformed and linear counts are preferred for `ambient_soup`.
3. **`doublet` [Tier B]:**
   - Select `n_dbl = round(l * N)` cells. Pair each cell `i` (type `A`) with partner `j` from a distinct lineage (`mode="heterotypic"`, default) or same type (`mode="homotypic"` control), with `w_i ~ Beta(2, 2)`.
   - Default `conserve_depth=True`: `Binomial(X_i, w_i) + Binomial(X_j, 1 - w_i)` (int) or `w_i * X_i + (1 - w_i) * X_j` (float), decoupling purity from library-size metrics. Optional `conserve_depth=False` (`X_i + X_j`) for 2x-UMI QC checks.
   - Records `obs["sam_is_doublet"]` (bool) and `obsm["sam_true_weights"]` (`N x K` composite truth); primary hard label = argmax (`A` if `w_i >= 0.5` else `B`).
4. **`genuine_coexpression` [Tier B negative control]:**
   - Inject 1-2 cross-lineage markers of type `B` at fraction `l` into a `25%` subpopulation of type `A` in **both** query `adata` and `reference`.
   - Verifies reference-based `nmp`/`ncp` stay `must_be_invariant` while label-free `crisp_purity`/`mecr` explicitly document `known_caveat`.
5. **`open_set_holdout` [Tier B]:**
   - Drop `level` (`1, 2`) classes (first a `< 2%` rare or medium lineage, then a sibling subtype) from `reference` and `marker_sets` while keeping query cells intact.
   - Flag `obs["sam_is_unseen"] = True` and reassign unseen query predictions to nearest remaining reference centroid to stress forced-assignment metrics.
6. **`state_gradient` & `gradient_discretize` [Tier B]:**
   - `state_gradient`: pick two related states `(A, B)`, assign `t_i in [0, 1]` to fraction `l` of `A U B` cells. When `obsm["spatial"]` exists, align `t_i` smoothly along a spatial axis (+ small Gaussian noise) rather than salt-and-pepper random placement so spatial coherence is not artificially tripped. Mix counts via `Binomial(X_A, 1 - t_i) + Binomial(X_B, t_i)` (int) or `(1 - t_i) * X_A + t_i * X_B` (float). Store `obs["sam_gradient_t"]` and soft weights `(1 - t_i, t_i)` in `obsm["sam_true_weights"]`.
   - `gradient_discretize`: slice `t_i in [0, 1]` into `level` (`0, 2, 4, 6`) arbitrary equal-width discrete bins; verifies internal/spatial metrics do NOT monotonically reward artificial continuum shattering.
7. **`rare_class_drop` [Tier A]:**
   - Select the rarest class with prevalence `< 0.02` (or subsample one to `1.5%` if absent) and flip fraction `l` (`0.0, 0.25, 0.5, 1.0`) of ONLY that class to the most abundant type.
8. **`temp_scale` & `confidence_shuffle` [Tier A]:**
   - Operate on a **non-degenerate** probability baseline (`acc in (0.65, 0.90)` via out-of-fold / depth-thinned marker logistic regression, never `truth == label`).
   - `temp_scale`: `proba' = softmax(tau * z)` (`tau in [1, 2, 4, 8]` overconfident; `[1, 0.5, 0.25]` underconfident), preserving top-1 `argmax` identically.
   - `confidence_shuffle`: permute confidence scores across fraction `l` while keeping `y_pred` fixed.

---

## 5. Behavioral Contract Matrix (`DET` / `INV` / `NDEG` / `CAV`)

| Metric Family / Key | Orient | Tier | `ambient_soup` | `doublet` (het / hom) | `genuine_coexpr` | `state_gradient` | `gradient_discretize` | `open_set_holdout` | `rare_class_drop` | `temp_scale` / `conf_shuffle` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ext.macro_f1` | `+1` | A | `INV` | `CAV` / `INV` | `INV` | `CAV` | `DET` | `DET` | `DET` | `INV` / `INV` |
| `ext.accuracy` | `+1` | A | `INV` | `CAV` / `INV` | `INV` | `CAV` | `DET` | `CAV` (if rare) | `CAV` (blind `<2%`) | `INV` / `INV` |
| `ext.ecs` / `ari` / `nmi` | `+1` | A | `INV` | `CAV` / `INV` | `INV` | `CAV` | `DET` | `DET` | `CAV` | `INV` / `INV` |
| `spatial_ari` | `+1` | A | `INV` | `CAV` / `INV` | `INV` | `CAV` | `DET` | `DET` | `CAV` | `INV` / `INV` |
| `multiclass_brier_score` | `-1` | A | `DET` | `DET` (soft truth) | `INV` | `NDEG` (soft truth) | `DET` | `DET` | `CAV` | `DET` / `DET` |
| `multiclass_brier_skill_score` | `+1` | A | `DET` | `DET` (soft truth) | `INV` | `NDEG` (soft truth) | `DET` | `DET` | `CAV` | `DET` / `DET` |
| `smooth_ece` / `calibration_error` | `-1` | A | `CAV` | `CAV` | `INV` | `CAV` | `CAV` | `DET` | `CAV` | `DET` / `DET` |
| `signed_calibration_bias` | `-1` (`\|bias\|`) | A | `CAV` | `CAV` | `INV` | `CAV` | `CAV` | `DET` (`+`) | `CAV` | `DET` (signed) / `CAV` |
| `top1_brier_skill_score` | `+1` | B | `DET` | `CAV` | `INV` | `CAV` | `CAV` | `DET` | `CAV` | `DET` / `DET` |
| `risk_coverage_aurc` | `-1` | A | `DET` | `CAV` | `INV` | `CAV` | `CAV` | `DET` | `CAV` | `INV` / `DET` |
| `crisp_purity` / `mecr` | `+1/-1` | A | `DET` | `DET` / `INV` | `CAV` (label-free) | `CAV` | `INV` | `INV` | `INV` | - |
| `pmp` | `+1` | A | `DET` | `DET` / `INV` | `CAV` | `CAV` | `CAV` | `CAV` | `CAV` | - |
| `nmp` / `ncp` | `+1` | A | `DET` | `DET` / `INV` | `INV` (ref-aware) | `NDEG` | `CAV` | `CAV` | `CAV` | - |
| `decomposition_purity` | `-1` | B | `DET` | `DET` / `INV` | `CAV` | `CAV` | `CAV` | `CAV` | `INV` | - |
| `iv.integrated` | `+1` | A | `DET` | `DET` / `INV` | `NDEG` | `CAV` | `NDEG` (no reward) | `CAV` | `CAV` | - |
| `isolated_label_scores` | `+1` | A | `DET` | `DET` / `INV` | `NDEG` | `CAV` | `CAV` | `DET` | `DET` (`<2%`) | - |
| `clisi` | `+1` | A | `DET` | `DET` / `INV` | `NDEG` | `CAV` | `CAV` | `CAV` | `CAV` (blind `<2%`) | - |
| `sc.mean_coherence` / `pas` / `chaos` | `+1/-1` | A | `INV` | `INV` / `INV` | `INV` | `NDEG` | `CAV` | `CAV` | `CAV` | - |
| `resid_moran.explained` / `residual` | `+1/-1` | A | `CAV` | `DET` (`residual`) | `NDEG` | `NDEG` (`residual`) | `CAV` | `CAV` | `CAV` | - |
| `conformal_novelty` | `+1` | B | `CAV` | `CAV` | `INV` | `CAV` | `INV` | `DET` (`auroc`) / `CAV` (`BH`) | `DET` (`auroc`) / `CAV` (`k_min_BH`) | - |
| `de_top20_overlap` / `de_logfc_spearman` | `+1` | B | `DET` | `DET` / `INV` | `NDEG` | `NDEG` | `CAV` | `DET` | `DET` (rare DE) | `INV` / `INV` |

*Legacy v0.8.0 caveat updates:*
- `fid.mean_auc` `depth_loss`: update caveat text (empirical drop `-7.2%` on Xenium / `-3.7%` on Yerly exceeds `rel_tol = 0.02`).
- `element_centric_similarity`, `ARI`, `NMI`, `AMI`: document that full 100% bijective `type_swap` leaves partition similarity invariant (`1.0`); test partial swap (`lvl < 1.0`) for `must_detect`.

---

## 6. Statistical Pass/Fail Gate (`verify_metric_contracts` v2)

1. **Evaluator seed threading:** Accept optional `fn(aug, reference, seed=seed)` in `verify_metric_contracts` and pass `seed` to every stochastic metric (`internal_validity`, `nmp` with `n_permutations = 20`, `isolated_label_scores`, `leiden_label_agreement`, `kmeans_label_agreement`, `crisp_purity`, `mecr`, `neighbor_contamination`).
2. **Default seed schedule & deterministic optimization:**
   - `--seeds 5` default for CI / standard `run_contracts.py`; `--seeds 10` for frozen prereg verification.
   - Skip redundant seed loops when BOTH operator (`merge`, `patch_error`, integer `type_swap` `lvl >= 1`, `level == 0` no-op) AND evaluator are deterministic; always run all `n_seeds` at `level == 0` for stochastic evaluators so `sd0` and `mad0` measure real Monte Carlo variance.
3. **Threshold rule:**
   - `thr_noise = max(t_{0.995, n-1} * sd0, 3.0 * 1.4826 * mad0)` (with `n = n_seeds >= 5`, `t_{0.995, 4} = 4.604`).
   - `thr = max(thr_noise, rel_tol * max(|v0|, 1e-3), abs_floor)` with `rel_tol = 0.02`, `abs_floor = 1e-3`.
   - `degrade_thr = max(thr, abs_tol)` with `abs_tol = 0.01` for `must_not_degrade`.
4. **Output schema (`contract_report.csv`):** Add `sd0`, `mad0`, `n_seeds`, `thr_source` (`noise` | `rel_tol` | `abs_floor` | `abs_tol`), `independence_class`, and `tier` columns.

---

## 7. Public Cohort Roster & Lightweight High-K Worlds

| Independence Class | Public Cohort | Units / Scale | License | Role in v2 |
|---|---|---|---|---|
| `orthogonal_independent` | Human skin Xenium Prime 5K + PhenoCycler 60-plex (S-BIAD3788) | 9 donors, 32.6k eval cells, 5 classes | `CC0-1.0` | Primary same-cell RNA vs stripped-protein-gate spatial cohort (`>= 5` donors -> also exercises `isc.integrated`) |
| `orthogonal_independent` | Human liver Xenium + 35-plex IMC (GSE335552) | 3 donors, 45.3k eval cells, 6 classes | `CC-BY-4.0` | Same-cell RNA vs stripped-protein-gate spatial cohort |
| `orthogonal_independent` | SPATCH CosMx 6K / Xenium 5K + adjacent CODEX (PMC12534522) | 3 tumors, 6 slides | Public | Adjacent-section 100-500 um grid & composition contracts only |
| `orthogonal_independent` | Crowell 2025 CRC CosMx WTx + snPATHO-seq/IF (Zenodo 15574384) | 2 donors, 15k cells each | Public | Binary malignant vs benign/stromal orthogonal contracts |
| `orthogonal_independent` | Human tonsil CITE-seq (Zenodo 24683409) & mouse spleen/lymph CITE-seq | 3 human donors + 2 mouse batches | `CC-BY-4.0` / open | Non-spatial RNA vs stripped-ADT calibration & novelty contracts |
| `same_modality_expert` | `xenium_breast_golden`, `yerly2022_bcc` (all 7 patients for ISC + split), `merfish_bregma4` | 1 / 7 / 4 units | Public | Fast committed / local regression cohorts |
| `same_modality_expert` | OpenProblems ROI #1 (`merfish/human_cortex_{2,3,4}`), #2 (`slidetags` x4), #5 (`post_xenium` x2 unlabeled), ABC mouse brain MERFISH subset, CELLxGENE Census public subsets | Multi-section / multi-donor | `CC-BY-4.0` / Allen Terms / 10x Public | Hierarchy (`cluster_L1..L3`), zero-spillover nuclear WTA base, ontology, and unlabeled signal QC |
| `same_modality_expert` | Mouse spinal cord MERFISH (Zhu 2026, 59 types) | 1 section, 59 classes | Public | Real High-K stress cohort (strictly separate from orthogonal tier) |
| `causal_semisynthetic` | Lightweight parameterized public generator (`K = 6..40`) in `benchmarks/worlds/` | Configurable `N`, `K`, rare `< 1%` | MIT | Fast dependency-free CI/open reproducibility for High-K, doublets, gradients, open-set |

---

## 8. Acceptance Criteria & Verification Commands

1. **Tier A Gate (must pass before Tier B starts):**
   - `pytest -q` and `ruff check src tests benchmarks` pass with `0` errors.
   - `python benchmarks/augmentation/run_contracts.py --seeds 5` completes with `n_failed == 0`, `>= 39` metric functions contracted, `isc.integrated` emitting `> 0` rows, `sd0 > 0` on stochastic evaluators, and `BENCHMARK_CARD.md` + `api/contract.yaml` present and valid.
   - `conformal_novelty` emits `k_min_BH` and ranking AUROC/PR-AUC diagnostics with updated docstring and regression tests.
2. **Tier B Gate:**
   - All `54/54` metric functions plus `isc_regime` unit boundary tests covered; `tests/test_metric_metamorphic_laws.py` verifies every new operator (`ambient_soup` depth conservation + log-count warning, `doublet` `conserve_depth`, `genuine_coexpression` `nmp` invariance, `state_gradient` spatial alignment + `gradient_discretize` non-reward, `rare_class_drop`, `temp_scale`, `confidence_shuffle`).
   - Final `--seeds 10` contract sweep passes with `0` `fail_*` verdicts across all 4 stratified independence classes (never pooled).
