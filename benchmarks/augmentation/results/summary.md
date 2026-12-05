# Metric Augmentation & Behavioral Contract Report

## Cohort Summary

| dataset | status | n_checks | n_passed | n_failed | n_caveats | n_skipped |
|---|---|---|---|---|---|---|
| xenium_breast_golden | ok | 77 | 57 | 0 | 20 | 0 |
| yerly2022_bcc_split | ok | 63 | 37 | 0 | 11 | 15 |
| merfish_bregma4_allen_proxy | ok | 55 | 41 | 0 | 14 | 0 |

## Top 5 Highest-ROI OpenProblems Dataset Picks

| rank | dataset_id | targets | contract_metrics | local_status |
|---|---|---|---|---|
| 1 | zenodo_spatial/merfish/human_cortex_{2,3,4} | imputation benchmark (clean same-cell panel holdout, ~300 -> ~3.5k genes); annotation benchmark (3-level human cortex hierarchy) | residual_spatial_autocorrelation, spatial_organization_consistency, hierarchical_accuracy | pending_download |
| 2 | zenodo_spatial_slidetags/slidetags/{human_cortex,human_skin_melanoma,human_tonsil,mouse_embryo} | spillover benchmark (zero-lateral-spillover nuclear WTA base); imputation benchmark (clean WTA holdouts); label-swap check (controlled spillover injection) | residual_spatial_autocorrelation, relative_pairwise_ct_expression, neighbor_contamination | pending_download |
| 3 | cellxgene_census/{hlca,tabula_sapiens,dkd,immune_cell_atlas} | annotation benchmark (native CL terms, no manual crosswalk tables); spatial-anno-metrics ontology_consistency | ontology_consistency, inter_sample_consistency, relative_pairwise_ct_expression | pending_download |
| 4 | task_ist_preprocessing/allen_brain_cell_atlas_merfish_combined | annotation benchmark (non-cancer multi-section hierarchical MERFISH); imputation benchmark; spatial_organization_consistency | spatial_organization_consistency, residual_spatial_autocorrelation, relative_pairwise_ct_expression | pending_download |
| 5 | tenx_visium/post_xenium/{human_colon_cancer,mouse_brain} | imputation benchmark (cross-section WTA); same-section panel separability (real vs simulated) | relative_pairwise_ct_expression, residual_spatial_autocorrelation, moran_signal | pending_download |

## Per-Contract Verdicts

| dataset | metric | perturbation | role | verdict | v0 | v_end | rho | first_level |
|---|---|---|---|---|---|---|---|---|
| xenium_breast_golden | ext.macro_f1 | label_noise | must_detect | pass | 1.0000 | 0.4432 | 1.0000 | 0.1000 |
| xenium_breast_golden | ext.macro_f1 | merge | must_detect | pass | 1.0000 | 0.3333 | 1.0000 | 1.0000 |
| xenium_breast_golden | ext.macro_f1 | type_swap | must_detect | pass | 1.0000 | 0.3333 | 1.0000 | 1.0000 |
| xenium_breast_golden | ext.macro_f1 | sibling_confusion | must_detect | pass | 1.0000 | 0.8801 | 1.0000 | 0.2000 |
| xenium_breast_golden | ext.macro_f1 | patch_error | must_detect | pass | 1.0000 | 0.9205 | 1.0000 | 0.2000 |
| xenium_breast_golden | ext.macro_f1 | nuisance_shuffle | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| xenium_breast_golden | ext.macro_f1 | coord_shuffle | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| xenium_breast_golden | ext.macro_f1 | depth_loss | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| xenium_breast_golden | ext.macro_f1 | ambient | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| xenium_breast_golden | fid.mean_auc | label_noise | must_detect | pass | 0.9605 | 0.6616 | 1.0000 | 0.1000 |
| xenium_breast_golden | fid.mean_auc | nuisance_shuffle | must_be_invariant | pass | 0.9605 | 0.9605 | 0.0000 | nan |
| xenium_breast_golden | fid.mean_auc | coord_shuffle | must_be_invariant | pass | 0.9605 | 0.9605 | 0.0000 | nan |
| xenium_breast_golden | fid.mean_auc | infiltration | must_be_invariant | pass | 0.9605 | 0.9605 | 0.0000 | nan |
| xenium_breast_golden | fid.mean_auc | over_split | known_caveat | caveat_observed | 0.9605 | 0.9592 | 0.5000 | nan |
| xenium_breast_golden | fid.mean_auc | ambient | known_caveat | caveat_observed | 0.9605 | 0.9514 | 1.0000 | nan |
| xenium_breast_golden | fid.mean_auc | depth_loss | known_caveat | caveat_observed | 0.9605 | 0.8881 | 1.0000 | 0.5000 |
| xenium_breast_golden | pmp | label_noise | must_detect | pass | 0.6704 | 0.3684 | 1.0000 | 0.1000 |
| xenium_breast_golden | pmp | ambient | must_detect | pass | 0.6704 | 0.5376 | 1.0000 | 0.0500 |
| xenium_breast_golden | pmp | nuisance_shuffle | must_be_invariant | pass | 0.6704 | 0.6704 | 0.0000 | nan |
| xenium_breast_golden | pmp | coord_shuffle | must_be_invariant | pass | 0.6704 | 0.6704 | 0.0000 | nan |
| xenium_breast_golden | pmp | spillover | known_caveat | caveat_observed | 0.6704 | 0.5788 | 1.0000 | 0.1000 |
| xenium_breast_golden | pmp | depth_loss | known_caveat | caveat_observed | 0.6704 | 0.6717 | -0.8000 | nan |
| xenium_breast_golden | resid_moran.explained | label_noise | must_detect | pass | 0.5007 | 0.0976 | 1.0000 | 0.1000 |
| xenium_breast_golden | resid_moran.explained | merge | must_detect | pass | 0.5007 | 0.2704 | 1.0000 | 1.0000 |
| xenium_breast_golden | resid_moran.explained | nuisance_shuffle | must_be_invariant | pass | 0.5007 | 0.5007 | 0.8660 | nan |
| xenium_breast_golden | resid_moran.explained | infiltration | known_caveat | caveat_observed | 0.5007 | nan | 0.5000 | 0.2500 |
| xenium_breast_golden | resid_moran.explained | coord_shuffle | known_caveat | caveat_observed | 0.5007 | nan | 0.0000 | nan |
| xenium_breast_golden | resid_moran.residual | label_noise | must_detect | pass | 0.0496 | 0.0896 | 1.0000 | 0.1000 |
| xenium_breast_golden | resid_moran.residual | merge | must_detect | pass | 0.0496 | 0.0724 | 1.0000 | 1.0000 |
| xenium_breast_golden | resid_moran.residual | spillover | must_detect | pass | 0.0496 | 0.1334 | 1.0000 | 0.1000 |
| xenium_breast_golden | resid_moran.residual | nuisance_shuffle | must_be_invariant | pass | 0.0496 | 0.0496 | -0.8660 | nan |
| xenium_breast_golden | resid_moran.residual | infiltration | must_not_degrade | pass | 0.0496 | 0.0268 | -1.0000 | nan |
| xenium_breast_golden | resid_moran.residual | coord_shuffle | known_caveat | caveat_observed | 0.0496 | -0.0015 | -1.0000 | nan |
| xenium_breast_golden | sc.mean_coherence | label_noise | must_detect | pass | 0.4724 | 0.2152 | 1.0000 | 0.1000 |
| xenium_breast_golden | sc.mean_coherence | coord_shuffle | must_detect | pass | 0.4724 | 0.2345 | 1.0000 | 0.2500 |
| xenium_breast_golden | sc.mean_coherence | nuisance_shuffle | must_be_invariant | pass | 0.4724 | 0.4725 | -0.8660 | nan |
| xenium_breast_golden | sc.mean_coherence | depth_loss | must_be_invariant | pass | 0.4724 | 0.4724 | 0.0000 | nan |
| xenium_breast_golden | sc.mean_coherence | ambient | must_be_invariant | pass | 0.4724 | 0.4724 | 0.0000 | nan |
| xenium_breast_golden | sc.mean_coherence | merge | known_caveat | caveat_observed | 0.4724 | 0.6091 | -1.0000 | nan |
| xenium_breast_golden | sc.mean_coherence | infiltration | known_caveat | caveat_observed | 0.4724 | 0.3160 | 1.0000 | 0.2500 |
| xenium_breast_golden | sc.mean_coherence | patch_error | known_caveat | caveat_observed | 0.4724 | 0.4936 | -1.0000 | nan |
| xenium_breast_golden | sc.pas | label_noise | must_detect | pass | 0.5100 | 0.9012 | 1.0000 | 0.1000 |
| xenium_breast_golden | sc.pas | coord_shuffle | must_detect | pass | 0.5100 | 0.9095 | 1.0000 | 0.2500 |
| xenium_breast_golden | sc.pas | nuisance_shuffle | must_be_invariant | pass | 0.5100 | 0.5100 | 0.0000 | nan |
| xenium_breast_golden | sc.pas | depth_loss | must_be_invariant | pass | 0.5100 | 0.5100 | 0.0000 | nan |
| xenium_breast_golden | sc.pas | ambient | must_be_invariant | pass | 0.5100 | 0.5100 | 0.0000 | nan |
| xenium_breast_golden | sc.pas | merge | known_caveat | caveat_observed | 0.5100 | 0.3155 | -1.0000 | nan |
| xenium_breast_golden | sc.pas | infiltration | known_caveat | caveat_observed | 0.5100 | 0.7543 | 1.0000 | 0.2500 |
| xenium_breast_golden | sc.pas | patch_error | known_caveat | caveat_observed | 0.5100 | 0.4715 | -1.0000 | nan |
| xenium_breast_golden | sc.chaos | label_noise | must_detect | pass | 0.0794 | 0.1020 | 1.0000 | 0.1000 |
| xenium_breast_golden | sc.chaos | coord_shuffle | must_detect | pass | 0.0794 | 0.1011 | 1.0000 | 0.2500 |
| xenium_breast_golden | sc.chaos | nuisance_shuffle | must_be_invariant | pass | 0.0794 | 0.0794 | -0.8660 | nan |
| xenium_breast_golden | sc.chaos | depth_loss | must_be_invariant | pass | 0.0794 | 0.0794 | 0.0000 | nan |
| xenium_breast_golden | sc.chaos | ambient | must_be_invariant | pass | 0.0794 | 0.0794 | 0.0000 | nan |
| xenium_breast_golden | sc.chaos | merge | known_caveat | caveat_observed | 0.0794 | 0.0723 | -1.0000 | nan |
| xenium_breast_golden | sc.chaos | infiltration | known_caveat | caveat_observed | 0.0794 | 0.0914 | 1.0000 | 0.2500 |
| xenium_breast_golden | sc.chaos | patch_error | known_caveat | caveat_observed | 0.0794 | 0.0776 | -1.0000 | nan |
| xenium_breast_golden | annotation_quality_index | label_noise | must_detect | pass | 0.7223 | 0.3146 | 1.0000 | 0.1000 |
| xenium_breast_golden | annotation_quality_index | type_swap | must_detect | pass | 0.7223 | 0.1878 | 1.0000 | 1.0000 |
| xenium_breast_golden | annotation_quality_index | ambient | must_detect | pass | 0.7223 | 0.5859 | 1.0000 | 0.0500 |
| xenium_breast_golden | annotation_quality_index | nuisance_shuffle | must_be_invariant | pass | 0.7223 | 0.7223 | 0.0000 | nan |
| xenium_breast_golden | annotation_quality_index | coord_shuffle | must_be_invariant | pass | 0.7223 | 0.7223 | 0.0000 | nan |
| xenium_breast_golden | annotation_quality_index | sibling_confusion | known_caveat | caveat_observed | 0.7223 | 0.7367 | -0.6000 | nan |
| xenium_breast_golden | annotation_quality_index | depth_loss | known_caveat | caveat_observed | 0.7223 | 0.7152 | 0.2000 | nan |
| xenium_breast_golden | calibration_error | depth_loss | must_detect | pass | 0.0596 | 0.1089 | 1.0000 | 0.2500 |
| xenium_breast_golden | calibration_error | nuisance_shuffle | must_be_invariant | pass | 0.0596 | 0.0596 | 0.8660 | nan |
| xenium_breast_golden | calibration_error | coord_shuffle | must_be_invariant | pass | 0.0596 | 0.0596 | 0.0000 | nan |
| xenium_breast_golden | calibration_error | ambient | known_caveat | caveat_observed | 0.0596 | 0.0458 | -0.8000 | nan |
| xenium_breast_golden | risk_coverage_aurc | label_noise | must_detect | pass | 0.0000 | 0.4955 | 1.0000 | 0.1000 |
| xenium_breast_golden | risk_coverage_aurc | sibling_confusion | must_detect | pass | 0.0000 | 0.0104 | 1.0000 | 0.2000 |
| xenium_breast_golden | risk_coverage_aurc | patch_error | must_detect | pass | 0.0000 | 0.0075 | 1.0000 | 0.2000 |
| xenium_breast_golden | risk_coverage_aurc | nuisance_shuffle | must_be_invariant | pass | 0.0000 | 0.0000 | 0.0000 | nan |
| xenium_breast_golden | risk_coverage_aurc | coord_shuffle | must_be_invariant | pass | 0.0000 | 0.0000 | 0.0000 | nan |
| xenium_breast_golden | multiclass_brier_score | depth_loss | must_detect | pass | 0.1093 | 0.1760 | 1.0000 | 0.2500 |
| xenium_breast_golden | multiclass_brier_score | ambient | must_detect | pass | 0.1093 | 0.1442 | 1.0000 | 0.0500 |
| xenium_breast_golden | multiclass_brier_score | nuisance_shuffle | must_be_invariant | pass | 0.1093 | 0.1093 | 0.0000 | nan |
| xenium_breast_golden | multiclass_brier_score | coord_shuffle | must_be_invariant | pass | 0.1093 | 0.1093 | 0.0000 | nan |
| yerly2022_bcc_split | ext.macro_f1 | label_noise | must_detect | pass | 1.0000 | 0.4805 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | ext.macro_f1 | merge | must_detect | pass | 1.0000 | 0.5556 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | ext.macro_f1 | type_swap | must_detect | pass | 1.0000 | 0.5556 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | ext.macro_f1 | sibling_confusion | must_detect | pass | 1.0000 | 0.9149 | 1.0000 | 0.5000 |
| yerly2022_bcc_split | ext.macro_f1 | patch_error | must_detect | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | ext.macro_f1 | nuisance_shuffle | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| yerly2022_bcc_split | ext.macro_f1 | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | ext.macro_f1 | depth_loss | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| yerly2022_bcc_split | ext.macro_f1 | ambient | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| yerly2022_bcc_split | iv.integrated | label_noise | must_detect | pass | 0.8453 | 0.4626 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | iv.integrated | over_split | must_detect | pass | 0.8453 | 0.7845 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | iv.integrated | ambient | must_detect | pass | 0.8453 | 0.8219 | 1.0000 | 0.3000 |
| yerly2022_bcc_split | iv.integrated | nuisance_shuffle | must_be_invariant | pass | 0.8453 | 0.8456 | -0.8660 | nan |
| yerly2022_bcc_split | iv.integrated | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | iv.integrated | infiltration | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | iv.integrated | sibling_confusion | known_caveat | caveat_observed | 0.8453 | 0.8299 | 1.0000 | nan |
| yerly2022_bcc_split | iv.integrated | depth_loss | known_caveat | caveat_observed | 0.8453 | 0.7917 | 1.0000 | 0.2500 |
| yerly2022_bcc_split | fid.mean_auc | label_noise | must_detect | pass | 0.9600 | 0.6972 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | fid.mean_auc | nuisance_shuffle | must_be_invariant | pass | 0.9600 | 0.9600 | 0.0000 | nan |
| yerly2022_bcc_split | fid.mean_auc | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | fid.mean_auc | infiltration | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | fid.mean_auc | over_split | known_caveat | caveat_observed | 0.9600 | 0.9574 | 0.5000 | nan |
| yerly2022_bcc_split | fid.mean_auc | ambient | known_caveat | caveat_observed | 0.9600 | 0.9493 | 1.0000 | nan |
| yerly2022_bcc_split | fid.mean_auc | depth_loss | known_caveat | caveat_observed | 0.9600 | 0.9235 | 1.0000 | 0.7500 |
| yerly2022_bcc_split | pmp | label_noise | must_detect | pass | 0.8179 | 0.4219 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | pmp | ambient | must_detect | pass | 0.8179 | 0.6002 | 1.0000 | 0.0500 |
| yerly2022_bcc_split | pmp | nuisance_shuffle | must_be_invariant | pass | 0.8179 | 0.8179 | 0.0000 | nan |
| yerly2022_bcc_split | pmp | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | pmp | spillover | known_caveat | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | pmp | depth_loss | known_caveat | caveat_observed | 0.8179 | 0.8283 | -1.0000 | nan |
| yerly2022_bcc_split | nmp | label_noise | must_detect | pass | 0.9483 | 0.3750 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | nmp | type_swap | must_detect | pass | 0.9483 | 0.3528 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | nmp | ambient | must_detect | pass | 0.9483 | 0.3370 | 1.0000 | 0.0500 |
| yerly2022_bcc_split | nmp | nuisance_shuffle | must_be_invariant | pass | 0.9483 | 0.9477 | 0.8660 | nan |
| yerly2022_bcc_split | nmp | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | nmp | merge | known_caveat | caveat_observed | 0.9483 | 0.7302 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | rel_pw_ct | label_noise | must_detect | pass | 0.8190 | 0.6986 | 1.0000 | 0.2500 |
| yerly2022_bcc_split | rel_pw_ct | type_swap | must_detect | pass | 0.8190 | 0.4496 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | rel_pw_ct | depth_loss | must_detect | pass | 0.8190 | 0.7764 | 1.0000 | 0.5000 |
| yerly2022_bcc_split | rel_pw_ct | ambient | must_detect | pass | 0.8190 | 0.5569 | 1.0000 | 0.1500 |
| yerly2022_bcc_split | rel_pw_ct | nuisance_shuffle | must_be_invariant | pass | 0.8190 | 0.8190 | 0.0000 | nan |
| yerly2022_bcc_split | rel_pw_ct | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | rel_pw_ct | sibling_confusion | known_caveat | caveat_observed | 0.8190 | 0.7958 | 1.0000 | 0.8000 |
| yerly2022_bcc_split | annotation_quality_index | label_noise | must_detect | pass | 0.8921 | 0.3463 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | annotation_quality_index | type_swap | must_detect | pass | 0.8921 | 0.4297 | 1.0000 | 1.0000 |
| yerly2022_bcc_split | annotation_quality_index | ambient | must_detect | pass | 0.8921 | 0.6781 | 1.0000 | 0.0500 |
| yerly2022_bcc_split | annotation_quality_index | nuisance_shuffle | must_be_invariant | pass | 0.8921 | 0.8922 | -0.8660 | nan |
| yerly2022_bcc_split | annotation_quality_index | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | annotation_quality_index | sibling_confusion | known_caveat | caveat_observed | 0.8921 | 0.9008 | -0.2000 | nan |
| yerly2022_bcc_split | annotation_quality_index | depth_loss | known_caveat | caveat_observed | 0.8921 | 0.8585 | 1.0000 | 0.7500 |
| yerly2022_bcc_split | calibration_error | depth_loss | must_detect | pass | 0.0646 | 0.1058 | 1.0000 | 0.2500 |
| yerly2022_bcc_split | calibration_error | nuisance_shuffle | must_be_invariant | pass | 0.0646 | 0.0646 | 0.8660 | nan |
| yerly2022_bcc_split | calibration_error | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | calibration_error | ambient | known_caveat | caveat_observed | 0.0646 | 0.0907 | 1.0000 | 0.0500 |
| yerly2022_bcc_split | risk_coverage_aurc | label_noise | must_detect | pass | 0.0000 | 0.4832 | 1.0000 | 0.1000 |
| yerly2022_bcc_split | risk_coverage_aurc | sibling_confusion | must_detect | pass | 0.0000 | 0.0146 | 1.0000 | 0.2000 |
| yerly2022_bcc_split | risk_coverage_aurc | patch_error | must_detect | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | risk_coverage_aurc | nuisance_shuffle | must_be_invariant | pass | 0.0000 | 0.0000 | 0.0000 | nan |
| yerly2022_bcc_split | risk_coverage_aurc | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| yerly2022_bcc_split | multiclass_brier_score | depth_loss | must_detect | pass | 0.1113 | 0.1530 | 1.0000 | 0.2500 |
| yerly2022_bcc_split | multiclass_brier_score | ambient | must_detect | pass | 0.1113 | 0.1490 | 1.0000 | 0.0500 |
| yerly2022_bcc_split | multiclass_brier_score | nuisance_shuffle | must_be_invariant | pass | 0.1113 | 0.1113 | 0.8660 | nan |
| yerly2022_bcc_split | multiclass_brier_score | coord_shuffle | must_be_invariant | skipped | nan | nan | nan | nan |
| merfish_bregma4_allen_proxy | ext.macro_f1 | label_noise | must_detect | pass | 1.0000 | 0.4087 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | ext.macro_f1 | merge | must_detect | pass | 1.0000 | 0.5556 | 1.0000 | 1.0000 |
| merfish_bregma4_allen_proxy | ext.macro_f1 | type_swap | must_detect | pass | 1.0000 | 0.5556 | 1.0000 | 1.0000 |
| merfish_bregma4_allen_proxy | ext.macro_f1 | sibling_confusion | must_detect | pass | 1.0000 | 0.8475 | 1.0000 | 0.2000 |
| merfish_bregma4_allen_proxy | ext.macro_f1 | patch_error | must_detect | pass | 1.0000 | 0.9404 | 1.0000 | 0.4000 |
| merfish_bregma4_allen_proxy | ext.macro_f1 | nuisance_shuffle | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | ext.macro_f1 | coord_shuffle | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | ext.macro_f1 | depth_loss | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | ext.macro_f1 | ambient | must_be_invariant | pass | 1.0000 | 1.0000 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | resid_moran.explained | label_noise | must_detect | pass | 0.4994 | 0.1194 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | resid_moran.explained | merge | must_detect | pass | 0.4994 | 0.4161 | 1.0000 | 1.0000 |
| merfish_bregma4_allen_proxy | resid_moran.explained | nuisance_shuffle | must_be_invariant | pass | 0.4994 | 0.5013 | -0.8660 | nan |
| merfish_bregma4_allen_proxy | resid_moran.explained | infiltration | known_caveat | caveat_observed | 0.4994 | nan | -1.0000 | nan |
| merfish_bregma4_allen_proxy | resid_moran.explained | coord_shuffle | known_caveat | caveat_observed | 0.4994 | nan | 0.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | resid_moran.residual | label_noise | must_detect | pass | 0.0467 | 0.0822 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | resid_moran.residual | merge | must_detect | pass | 0.0467 | 0.0545 | 1.0000 | 1.0000 |
| merfish_bregma4_allen_proxy | resid_moran.residual | spillover | must_detect | pass | 0.0467 | 0.5435 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | resid_moran.residual | nuisance_shuffle | must_be_invariant | pass | 0.0467 | 0.0467 | -0.8660 | nan |
| merfish_bregma4_allen_proxy | resid_moran.residual | infiltration | must_not_degrade | pass | 0.0467 | 0.0261 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | resid_moran.residual | coord_shuffle | known_caveat | caveat_observed | 0.0467 | 0.0003 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | spatial_org.corr | coord_shuffle | must_detect | pass | 0.8316 | -0.0628 | 1.0000 | 0.5000 |
| merfish_bregma4_allen_proxy | spatial_org.corr | nuisance_shuffle | must_be_invariant | pass | 0.8316 | 0.8316 | -0.8660 | nan |
| merfish_bregma4_allen_proxy | spatial_org.corr | depth_loss | must_be_invariant | pass | 0.8316 | 0.8316 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | spatial_org.corr | ambient | must_be_invariant | pass | 0.8316 | 0.8316 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | spatial_org.corr | merge | known_caveat | caveat_observed | 0.8316 | 0.8384 | -0.5000 | nan |
| merfish_bregma4_allen_proxy | spatial_org.offdiag | coord_shuffle | must_detect | pass | 0.5945 | -0.0721 | 1.0000 | 0.5000 |
| merfish_bregma4_allen_proxy | spatial_org.offdiag | label_noise | must_detect | pass | 0.5945 | 0.5350 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | spatial_org.offdiag | nuisance_shuffle | must_be_invariant | pass | 0.5945 | 0.5945 | -0.8660 | nan |
| merfish_bregma4_allen_proxy | spatial_org.offdiag | depth_loss | must_be_invariant | pass | 0.5945 | 0.5945 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | spatial_org.offdiag | ambient | must_be_invariant | pass | 0.5945 | 0.5945 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | spatial_org.offdiag | merge | known_caveat | caveat_observed | 0.5945 | 0.6878 | -0.5000 | nan |
| merfish_bregma4_allen_proxy | sc.mean_coherence | label_noise | must_detect | pass | 0.3777 | 0.1639 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | sc.mean_coherence | coord_shuffle | must_detect | pass | 0.3777 | 0.2193 | 1.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | sc.mean_coherence | nuisance_shuffle | must_be_invariant | pass | 0.3777 | 0.3778 | -0.8660 | nan |
| merfish_bregma4_allen_proxy | sc.mean_coherence | depth_loss | must_be_invariant | pass | 0.3777 | 0.3777 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | sc.mean_coherence | ambient | must_be_invariant | pass | 0.3777 | 0.3777 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | sc.mean_coherence | merge | known_caveat | caveat_observed | 0.3777 | 0.5351 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | sc.mean_coherence | infiltration | known_caveat | caveat_observed | 0.3777 | 0.2926 | 1.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | sc.mean_coherence | patch_error | known_caveat | caveat_observed | 0.3777 | 0.4344 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | sc.pas | label_noise | must_detect | pass | 0.6015 | 0.9431 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | sc.pas | coord_shuffle | must_detect | pass | 0.6015 | 0.8766 | 1.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | sc.pas | nuisance_shuffle | must_be_invariant | pass | 0.6015 | 0.6013 | -0.8660 | nan |
| merfish_bregma4_allen_proxy | sc.pas | depth_loss | must_be_invariant | pass | 0.6015 | 0.6015 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | sc.pas | ambient | must_be_invariant | pass | 0.6015 | 0.6015 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | sc.pas | merge | known_caveat | caveat_observed | 0.6015 | 0.3644 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | sc.pas | infiltration | known_caveat | caveat_observed | 0.6015 | 0.7461 | 1.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | sc.pas | patch_error | known_caveat | caveat_observed | 0.6015 | 0.5066 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | sc.chaos | label_noise | must_detect | pass | 0.0562 | 0.0720 | 1.0000 | 0.1000 |
| merfish_bregma4_allen_proxy | sc.chaos | coord_shuffle | must_detect | pass | 0.0562 | 0.0673 | 1.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | sc.chaos | nuisance_shuffle | must_be_invariant | pass | 0.0562 | 0.0562 | 0.8660 | nan |
| merfish_bregma4_allen_proxy | sc.chaos | depth_loss | must_be_invariant | pass | 0.0562 | 0.0562 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | sc.chaos | ambient | must_be_invariant | pass | 0.0562 | 0.0562 | 0.0000 | nan |
| merfish_bregma4_allen_proxy | sc.chaos | merge | known_caveat | caveat_observed | 0.0562 | 0.0479 | -1.0000 | nan |
| merfish_bregma4_allen_proxy | sc.chaos | infiltration | known_caveat | caveat_observed | 0.0562 | 0.0616 | 1.0000 | 0.2500 |
| merfish_bregma4_allen_proxy | sc.chaos | patch_error | known_caveat | caveat_observed | 0.0562 | 0.0529 | -1.0000 | nan |
