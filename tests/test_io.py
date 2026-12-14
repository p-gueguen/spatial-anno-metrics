"""Tests for io.py - SpatialData input."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

anndata = pytest.importorskip("anndata")


def test_from_spatialdata_returns_the_table_itself():
    spatialdata = pytest.importorskip("spatialdata")
    from spatialdata.models import TableModel

    from spatial_anno_metrics import io

    t = anndata.AnnData(X=np.ones((3, 2), dtype="float32"), obs=pd.DataFrame(index=["a", "b", "c"]))
    t.obsm["spatial"] = np.zeros((3, 2))
    sdata = spatialdata.SpatialData(tables={"cells": TableModel.parse(t)})
    a = io.from_spatialdata(sdata, table_key="cells")
    assert a is sdata.tables["cells"]                  # obs columns the metrics write land in the SpatialData
    with pytest.raises(KeyError, match="'table'.*cells"):
        io.from_spatialdata(sdata)                     # default key absent: name what is there


def test_segtraq_covariates_passthrough_and_summary():
    from spatial_anno_metrics import io

    t = anndata.AnnData(X=np.ones((4, 2), dtype="float32"), obs=pd.DataFrame(index=["a", "b", "c", "d"]))
    assert io.segtraq_covariates(t)["status"] == "skipped"
    t.obs["border_admixture_score"] = [0.1, 0.2, 0.3, np.nan]
    t.obs["similarity_top_bottom"] = [0.9, 0.8, 0.7, 0.6]
    out = io.segtraq_covariates(t)
    assert out["status"] == "ok" and out["columns"] == ["border_admixture_score", "similarity_top_bottom"]
    assert out["summary"]["border_admixture_score"]["mean"] == pytest.approx(0.2)
    assert out["summary"]["border_admixture_score"]["n_defined"] == 3
    assert out["summary"]["similarity_top_bottom"]["median"] == pytest.approx(0.75)

    t.obs["rctd_contamination"] = [np.nan, np.nan, np.nan, np.nan]
    out_nan = io.segtraq_covariates(t)
    assert out_nan["summary"]["rctd_contamination"]["n_defined"] == 0
    assert np.isnan(out_nan["summary"]["rctd_contamination"]["mean"])
    assert np.isnan(out_nan["summary"]["rctd_contamination"]["median"])

    spatialdata = pytest.importorskip("spatialdata")
    from spatialdata.models import TableModel

    sdata = spatialdata.SpatialData(tables={"cells": TableModel.parse(t)})
    out_sd = io.segtraq_covariates(sdata, table_key="cells")
    assert out_sd["status"] == "ok" and "border_admixture_score" in out_sd["columns"]


def test_segtraq_covariates_v009_columns_and_docstring():
    from spatial_anno_metrics import io

    expected_19 = (
        "border_admixture_score",
        "border_admixture_p_value",
        "similarity_nucleus_cell",
        "similarity_nucleus_cytoplasm",
        "similarity_top_bottom",
        "similarity_top_bottom_p_value",
        "heterotypic_overlap_area",
        "heterotypic_overlap_fraction",
        "vertical_signal_integrity",
        "rctd_contamination",
        "similarity_nucleus_cell_p_value",
        "similarity_nucleus_cytoplasm_p_value",
        "centroid_offset_cell_norm_all_genes",
        "distance_to_cell_membrane_norm_all_genes",
        "skew_dist_to_cell_membrane_all_genes",
        "perc_outside_cell_all_genes",
        "perc_nucleus_all_genes",
        "perc_cytoplasm_all_genes",
        "marker_balanced_accuracy",
    )
    assert io.SEGTRAQ_OBS_COLUMNS == expected_19

    obs_data = {col: [float(i + 1), float(i + 2), float(i + 3)] for i, col in enumerate(expected_19)}
    obs_data["unrelated_obs_col"] = [999.0, 999.0, 999.0]
    t = anndata.AnnData(
        X=np.ones((3, 2), dtype="float32"),
        obs=pd.DataFrame(obs_data, index=["c0", "c1", "c2"]),
    )
    out = io.segtraq_covariates(t)
    assert out["status"] == "ok"
    assert out["columns"] == list(expected_19)
    assert "unrelated_obs_col" not in out["columns"]
    for i, col in enumerate(expected_19):
        assert out["summary"][col]["n_defined"] == 3
        assert out["summary"][col]["mean"] == pytest.approx(float(i + 2))
        assert out["summary"][col]["median"] == pytest.approx(float(i + 2))

    doc = io.segtraq_covariates.__doc__ or ""
    assert "Lazic et al. 2026" in doc
    assert "Lazarenko" not in doc
    assert "observed_x" in doc and "observed_y" in doc and "[0, 1]" in doc
