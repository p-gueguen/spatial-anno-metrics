"""Regression tests for 2026-12-27 integration QC audit fixes (INT-NEW-12) in spatial-anno-metrics."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def _load_run_contracts():
    p = REPO / "benchmarks" / "augmentation" / "run_contracts.py"
    spec = importlib.util.spec_from_file_location("run_contracts_test", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_classify_invariance_rows_separates_structural_and_nontrivial():
    rc = _load_run_contracts()
    df = pd.DataFrame([
        {"role": "must_be_invariant", "verdict": "pass", "v0": 0.5, "v_end": 0.5},
        {"role": "must_be_invariant", "verdict": "pass", "v0": 0.5, "v_end": 0.501},
        {"role": "known_caveat", "verdict": "caveat_observed", "v0": 0.2, "v_end": 0.2},
        {"role": "known_caveat", "verdict": "skipped", "v0": 0.2, "v_end": np.nan},
        {"role": "must_detect", "verdict": "pass", "v0": 0.9, "v_end": 0.1},
    ])
    out = rc.classify_invariance_rows(df)
    assert list(out["invariance_kind"]) == [
        "structural_exact_eq",
        "nontrivial_check",
        "structural_exact_eq",
        "nan_v_end",
        "directional",
    ]
