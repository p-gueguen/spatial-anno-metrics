# SpatialAnnoMetrics Agent Guide

Public Python library for reference-based and reference-free spatial cell-type annotation evaluation metrics (`spatial-anno-metrics`).

## Repository Hygiene
- Public open-source repository: commit only public library code, tests, docs, and synthetic/public augmentation benchmarks. Never commit proprietary code, unpublished private datasets, or machine-local absolute paths.
- Check `git worktree list` and `git status` before editing; undo local commits with `git reset --soft HEAD~1` rather than destructive resets, and keep pre-commit checks enabled.

## Verification and Contracts
- Run tests and lint from an environment with `.[dev]` installed (setup: `CONTRIBUTING.md`): `pytest -q` and `ruff check src tests benchmarks`. In a worktree, prefix `PYTHONPATH=$PWD/src` so a non-editable install does not shadow the tree under test.
- Keep augmentation contract caveats explicitly documented (`contract_type`, `detail` / `role`, `notes`) in `benchmarks/augmentation/results/contract_report.csv`.
- Preserve assertion coverage in contract and metric regression tests.
- Prose standard: use ASCII hyphens (`-`), no Unicode em-dashes.
