# Changelog

All notable changes to this project are listed here. Versions follow the work packages: `v0.1` after WP2, `v-frozen` before the final training runs, `v1.0` at publication.

## Unreleased

### Added

- Repository skeleton, `uv` project with `core`, `gen`, `baselines`, `demo` and `dev` extras.
- Quality tooling: ruff, pyright, pytest with coverage, pre-commit with gitleaks, GitHub Actions CI.
- MVTec AD and DTD download with SHA-256 verification.
- Deterministic splits with the sealed test guard.
- Typed Hydra configs, MLflow tracking, step manifests, Kaggle launcher and dummy experiment.
- Common evaluation geometry for anomaly maps and masks.
- Metrics: image and pixel AUROC, pixel AP, AUPRO checked against anomalib, operating point, bootstrap intervals and paired differences.
- Common score format, `score.py` and `evaluate.py`.
- PatchCore (extractor, coreset, model) and `train.py experiment=part1`.
- PatchCore of anomalib on the same images, as a check of ours.
- Part 1 results on the 15 categories, in `results/part1.md`.

### Changed

- Images are no longer center-cropped to 224x224: the crop removed 13 % of the defect pixels of one `screw` defect type.
- `evaluate.py` measures the categories without a sealed test on their whole official test, and only the categories asked for.
