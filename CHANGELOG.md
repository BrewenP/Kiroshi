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
