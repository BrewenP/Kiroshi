# Kiroshi technical documentation

How the project works, for anyone reading or extending the code. The README presents the project and its results; this file explains the internals. Each work package updates its sections before it is considered done.

## 1. Overview

Kiroshi asks an industrial inspection question: when defective parts are too rare to train a model, is it better to detect anomalies without ever seeing a defect, or to generate realistic synthetic defects and train a supervised detector on them?

- Part 1: unsupervised detection with PatchCore, reimplemented from scratch and checked against anomalib.
- Part 2: two defect generators (procedural, DRAEM style; diffusion, DefectFill style), each used to train a supervised U-Net.
- Final experiment: five approaches (M1 to M5) compared on a sealed test set of real defects from MVTec AD (`metal_nut`, `screw`), three seeds, bootstrap confidence intervals and paired comparisons.

The project has two separate pipelines:

- The code pipeline (CI): `pre-commit` on every commit, GitHub Actions on every push. It runs ruff, pyright, pytest with coverage and gitleaks, on CPU, with 64x64 fake images generated on the fly. It never needs MVTec AD.
- The experiment pipeline: steps launched by hand on the real data, each one a script driven by a Hydra command, tracked in MLflow.

```
download_data -> make_splits -> make_foreground -> train (part1, lora, m2..m5)
                                                -> generate -> score (val, pool) -> [seal opened] score (test) -> evaluate
```

## 2. Installation

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra core --extra dev    # development
uv run pre-commit install           # hooks: ruff, gitleaks, line endings, large files
make check                          # lint, type check, tests
```

Dependencies are split into extras, all resolved in a single `uv.lock`:

| Extra | Content | Used by |
| --- | --- | --- |
| `core` | torch, torchvision, timm, segmentation-models-pytorch, albumentations, torchmetrics, mlflow-skinny, scikit-image | every experiment |
| `gen` | diffusers, peft, accelerate, transformers, lpips | diffusion generator |
| `baselines` | anomalib 2.9.0 | anomalib baselines |
| `demo` | gradio, torch, segmentation-models-pytorch | Gradio demo |
| `dev` | ruff, pyright, pytest, pytest-cov, pre-commit, scikit-learn | development and CI |

Environment variables are read from a `.env` file at the repository root (ignored by Git; `.env.example` lists the names):

| Variable | Role |
| --- | --- |
| `MVTEC_ROOT`, `DTD_ROOT` | Dataset locations; default to `data/raw/mvtec_ad` and `data/raw/dtd`. Leave them unset rather than empty: an empty value points to the repository root |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | DagsHub MLflow server and credentials |
| `HF_TOKEN` | Hugging Face Hub token (LoRA weights) |
| `KIROSHI_UNSEAL_TEST` | Set to `1` only for the final evaluation (section 3) |
| `KIROSHI_SPLITS_DIR` | Optional override of the `splits/` folder |
| `KIROSHI_GIT_SHA` | Optional override of the commit hash logged to MLflow, when `git` is not available |

On Kaggle, the three `MLFLOW_*` values are stored as Kaggle secrets and loaded by `notebooks/kaggle_launcher.ipynb`. The launcher clones the repository at a given commit, runs `uv sync --locked --extra core`, prints the GPU, driver and CUDA status, then runs one Hydra command. Settings: accelerator GPU T4 x2, internet on.

## 3. Data

### Source and verification

MVTec AD (CC BY-NC-SA 4.0) and DTD (research only). `scripts/download_data.py`:

1. Skips the download if every category folder already exists under `MVTEC_ROOT`. Otherwise it downloads the archive to `data/archives/`, or uses an archive already placed there by hand under its original name (`mvtec_anomaly_detection.tar.xz`), checks its SHA-256 and extracts it.
2. Verifies the tree: every category present, one ground-truth mask per defective image, and for `metal_nut` and `screw` the counts of the spec (220 and 320 training images, 115 and 160 test images, 93 and 119 defective, exact defect type lists).
3. Writes `SHA256SUMS` at the dataset root, so a copy (for example a Kaggle Dataset) can be checked with `kiroshi.data.download.verify_tree_checksums`.
4. Writes the counts per category, split and defect type to `data/README.md`.
5. Does the same download and checksum for DTD.

On 2026-12-21 the MVTec server refused downloads from Python (HTTP 403). Download the archive in a browser from the URL in `kiroshi.data.download.MVTEC_ARCHIVE` and place it in `data/archives/` under its original name; the script then verifies it and goes on.

The archive URLs and hashes are those of anomalib 2.9.0.

### Splits

`scripts/make_splits.py` writes `splits/<category>.csv` with `kiroshi.data.splits.make_splits`, for every category of the `data` config (all 15 by default). The files are versioned.

Per category:

1. Files are listed in alphabetical order.
2. `train/good`: `round(0.1 * n)` images go to `val`, drawn with `numpy.random.default_rng(42)`; the rest is `train`.
3. `test/good`: all `test`.
4. Each defect type with `n` images: permutation with `default_rng(42 + crc32(defect_type))`, the first `floor(n / 3)` go to `pool`, the rest to `test`. `zlib.crc32` is used because Python's `hash()` is salted per process.

CSV schema, one row per image:

| Column | Type | Values |
| --- | --- | --- |
| `image_path` | str | path relative to `MVTEC_ROOT`, with `/` separators |
| `mask_path` | str or empty | ground-truth mask, empty for good images |
| `category` | str | `metal_nut`, `screw`, ... |
| `label` | int | 0 good, 1 defective |
| `defect_type` | str | `good` or the defect type |
| `split` | str | `train`, `val`, `pool`, `test` |
| `generatable` | bool | `False` for good images and for `metal_nut/flip` (a global anomaly that inpainting cannot produce) |

Tests check: empty intersection between `pool` and `test`, counts, one third of each defect type in `pool`, byte-identical output across calls, `flip` not generatable, missing masks rejected.

### Sealed test

The `test` rows of `metal_nut` and `screw` are sealed until WP7. `kiroshi.data.mvtec.load_split(category, splits)` raises `SealedTestError` when `test` is requested for a core category and `KIROSHI_UNSEAL_TEST` is not exactly `1`. Tuning uses `train`, `val` and `pool` only. The other 13 categories are used for part 1 only and are not sealed. Every MLflow run carries a `test_unsealed` tag.

### Dataset and preprocessing

`MVTecDataset(split_df, root, image_size, crop_size, transform=None, return_mask=True)` returns `{"image", "mask", "label", "defect_type", "path"}`. Images are resized to `image_size` (bilinear, antialiased), center-cropped to `crop_size` when it is set, and normalized with ImageNet statistics. Masks follow the same geometry with nearest-neighbour resizing (`NEAREST_EXACT`) and are binarized at 0.5; good images get an empty mask. `transform`, if given, receives and returns `(image, mask)` tensors.

## 4. Modules

Package `kiroshi`, under `src/kiroshi/`. Scripts in `scripts/` only parse the Hydra config and call these functions.

| Module | Role | Main entries |
| --- | --- | --- |
| `cli` | Shared setup of every script: loads `.env` and registers the config schemas before `@hydra.main` runs. | `prepare`, `CONFIG_PATH`, `CONFIG_NAME` |
| `config` | Dataclass schemas of every config group, registered in Hydra's `ConfigStore`. | `KiroshiConfig`, `PathsConfig`, `DataConfig`, `ModelConfig`, `ExperimentConfig`, `TrackingConfig`, `register_configs`, `data_fraction` |
| `data.categories` | The 15 MVTec AD categories, the two core ones, the non-generatable defect types and the expected counts. | `ALL_CATEGORIES`, `CORE_CATEGORIES`, `NON_GENERATABLE_DEFECTS`, `EXPECTED_COUNTS` |
| `data.download` | Archive download, SHA-256 check, extraction, tree verification and per-file checksums (section 3). | `fetch_archive`, `extract_archive`, `verify_mvtec`, `write_tree_checksums`, `verify_tree_checksums`, `counts_markdown`, `DataIntegrityError` |
| `data.splits` | Deterministic split of a category into `train`, `val`, `pool`, `test`, and CSV input/output. | `make_splits`, `write_splits`, `read_splits`, `stable_hash` |
| `data.mvtec` | Loading a split with the sealed test guard, and the PyTorch dataset. | `load_split`, `MVTecDataset`, `SealedTestError` |
| `data.transforms` | Image and mask to tensor: resize, center crop, ImageNet normalization, mask binarization. | `image_to_tensor`, `mask_to_tensor`, `empty_mask` |
| `metrics.geometry` | Brings anomaly maps and masks `[N, H, W]` to the common evaluation geometry: 256x256 (bilinear for maps, nearest for masks), then a 224x224 center crop. 224x224 arrays are treated as already cropped and left as they are. `crop=False` keeps 256x256 and rejects 224x224 arrays. Masks come out boolean. | `to_eval_geometry`, `EVAL_SIZE`, `EVAL_CROP` |
| `pipeline` | Step manifests, input fingerprints, skip and resume logic (section 6). | `fingerprint`, `write_manifest`, `should_skip_step`, `pending` |
| `tracking` | MLflow run with the project tags, resolved config and duration (section 6). | `mlflow_run`, `run_tags`, `run_name`, `git_sha` |
| `experiments.dummy` | WP0 check: a seeded random 64x64 batch and the CUDA status, logged to MLflow with a manifest. | `run_dummy`, `dummy_metrics` |
| `utils.io` | Chunked SHA-256 of a file, JSON read and write. | `sha256_file`, `read_json`, `write_json` |
| `utils.seed` | Seeds Python, NumPy and PyTorch, optionally with deterministic kernels. | `seed_everything` |

Each module has its test file in `tests/` (`test_<module>.py`). `tests/fake_mvtec.py` builds a small MVTec-shaped tree of 64x64 images in a temporary folder, so no test needs the real dataset.

## 5. Configs and commands

All entry points are Hydra applications using `configs/config.yaml`. Every config group is backed by a dataclass schema in `src/kiroshi/config.py`, registered in Hydra's `ConfigStore`: an unknown key or a wrong type stops the launch before any computation.

| Group | Options | Schema |
| --- | --- | --- |
| `paths` | `local`, `kaggle` | `PathsConfig` |
| `data` | `metal_nut`, `screw`, `mvtec_all` | `DataConfig` |
| `model` | `dummy` | `ModelConfig` |
| `experiment` | `dummy` | `ExperimentConfig` |
| `tracking` | `dagshub`, `offline` | `TrackingConfig` |

Top-level keys: `seed` (default 0) and `debug`. `debug=true` restricts a step to 1 % of its data (`kiroshi.config.data_fraction`); every long job is preceded by such a pass. Hydra writes each run's resolved config and log to `outputs/runs/<experiment>/<timestamp>/`. Logging goes through Python's `logging`, configured by Hydra; scripts do not use `print`.

| Step | Command | Make target |
| --- | --- | --- |
| Data | `uv run python scripts/download_data.py paths=local` | `make data` |
| Splits | `uv run python scripts/make_splits.py paths=local` | `make splits` |
| Dummy run | `uv run python scripts/train.py experiment=dummy data=screw` | `make dummy` |

Quality targets: `make lint`, `make format`, `make typecheck`, `make test`, `make check`.

## 6. Tracking and artifacts

`kiroshi.tracking.mlflow_run(cfg, experiment, run_name)` opens an MLflow run on the server given by `MLFLOW_TRACKING_URI` (DagsHub), and:

- sets the tags `git_sha`, `git_dirty`, `method`, `category`, `seed`, `wp`, `test_unsealed`, `debug`;
- logs the resolved Hydra config as `config.yaml`;
- logs `duration_seconds` when the run ends, to follow the Kaggle GPU quota.

With `tracking=dagshub` (the default) and no `MLFLOW_TRACKING_URI`, `mlflow_run` raises `TrackingConfigError` before anything is logged. Use `tracking=offline` to run without MLflow.

Naming: experiments `kiroshi-part1`, `kiroshi-lora`, `kiroshi-generation`, `kiroshi-final` (and `kiroshi-dummy` for the WP0 check); run names `{method}_{category}_s{seed}`, built by `kiroshi.tracking.run_name`.

Manifests (`kiroshi.pipeline`): each step output folder holds a `_manifest.json` with the resolved config, the commit hash and a fingerprint of the inputs. `should_skip_step` skips a step whose manifest matches the current config and inputs; the commit hash is recorded but not compared, so a documentation commit does not invalidate results. `fingerprint(paths)` hashes paths and sizes by default, or file contents with `content=True`. `pending(outputs)` lists the files a resumed step still has to write.

| Artifact | Location |
| --- | --- |
| Splits | `splits/<category>.csv`, in Git |
| MVTec AD, DTD | `data/raw/`, then private Kaggle Datasets |
| Run configs and logs | `outputs/runs/`, and MLflow artifacts |
| Models, scores, figures | MLflow artifacts (DagsHub) |

## 7. Decisions

| Date | Decision | Reason | Source |
| --- | --- | --- | --- |
| 2026-12-11 | No conflict declared between the `baselines` and `gen` extras. | The first `uv lock` resolves anomalib 2.9.0, diffusers 0.43.0 and torch 2.15.0 together. | `uv.lock` |
| 2026-12-11 | Target Kaggle GPU: 2x T4. torch 2.15.0 from PyPI, built for CUDA 13.2. | P100 (Pascal) is no longer supported by PyTorch wheels from CUDA 12.8 on; T4 (Turing) is. The launcher prints the driver version and `torch.cuda.is_available()` to confirm the driver accepts CUDA 13 wheels. | Spec section 12; PyPI metadata of torch 2.15.0 |
| 2026-12-11 | pyright in basic mode on `src/` and `scripts/`, in CI. Tests are not type-checked. | Catches interface errors early; pandas stubs make test assertions noisy. | Spec section 12 |
| 2026-12-11 | Logging through `logging`, configured by Hydra; no `print`. | Logs land in each run folder with the config. | Spec section 12 |
| 2026-12-11 | Each MLflow run logs `duration_seconds`. | Follow the weekly Kaggle GPU quota. | Spec section 12 |
| 2026-12-11 | Versions `v0.1` after WP2, `v-frozen` before WP6, `v1.0` at publication, with `CHANGELOG.md`. | Ties results to code states. | Spec section 12 |
| 2026-12-11 | Debug passes use `debug=true` instead of `+debug=true`. | `debug` is a field of the typed root schema, so Hydra rejects the `+` (append) form. | Hydra override grammar |
| 2026-12-11 | `mlflow-skinny` instead of the full `mlflow` package. | Only the tracking client is needed; the server is DagsHub. | MLflow packaging |
| 2026-12-11 | MVTec AD and DTD archive URLs and SHA-256 taken from anomalib 2.9.0. | Same source as the anomalib baselines; no hand-copied values. | anomalib 2.9.0 `data/datamodules/image/mvtecad.py`, `models/image/draem/lightning_model.py` |
| 2026-12-11 | Exact counts are checked for `metal_nut` and `screw` only; other categories are checked for structure and masks. | The spec fixes counts for the two core categories only. | Spec section 3.2 |
| 2026-12-11 | Manifests compare config and inputs, not the commit hash. | A commit that does not change a step should not force a rerun. | Spec section 8.4 |
| 2026-12-11 | The CI does not build a demo image yet. | `demo/` is written in WP8; the Docker build is added then. | Spec section 9 |
| 2026-12-21 | MVTec AD archive downloaded in a browser and placed in `data/archives/`. | The server answers HTTP 403 to Python's `urllib`; the script accepts an archive already present and still checks its SHA-256 (identical). DTD downloads normally. | `scripts/download_data.py` run on 2026-12-21 |
| 2026-12-22 | Masks are resized with `NEAREST_EXACT` instead of `NEAREST`. | `NEAREST` reads the corner of each target pixel instead of its center: a centered square in a 700x700 mask (the size of `metal_nut` images) ended up half a pixel off at 256x256, out of line with the image. | `tests/test_transforms.py`; PyTorch `interpolate` documentation |
| 2026-12-22 | Any 224x224 array given to `to_eval_geometry` is read as already cropped. | The size is the only information available at that point. A model that outputs 224x224 maps of the whole image must resize them to 256x256 first. | Spec section 5.1 |

## 8. Hypotheses
