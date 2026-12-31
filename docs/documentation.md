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
| `baselines` | anomalib 2.9.0 | check of our PatchCore against anomalib |
| `demo` | gradio, torch, segmentation-models-pytorch | Gradio demo |
| `dev` | ruff, pyright, pytest, pytest-cov, pre-commit, scikit-learn | development and CI |

Environment variables are read from a `.env` file at the repository root (ignored by Git; `.env.example` lists the names):

| Variable | Role |
| --- | --- |
| `MVTEC_ROOT`, `DTD_ROOT` | Dataset locations; default to `data/raw/mvtec_ad` and `data/raw/dtd`. Leave them unset rather than empty: an empty value points to the repository root |
| `HF_TOKEN` | Hugging Face token with write access to the private repository `kiroshi-results` (later also the LoRA weights) |
| `KIROSHI_UNSEAL_TEST` | Set to `1` only for the final evaluation (section 3) |
| `KIROSHI_SPLITS_DIR` | Optional override of the `splits/` folder |
| `KIROSHI_GIT_SHA` | Optional override of the commit hash logged to MLflow, when `git` is not available |

On Kaggle, `notebooks/kaggle_launcher.ipynb` finds the folder of the attached MVTec AD Dataset and sets `MVTEC_ROOT`, clones the repository at a given commit into `/kaggle/temp`, runs `uv sync --locked --extra core --extra baselines`, prints the GPU, driver and CUDA status, then runs one Hydra command. The last cell packs the results and the MLflow runs, without the models, into `/kaggle/working/results.tar.gz`. If the Kaggle secret `HF_TOKEN` exists, it also sends everything to Hugging Face (section 6). Settings: accelerator GPU T4 x2, internet on.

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

`MVTecDataset(split_df, root, image_size, crop_size, transform=None, return_mask=True)` returns `{"image", "mask", "label", "defect_type", "path"}`. Images are resized to `image_size` (bilinear, antialiased), center-cropped to `crop_size` when it is set (off by default, see section 7), and normalized with ImageNet statistics. Masks follow the same geometry with nearest-neighbour resizing (`NEAREST_EXACT`) and are binarized at 0.5; good images get an empty mask. `transform`, if given, receives and returns `(image, mask)` tensors.

## 4. Modules

Package `kiroshi`, under `src/kiroshi/`. Scripts in `scripts/` only parse the Hydra config and call these functions.

| Module | Role | Main entries |
| --- | --- | --- |
| `cli` | Shared setup of every script: loads `.env` and registers the config schemas before `@hydra.main` runs. | `prepare`, `CONFIG_PATH`, `CONFIG_NAME` |
| `config` | Dataclass schemas of every config group, registered in Hydra's `ConfigStore`. | `KiroshiConfig`, `PathsConfig`, `DataConfig`, `ModelConfig`, `PatchCoreConfig`, `ExperimentConfig`, `TrackingConfig`, `register_configs`, `data_fraction`, `category_config` |
| `data.categories` | The 15 MVTec AD categories, the two core ones, the non-generatable defect types and the expected counts. | `ALL_CATEGORIES`, `CORE_CATEGORIES`, `NON_GENERATABLE_DEFECTS`, `EXPECTED_COUNTS` |
| `data.download` | Archive download, SHA-256 check, extraction, tree verification and per-file checksums (section 3). | `fetch_archive`, `extract_archive`, `verify_mvtec`, `write_tree_checksums`, `verify_tree_checksums`, `counts_markdown`, `DataIntegrityError` |
| `data.splits` | Deterministic split of a category into `train`, `val`, `pool`, `test`, and CSV input/output. | `make_splits`, `write_splits`, `read_splits`, `stable_hash` |
| `data.mvtec` | Loading a split with the sealed test guard, and the PyTorch dataset. | `load_split`, `take_fraction`, `MVTecDataset`, `SealedTestError` |
| `data.transforms` | Image and mask to tensor: resize, center crop, ImageNet normalization, mask binarization. | `image_to_tensor`, `mask_to_tensor`, `empty_mask` |
| `features.extractor` | Frozen timm backbone: layers 2 and 3, 3x3 average, layer 3 resized to the grid of layer 2, concatenated (1,536 channels, 32x32 cells for a 256x256 image). `to_patches` turns the maps into one vector per cell. | `FeatureExtractor`, `to_patches` |
| `patchcore.coreset` | Greedy k-center selection of the vectors to keep, on a random projection to 128 dimensions. Returns indices, so the bank keeps the full vectors. | `greedy_coreset` |
| `patchcore.model` | PatchCore: memory bank, image scores with optional reweighting, anomaly maps, save and load. | `PatchCore` |
| `patchcore.training` | Fills the bank of one category, and loads it for scoring. | `train_patchcore`, `load_patchcore` |
| `baselines.anomalib_patchcore` | PatchCore of anomalib, trained by its own code on our images and splits. Needs the `baselines` extra, so it is imported only when asked for. | `AnomalibPatchCore`, `train_anomalib`, `load_anomalib` |
| `training` | Fits and saves the model of one category, unless its manifest is up to date. Shared by both PatchCore. | `train_once`, `checkpoint_path`, `default_device` |
| `metrics.geometry` | Brings anomaly maps and masks `[N, H, W]` to 256x256 (bilinear for maps, nearest for masks), so that every method is measured on the same pixels. `crop=True` adds a 224x224 center crop; without it, 224x224 arrays are rejected because their border is lost. Masks come out boolean. | `to_eval_geometry`, `EVAL_SIZE`, `EVAL_CROP` |
| `metrics.binary_inputs` | Checks scores and labels and rescales scores to [0, 1] before torchmetrics. | `to_binary_inputs` |
| `metrics.auroc` | AUROC per image and per pixel. | `image_auroc`, `pixel_auroc` |
| `metrics.average_precision` | Average precision per pixel. | `pixel_ap` |
| `metrics.aupro` | Area under the per-region overlap curve up to a false positive rate of 0.3. | `aupro` |
| `metrics.pixel_counts` | Per-image pixel counts at shared thresholds, from which the pixel metrics of any resample of images are computed quickly. | `count_pixels`, `PixelCounts` |
| `metrics.threshold` | Decision threshold from good images, and rates at that threshold. | `threshold_from_normals`, `operating_point` |
| `metrics.bootstrap` | Confidence intervals by stratified bootstrap, and paired differences between two methods. | `bootstrap_ci`, `paired_bootstrap_diff`, `is_better` |
| `evaluation.protocol` | Interface shared by every evaluated method. | `AnomalyModel` |
| `evaluation.random_model` | Seeded random model (`model=dummy`), to check the pipeline without a real model. | `RandomModel` |
| `evaluation.scores` | Reads and writes the common score format (section 6). | `write_scores`, `read_scores` |
| `evaluation.score` | Scoring step: a model and splits in, scores and maps out. New models are added to `MODELS`. | `run_scoring`, `score_images`, `MODELS` |
| `evaluation.evaluate` | Evaluation step, on CPU: scores in, metrics with intervals out. | `run_evaluation`, `evaluate_scope`, `scopes` |
| `evaluation.report` | Writes the tables of `results/part1.md` from the metrics files. | `part1_table`, `replace_section` |
| `pipeline` | Step manifests, input fingerprints, skip and resume logic (section 6). | `fingerprint`, `write_manifest`, `should_skip_step`, `pending` |
| `tracking` | MLflow run with the project tags, resolved config and duration (section 6). | `mlflow_run`, `run_tags`, `run_name`, `git_sha` |
| `hub` | Sends models, scores, metrics and MLflow runs to a private Hugging Face repository (section 6). | `upload_outputs` |
| `experiments.dummy` | WP0 check: a seeded random 64x64 batch and the CUDA status, logged to MLflow with a manifest. | `run_dummy`, `dummy_metrics` |
| `experiments.part1` | Part 1: one memory bank per category, then scoring of the requested splits. | `run_part1` |
| `utils.io` | Chunked SHA-256 of a file, JSON read and write. | `sha256_file`, `read_json`, `write_json` |
| `utils.seed` | Seeds Python, NumPy and PyTorch, optionally with deterministic kernels. | `seed_everything` |

### PatchCore

1. `fit` describes every cell of every good training image with a 1,536-number vector and keeps 10 % of them (coreset). Nothing is trained: the backbone stays frozen.
2. `predict` measures, for each cell of a new image, the distance to the nearest vector of the bank. The image score is the largest one, multiplied by the weight of equation 7 of the paper when `reweight` is on. The map is the 32x32 grid of distances resized to the image (nearest) and smoothed (Gaussian, sigma 4).

With the same bank, scores and maps match anomalib 2.9.0 within 1e-4 (two `metal_nut` images, checked on 2026-12-30). Only the choice of the bank differs, because the coreset starts at random. `anomalib_patchcore` runs the whole reference method on the same images, to measure that last gap. On `bottle` (83 test images, seed 0, 2026-12-31):

| Method | Image AUROC | Pixel AUROC | Pixel AP | AUPRO | Bank filled on a CPU |
| --- | --- | --- | --- | --- | --- |
| `patchcore` | 1.000 | 0.985 | 0.768 | 0.944 | 7 min 30 s |
| `anomalib_patchcore` | 1.000 | 0.985 | 0.767 | 0.944 | 18 min |

Image scores correlate at 0.9995 and differ by 1.2 % on average. Limit: `bottle` is an easy category, so its image AUROC cannot tell two correct versions apart.

### Metrics

| Metric | Question it answers | Watch out for |
| --- | --- | --- |
| Image AUROC | Does a defective image score higher than a good one? | Says nothing about the threshold. |
| Pixel AUROC | Same question, pixel by pixel. | Stays high with many false alarms, because normal pixels are so numerous; large defects dominate. |
| Pixel AP | Among flagged pixels, how many are really defective, at every recall level? | Depends on the share of defective pixels: compare methods on the same images only. |
| AUPRO | Is every defect region covered, large or small, with at most 30 % of normal pixels flagged? | A one-pixel region weighs as much as a large one. |
| Escape rate, false reject rate, recall, precision | What happens on the line once the threshold is set? | Depend on an uncertain threshold. |

Conventions:

- Higher scores mean more anomalous. An image is rejected when `score >= threshold`.
- The threshold is the 99th percentile of the `val` scores (`numpy.quantile`, linear interpolation). With 22 (`metal_nut`) and 32 (`screw`) images it lies between the two highest scores, so the expected false reject rate on new good images is about 5 % and 3.6 % (simulated, assuming exchangeable images), not 1 %.
- Undefined rates (no defective image, nothing rejected) are `nan`. An interval is `nan` as soon as one resample is undefined.
- Intervals are 95 % percentile bootstrap intervals over 1,000 resamples of images, stratified by label. The threshold is held fixed in the intervals of the rates; its own interval is reported next to them. Because a bootstrap sample never exceeds the observed maximum, the threshold interval underestimates the upper side. A rate observed at exactly 0 or 1 gets a zero-width interval, which does not mean certainty.
- A method is declared better only when the interval of the paired difference is entirely above 0 (`is_better`).

Each module has its test file in `tests/` (`test_<module>.py`). `tests/fake_mvtec.py` builds a small MVTec-shaped tree of 64x64 images in a temporary folder, so no test needs the real dataset.

## 5. Configs and commands

All entry points are Hydra applications using `configs/config.yaml`. Every config group is backed by a dataclass schema in `src/kiroshi/config.py`, registered in Hydra's `ConfigStore`: an unknown key or a wrong type stops the launch before any computation.

| Group | Options | Schema |
| --- | --- | --- |
| `paths` | `local`, `kaggle` | `PathsConfig` |
| `data` | `metal_nut`, `screw`, `bottle`, `mvtec_all`, `mvtec_unsealed` (the 13 categories without a sealed test) | `DataConfig` |
| `model` | `dummy`, `patchcore`, `patchcore_raw` (same bank, no reweighting), `anomalib_patchcore` | `ModelConfig`, `PatchCoreConfig`, `AnomalibPatchcoreConfig` |
| `experiment` | `dummy`, `part1` | `ExperimentConfig` |
| `tracking` | `mlflow`, `offline` | `TrackingConfig` |

Top-level keys: `split` (splits to score or evaluate, default `[val, pool]`), `seed` (default 0) and `debug`. `model.checkpoint` is the path of a trained model, when the model needs one. `debug=true` restricts a step to 1 % of its data (`kiroshi.config.data_fraction`); every long job is preceded by such a pass. Hydra writes each run's resolved config and log to `outputs/runs/<experiment>/<timestamp>/`. Logging goes through Python's `logging`, configured by Hydra; scripts do not use `print`.

| Step | Command | Make target |
| --- | --- | --- |
| Data | `uv run python scripts/download_data.py paths=local` | `make data` |
| Splits | `uv run python scripts/make_splits.py paths=local` | `make splits` |
| Dummy run | `uv run python scripts/train.py experiment=dummy data=screw` | `make dummy` |
| Defect pixels lost to a center crop | `uv run python scripts/measure_crop_loss.py paths=local` | `make crop-loss` |
| PatchCore, one category | `uv run python scripts/train.py experiment=part1 model=patchcore data=bottle "split=[val,pool,test]"` | `make part1 ARGS="..."` |
| PatchCore, both variants | `uv run python scripts/train.py --multirun experiment=part1 model=patchcore,patchcore_raw data=mvtec_unsealed "split=[val,pool,test]"` | |
| PatchCore of anomalib (needs `--extra baselines`) | `uv run python scripts/train.py experiment=part1 model=anomalib_patchcore data=bottle "split=[val,pool,test]"` | |
| Scoring | `uv run python scripts/score.py data=screw "split=[val,pool]"` | `make score ARGS="..."` |
| Evaluation | `uv run python scripts/evaluate.py "split=[val,pool]"` | `make evaluate ARGS="..."` |
| Tables of the part 1 report | `uv run python scripts/report_part1.py` | |
| Upload to Hugging Face | `uv run python scripts/upload_results.py` | |

`score.py` writes one folder per split. It loads every requested split before the model, so asking for the sealed test stops the step at once. `train.py experiment=part1` fills the bank of each category, saves it, then scores the requested splits. The bank is reused as long as the training images, the seed and the parameters that shape it (backbone, coreset ratio, image size) do not change, so both variants share it.

`evaluate.py` evaluates the runs of the requested categories (`data`, all by default) found in the scores folder:

- with `split=[val,pool]`, on the good images of `val` and the defects of `pool`. This is for development: the threshold comes from the same good images, so the false reject rate is optimistic;
- with `test` in `split`, on `test` for `metal_nut` and `screw` (it needs `KIROSHI_UNSEAL_TEST=1`), and on `pool` and `test` together for the other categories, which is the official test of MVTec AD. The threshold comes from `val`.

Quality targets: `make lint`, `make format`, `make typecheck`, `make test`, `make check`.

## 6. Tracking and artifacts

`kiroshi.tracking.mlflow_run(cfg, experiment, run_name)` opens an MLflow run in the folder `outputs/mlruns`, and:

- sets the tags `git_sha`, `git_dirty`, `method`, `category`, `seed`, `wp`, `test_unsealed`, `debug`;
- logs the resolved Hydra config as `config.yaml`;
- logs `duration_seconds` when the run ends, even after an error, to follow the Kaggle GPU quota. For a scoring run, it covers the loading of the model, the scoring and the writing of the scores. `part1` fills the bank before the run opens and logs that time apart, as `fit_seconds`: close to zero when an existing bank is reused. The two together give the time spent on a category.

`tracking=mlflow` is the default; `tracking=offline` runs without MLflow. To use a server later, set `tracking.tracking_uri` to its address. An empty address raises `TrackingConfigError` before anything is logged.

The project only installs the MLflow client. To browse the runs, start the full package in a temporary environment, then open `http://127.0.0.1:5000`:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
uvx mlflow ui --backend-store-uri outputs/mlruns
```

Runs copied from Kaggle show their tags, metrics and duration, but not their attached files: MLflow stores the absolute path of the machine that wrote them. Each Kaggle session also creates its own experiment, so the same name can appear several times.

`scripts/upload_results.py` sends `models/`, `scores/`, `metrics/` and `mlruns/` from the output folder to `<user>/kiroshi-results` on the Hugging Face Hub, except debug outputs and the second copy of the maps kept by MLflow. The repository is created once by hand, private; the script refuses to send anything to a public one. A file sent again under the same name replaces the current one, and the previous version stays in the history.

Naming: experiments `kiroshi-part1`, `kiroshi-lora`, `kiroshi-generation`, `kiroshi-final` (and `kiroshi-dummy` for the WP0 check); run names `{method}_{category}_s{seed}`, built by `kiroshi.tracking.run_name`.

Manifests (`kiroshi.pipeline`): each step output folder holds a `_manifest.json` with the resolved config, the commit hash and a fingerprint of the inputs. `should_skip_step` skips a step whose manifest matches the current config and inputs; the commit hash is recorded but not compared, so a documentation commit does not invalidate results. `fingerprint(paths)` hashes paths and sizes by default, or file contents with `content=True`. `pending(outputs)` lists the files a resumed step still has to write.

Scores, one folder per run and split, `outputs/scores/<method>_<category>_s<seed>/<split>/` (`outputs/scores_debug/` with `debug=true`):

| File | Content |
| --- | --- |
| `scores.csv` | `image_path`, `label`, `defect_type`, `score` (full precision) |
| `maps.npz` | one float16 array `[H, W]` per image, keyed by `image_path` |
| `_manifest.json` | written last: a folder without it is unfinished, and `evaluate.py` refuses it |

`evaluate.py` writes `outputs/metrics/<val_pool or test>/metrics.csv`: one row per method, category, seed and scope, with `<metric>`, `<metric>_low` and `<metric>_high`. Scopes are `all`, each defect type (with all good images) and, for `metal_nut`, `all_but_flip`.

Models, `outputs/models/patchcore_<category>_s<seed>/` (`outputs/models_debug/` with `debug=true`): `model.pt` holds the settings and the bank, not the backbone weights, which are public. `_manifest.json` works as for the scores.

| Artifact | Location |
| --- | --- |
| Splits | `splits/<category>.csv`, in Git |
| MVTec AD, DTD | `data/raw/`, then private Kaggle Datasets |
| Run configs and logs | `outputs/runs/`, and MLflow artifacts |
| MLflow runs | `outputs/mlruns/`, then Hugging Face |
| Models, scores, metrics | `outputs/`, then the private Hugging Face repository `kiroshi-results` |
| Metrics of part 1 | `results/part1/`, in Git, read in [`results/part1.md`](../results/part1.md) |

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
| 2026-12-11 | `mlflow-skinny` instead of the full `mlflow` package. | Only the client that writes the runs is needed; the viewer is started apart. | MLflow packaging |
| 2026-12-11 | MVTec AD and DTD archive URLs and SHA-256 taken from anomalib 2.9.0. | Same source as the anomalib baselines; no hand-copied values. | anomalib 2.9.0 `data/datamodules/image/mvtecad.py`, `models/image/draem/lightning_model.py` |
| 2026-12-11 | Exact counts are checked for `metal_nut` and `screw` only; other categories are checked for structure and masks. | The spec fixes counts for the two core categories only. | Spec section 3.2 |
| 2026-12-11 | Manifests compare config and inputs, not the commit hash. | A commit that does not change a step should not force a rerun. | Spec section 8.4 |
| 2026-12-11 | The CI does not build a demo image yet. | `demo/` is written in WP8; the Docker build is added then. | Spec section 9 |
| 2026-12-21 | MVTec AD archive downloaded in a browser and placed in `data/archives/`. | The server answers HTTP 403 to Python's `urllib`; the script accepts an archive already present and still checks its SHA-256 (identical). DTD downloads normally. | `scripts/download_data.py` run on 2026-12-21 |
| 2026-12-22 | Masks are resized with `NEAREST_EXACT` instead of `NEAREST`. | `NEAREST` reads the corner of each target pixel instead of its center: a centered square in a 700x700 mask (the size of `metal_nut` images) ended up half a pixel off at 256x256, out of line with the image. | `tests/test_transforms.py`; PyTorch `interpolate` documentation |
| 2026-12-22 | Any 224x224 array given to `to_eval_geometry` is read as already cropped. | The size is the only information available at that point. A model that outputs 224x224 maps of the whole image must resize them to 256x256 first. | Spec section 5.1 |
| 2026-12-22 | No center crop, for any method: `crop_size` and `to_eval_geometry` default to the full 256x256 image. | On `pool`, the 224 crop removes 2.7 % of the defect pixels of `screw` and 13.2 % for `manipulated_front` (up to 54 % of one defect); 0.3 % on `metal_nut`. The project limit was 1 %. PatchCore keeps its method but not the crop of its paper: 32x32 patches instead of 28x28 (31 % more), and the anomalib baselines must run without crop too. | `scripts/measure_crop_loss.py`; spec section 5.1 |
| 2026-12-22 | Pixel AP added to the metrics of the spec. | Pixel AUROC barely separates methods on `screw` (97.0 to 99.7) where AP goes from 34 to 73. | [AnomalyDiffusion, table 5](https://arxiv.org/pdf/2312.05767) |
| 2026-12-22 | Scores are rescaled to [0, 1] before torchmetrics. | torchmetrics applies a sigmoid to scores outside [0, 1]. PatchCore distances (tens) would saturate it and become ties. | torchmetrics 1.x `normalize_logits_if_needed`; `tests/test_auroc.py` |
| 2026-12-22 | AUPRO thresholds are evenly spaced in false positive rate, not in score. | Spacing in score wastes thresholds where the curve does not move. Here the error is bounded by about 1 / (2 x 1000). Largest gap with anomalib on the reference cases: 2e-6. | `tests/fixtures/aupro_reference.npz`, anomalib 2.9.0 |
| 2026-12-22 | No difference of definition found between our AUPRO and anomalib 2.9.0. | Both use 8-connected regions, the pooled normal pixels, linear interpolation at the limit and division by it. anomalib uses every distinct score as a threshold. | anomalib 2.9.0 `metrics/aupro.py` |
| 2026-12-22 | `skimage.measure.label` for connected regions, instead of `scipy.ndimage.label`. | Same result; scikit-image is already a declared dependency, scipy is not. | `pyproject.toml` |
| 2026-12-22 | Intervals of the pixel metrics are computed from per-image counts. | Recomputing them from millions of pixels 1,000 times would take about an hour per method. The approximation is below 1e-3 in the tests for AUROC and AUPRO, 2e-3 for AP; the reported AUROC and AP values themselves are exact. | `tests/test_average_precision.py`, `tests/test_auroc.py` |
| 2026-12-28 | PatchCore follows anomalib 2.9.0 where it differs from the original code: 1,536 dimensions without reduction, `racm_in1k` weights, nearest-neighbour resizing of the maps, reweighting with 9 neighbours. | Results can then be compared number by number, a much stricter check than a gap in AUROC. The random projection stays dense with 128 dimensions, as in the original code: it is random in both. | anomalib 2.9.0 `patchcore/torch_model.py`; [original code](https://github.com/amazon-science/patchcore-inspection) |
| 2026-12-30 | `patchcore` and `patchcore_raw` are two methods sharing one bank. | Reweighting only changes the image score. Building the bank once halves the cost, and two names keep both sets of scores. | `tests/test_part1.py` |
| 2026-12-30 | Outside the core categories, `pool` and `test` are evaluated together. | `pool` was cut out of the official test for the generators, which only use the core categories. Without it, `bottle` would lose 20 of its 83 images and could not be compared with published results. | `splits/bottle.csv` |
| 2026-12-31 | The Kaggle launcher looks for the MVTec AD folder instead of using a fixed path, and installs outside `/kaggle/working`. | Kaggle mounts a Dataset under `/kaggle/input/<name>` or `/kaggle/input/datasets/<owner>/<name>`. Everything in `/kaggle/working` is saved with the notebook: several GB of packages would be too. | [Example of both paths](https://github.com/nephorion/kaggle-au-cadastre/pull/7) |
| 2026-12-31 | MLflow writes to a local folder, instead of the DagsHub server planned at first. | DagsHub refused new accounts and is reported to be closing. A folder depends on no service, and a server can still be set later. Trackio is a pre-release and would mean rewriting the tracking code; an MLflow server on Hugging Face needs a paid plan. Limits: no shared page to browse the runs, and MLflow now recommends a database over a folder, hence `MLFLOW_ALLOW_FILE_STORE`. | [Trackio](https://github.com/gradio-app/trackio); [Spaces](https://huggingface.co/docs/hub/en/spaces-overview) |
| 2026-12-31 | Models and results are stored in a private Hugging Face repository. | One service and one token for the whole project, since the LoRA weights were already planned there. 100 GB of private storage on a free account. The repository is created by hand so that the token only gives access to this one. | [Storage limits](https://huggingface.co/docs/hub/en/storage-limits) |
| 2026-12-31 | torch 2.15.0 is kept for the Kaggle GPU. | Checked on 2x T4, driver 580.178.04: `cuda_available` is true although the wheel is built for CUDA 13.2. PatchCore on `bottle` (188 images) is fitted in about 50 s there. | Kaggle runs of 2026-12-31 |
| 2026-12-31 | The Kaggle launcher sets `MPLBACKEND=agg`. | Kaggle notebooks set this variable to a backend of their own environment. The commands of the project inherit it, and `evaluate.py` failed when torchmetrics imported matplotlib. `agg` draws to files, without a screen, and is part of matplotlib. | `bottle` run of 2026-12-31 on Kaggle |
| 2026-12-31 | Results computed on the PC and on Kaggle can be compared directly. | Same category (`bottle`), same seed: every metric agrees to four decimals between the CPU (Windows) and a T4 (Linux). The remaining gaps come from float32 rounding, as operations are not done in the same order. Checked on one category and one seed. | `metrics.csv` of both machines, 2026-12-31 |
| 2026-12-31 | Part 1 is reported in two tables, without a mean over the 15 categories. | `metal_nut` and `screw` are evaluated on development images because their test is sealed; the 13 others on the official test. A common mean would mix two different measurements. | `results/part1.md` |
| 2026-12-31 | The metrics files of part 1 are committed, and a script writes the tables. | Anyone can check the tables without the models or a GPU, and no figure of the tables is copied by hand. The files are small text files without any image. | `scripts/report_part1.py` |
| 2026-12-31 | Our PatchCore is accepted for the 15 categories without running anomalib on all of them. | Same results on `bottle` with the same images. On the 13 categories with an open test, the mean image AUROC is 0.983 against 0.980 published by anomalib; the only gap below -0.01 is `toothbrush` (-0.014), well inside its interval (0.806 to 1.000, 12 good images). | [anomalib benchmark](https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/patchcore/README.md) |
| 2026-12-31 | The MLflow run opens before the scoring, and `fit_seconds` is logged apart. | The run used to open after the scoring: `duration_seconds` only measured the copy of the files (0.03 to 0.2 s). The runs made up to commit `a135dfd` keep this wrong value. Two metrics rather than one, because both variants share a bank: its cost must be counted once. Manifests do not change, so finished steps are still skipped. | `tests/test_score.py`, `tests/test_part1.py` |
| 2026-12-31 | PaDiM and EfficientAD are not run; of anomalib, only PatchCore is kept, as a check. | The project compares PatchCore with a detector trained on synthetic defects, and neither method takes part. Published figures place PatchCore among them. EfficientAD alone would need 70,000 steps per category and 1.5 GB of extra images. Limit: no ranking against them on our own protocol. | Project owner's decision |

### Design rationale

Choices inherited from the project plan, with the alternatives that were considered. Published figures come from the linked papers and use different settings, so differences of a few tenths are not meaningful.

| Choice | Alternatives | Why | Known limits |
| --- | --- | --- | --- |
| PatchCore for part 1 | PaDiM, DRAEM, EfficientAD, AnomalyDINO, Dinomaly | No training loop, small enough to reimplement, can be checked against anomalib. [99.0 image AUROC](https://ar5iv.labs.arxiv.org/html/2106.08265) on MVTec AD with a 10 % coreset. | No longer the strongest method: 94.7 against 98.9 for [Dinomaly](https://arxiv.org/html/2405.14325v5) on VisA. Slower than [EfficientAD](https://arxiv.org/pdf/2303.14535v3). Beating PatchCore does not mean beating every unsupervised method. |
| WideResNet-50, layers 2 and 3, for PatchCore | ResNet-18, ResNet-101, DINOv2 | The backbone of the paper and of anomalib, so both remain comparable. Layer 2 sees small details, layer 3 wider shapes. | Features learned on everyday photos, not on industrial parts. |
| MVTec AD | [VisA](https://github.com/amazon-science/spot-diff), [MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2) | Defects sorted by type with pixel masks, and published results for both parts of the project. | [Close to saturation](https://arxiv.org/abs/2503.21622v1); non-commercial license. |
| `metal_nut` and `screw` | Any other pair | Published pixel results point in opposite directions: a U-Net trained on diffusion defects beats DRAEM on `metal_nut` (AP 98.7 against 91.6) and loses on `screw` (51.8 against 72.9) ([AnomalyDiffusion, table 5](https://arxiv.org/pdf/2312.05767)). | PatchCore already reaches [100 image AUROC on `metal_nut`](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf), so that metric cannot rank methods there. |
| One third of each defect type in `pool`, random draw | First third by file number | Same proportions as [AnomalyDiffusion](https://arxiv.org/pdf/2312.05767); a random draw avoids an ordering bias. | Not the same images as published work, so results are not directly comparable. A single draw: its variance is not measured. |
| Threshold from `val` | Cross-validation on all normal training images | Keeps the test set sealed. | With 22 and 32 normal images, a new normal image exceeds the highest `val` score with probability 1/(n+1), or 4.3 % and 3.0 %. A 1 % false reject rate cannot be reached reliably. |
| Procedural generator (DRAEM textures, CutPaste scars) | [NSA](https://arxiv.org/pdf/2109.15222) | Needs no real defect and no GPU; [realism is not required](https://ar5iv.labs.arxiv.org/html/2108.07610) according to DRAEM. | Deformations such as `bent` are poorly imitated. |
| Diffusion generator (DefectFill) | [AnomalyDiffusion](https://arxiv.org/pdf/2312.05767), [DualAnoDiff](https://arxiv.org/html/2408.13509) | Inpainting keeps the rest of the part unchanged and gives an exact mask; [better than AnomalyDiffusion](https://arxiv.org/html/2503.13985v2) on the 10 objects it reports. | No published figures for `metal_nut` or `screw`; structural defects are a stated weakness; no public code found. It learns from the real defects in `pool`, so M3 is not a zero-defect method. |
| U-Net detector | [SuperSimpleNet](https://arxiv.org/html/2408.03143v2), transformer segmenters | Same kind of downstream model as AnomalyDiffusion and DefectFill. The study compares defect sources, not detectors. | At 256x256, `screw` images are reduced four times and thin defects may vanish. |
| Hydra | argparse, hand-written YAML loader | Typed configs, groups and multirun for the 30 final runs. | Steep learning curve; [maintained by its creator](https://hydra.cc/blog/2026/08/13/independent-stewardship/) since August 2026. |
| MLflow in a local folder | Trackio, Weights & Biases, TensorBoard, CSV files | Open source, works offline, and a server can be added by changing one address. | No shared page to browse the runs. |
| uv | pip-tools, Poetry, conda | One lockfile [valid on Windows and Linux](https://docs.astral.sh/uv/concepts/resolution/). | Young tool; `pyproject.toml` stays standard, so leaving it is easy. |
| Kaggle | Colab, rented GPU | Free, with a [weekly quota of about 30 hours](https://fastero.com/blog/kaggle-notebooks) that can be planned. | Sessions stop after 12 hours, so long jobs need checkpoints. |

Choices made for the evaluation:

| Choice | Alternatives | Why | Known limits |
| --- | --- | --- | --- |
| Four ranking metrics side by side | A single headline metric | Each hides something: image AUROC ignores location, pixel AUROC flatters large defects and rare false alarms, AP depends on defect size, AUPRO ignores false alarms beyond 30 %. | More numbers to read. Which ones carry the conclusion must be fixed before the test is opened. |
| Percentile bootstrap | Closed-form intervals (DeLong for AUROC), BCa bootstrap | One method for every metric, including AUPRO, which has no closed form. | Less accurate than BCa on small samples and near 0 or 1. |
| Images as the resampled unit | Pixels | Pixels of one image are not independent; resampling them would give intervals far too narrow. | Few images, so wide intervals. |
| Stratified by label | Plain resampling | Keeps the number of good and defective images, which were fixed by the dataset, and avoids resamples with a single class. | Ignores the uncertainty on the defect rate. |
| Paired differences | Comparing two separate intervals | Both methods see the same images, so the difficulty shared by both cancels out and smaller gaps can be detected. | No correction for testing several pairs of methods. |
| Scoring and evaluation as two steps | One script | Metrics can change without using the GPU again. | Maps take disk space. |
| float16 maps | float32 | Half the size before compression. AUROC and AUPRO move by less than 1e-6 on synthetic maps, AP by 1e-4. | Limited to values below 65,504; `write_scores` raises an error beyond. |
| `AnomalyModel` as a `Protocol` | Abstract base class | anomalib models can be adapted without inheriting from our code, and pyright checks the methods. | Not checked at run time. |

## 8. Hypotheses
