# Kiroshi

Visual inspection of industrial parts when defects are too rare to train a model.

**Question.** With almost no defective parts, is it better to detect anomalies without ever seeing a defect, or to generate synthetic defects and train a supervised detector on them?

| Part | Content | Status |
| --- | --- | --- |
| 1 | Anomaly detection with PatchCore, reimplemented from the paper and checked against [anomalib](https://github.com/open-edge-platform/anomalib) | done, `v0.1` |
| 2 | Two defect generators (procedural, then diffusion), each used to train a U-Net | next |
| Final | Five approaches compared on test images of `metal_nut` and `screw` that stay sealed until then, with three seeds and confidence intervals | planned |

## Results of part 1

PatchCore learns from good images only. It keeps a memory of what normal patches look like, then scores each patch of a new image by its distance to the closest one.

On the 13 categories of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) whose test images are open, seed 0:

| Metric | Mean | Lowest | Highest |
| --- | --- | --- | --- |
| Image AUROC (are defective images ranked above good ones?) | 0.983 | 0.919 (`toothbrush`) | 1.000 (3 categories) |
| Pixel AUROC (same question, pixel by pixel) | 0.978 | 0.930 (`wood`) | 0.992 (`leather`) |
| AUPRO (how much of each defect is covered?) | 0.925 | 0.867 (`tile`) | 0.975 (`leather`) |

- On `bottle`, our implementation and anomalib reach the same image AUROC (1.000) and pixel AUROC (0.985) on the same images.
- The weak point is the decision threshold. It is set on 6 to 39 good images per category, and 16 % of the good test images are rejected on average, up to 63 % on `wood`.
- 4 % of the defective images are missed on average. The hardest type is `cable_swap`: each wire looks normal, only its place is wrong.

All categories, confidence intervals and limits: [results/part1.md](results/part1.md).

## Installation

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/BrewenP/Kiroshi.git
cd Kiroshi
uv sync --extra core --extra dev
uv run pytest
```

The tests use small generated images: they need neither the dataset nor a GPU.

## Usage

```bash
uv run python scripts/download_data.py
uv run python scripts/train.py experiment=part1 model=patchcore data=bottle "split=[val,pool,test]"
uv run python scripts/evaluate.py data=bottle "split=[val,pool,test]"
```

The first command downloads MVTec AD and DTD and checks them. If the MVTec server refuses the download, [the documentation](docs/documentation.md#source-and-verification) explains how to place the archive by hand. The second one fills the memory bank of `bottle` and scores its images. The third one writes the metrics to `outputs/metrics/test/metrics.csv`.

`bottle` takes several minutes on a CPU, about one minute on a T4 GPU. The full runs were made on Kaggle with [this notebook](notebooks/kaggle_launcher.ipynb).

## Repository

| Path | Content |
| --- | --- |
| `src/kiroshi/` | the library: data, features, PatchCore, metrics, evaluation |
| `scripts/` | one script per step, driven by the settings in `configs/` |
| `splits/` | which image goes to training, validation, development or test |
| `results/` | reports and metrics |
| `docs/documentation.md` | how the code works, and why each choice was made |

## Licenses

- Code: MIT, see [LICENSE](LICENSE).
- MVTec AD: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial. Everything derived from it in this project (generated images, model weights, trained detectors) is released under the same license.
- [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) (textures for the procedural generator): research use only.

Neither dataset is included in this repository.

## References

- Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022 (PatchCore).
- Bergmann et al., [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), CVPR 2019.
