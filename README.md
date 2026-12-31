**English** | [Français](README.fr.md)

# Kiroshi

## The problem

Most ML models use **supervised learning**: they study good parts knowing they are good and defective parts knowing they are defective, so that they can then predict which category a new part belongs to.

However, when *only good parts* are available (for example in the luxury industry, where production volumes are low, or in large-scale production when the process is well controlled, so that few or no defective parts are available), the model has to do **anomaly detection** to identify the defective parts, which is much harder.

<br>

The goal of the project is therefore to see which is more effective for this problem: **anomaly detection** (done here with PatchCore) or **generating artificial defects** to get training data for defects, which is the 2nd stage of the project.

![Five parts, the mask of their defect and the PatchCore anomaly map](docs/images/part1_examples.jpg)

*From top to bottom: the image, the real defect, the PatchCore map (the brighter, the more abnormal).*<br>
*Three defects found, one defect missed, one good part wrongly rejected. Images: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), (resized and annotated)*

## Results

To check the quality of the reimplemented PatchCore, it is compared with the one from anomalib, since that is what it is based on. **AUROC** is used to see whether PatchCore ranks well: it gives *the probability that a defective part has a higher anomaly score than a good part*.

The AUROC is **0.983** for the PatchCore of this project against **0.980** published by anomalib on the same categories (a gap probably due to chance and settings), so PatchCore works.

However, on average **4 % of defects are not detected** and **16 % of good parts are rejected**: the model is therefore a bit too strict, but one could argue that this is better than the opposite.

The clearest case is the *wood* category, where it detects anomalies on **63 % of the good boards**.

Looking at what happens in more detail, the threshold was set on boards that had been put aside and that are slightly different from those used for the test. It is therefore **badly calibrated**, which causes large errors.

One way to improve the project would therefore be to *set the threshold on real cases*.

All results: [results/part1.md](results/part1.md).

To go further: [technical documentation](docs/documentation.md) and [main decisions](docs/decisions.md).

## Running the project

Python 3.11 and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/BrewenP/Kiroshi.git
cd Kiroshi
uv sync --extra core --extra dev
uv run pytest

uv run python scripts/download_data.py
uv run python scripts/train.py experiment=part1 model=patchcore data=bottle "split=[val,pool,test]"
uv run python scripts/evaluate.py data=bottle "split=[val,pool,test]"
```

The tests need neither the data nor a GPU. The last three commands download the data, run PatchCore on the `bottle` category, then write the metrics to `outputs/metrics/test/metrics.csv`.

If the MVTec server refuses the download, get the archive `mvtec_anomaly_detection.tar.xz` in a browser, place it in `data/archives/`, then run the command again.

## Limits

The model still has its limits.

PatchCore is poor at detecting **parts that are swapped but look normal**, since for each area of the image it only compares it with the most similar one in its training bank, *without looking at where it is*.

Thus, in the 4th example of the figure (wires), it does not detect the swapped cables.

In addition, there is no measurement yet of **detection speed** or of the **memory required**, which would be necessary for a real deployment in a factory.

## Use of AI

This project was carried out with **the help of an AI**, in particular for the metrics, the evaluation, the scripts and the tests.

The **core of PatchCore** (feature extraction, coreset, score computation) was built step by step, from a guide, in order to understand each step, since the logic of the project rests on it.

I made the final calls on the decisions, the technical choices and the direction of the project.

## Licenses

- Code: MIT, see [LICENSE](LICENSE).
- MVTec AD: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial. Everything derived from it, including the figure above, follows the same license.
- [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/), textures planned for generating defects: research use only.
