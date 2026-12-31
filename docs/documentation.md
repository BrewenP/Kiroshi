**English** | [Français](documentation.fr.md)

# Technical documentation

## The path of the data

First, the photos are sorted into four lists: `train`, `val`, `pool` and `test`. These lists are stored in the repository, so that anyone can redo the experiment with the same images.

```mermaid
flowchart LR
    photos["Photos,<br/>sorted into lists"]
    bank["Memory bank<br/>of normal patches"]
    scores["Score and map<br/>of each image"]
    threshold["Threshold"]
    metrics["Metrics"]

    photos -->|train| bank
    photos -->|val, pool, test| scores
    bank -->|compare| scores
    scores -->|val| threshold
    scores -->|pool, test| metrics
    threshold --> metrics
```

PatchCore then studies the good parts of `train` and remembers the most representative patches: this is its **memory bank**. For each new photo, it compares each patch with the most similar one in the bank, which gives an **anomaly map** (where the problem is) and a **score** (how abnormal the part is).

Next, we have to define the score from which a part is rejected. This **threshold** is set on the parts of `val`, which are good too but which PatchCore has not studied yet.

The real defects only come at the end, in `pool` and `test`, since the aim is to develop a defect detection system *that has no defects to rely on*. They are **never used to train PatchCore or to set the threshold**.

## How the images are split

Each list has a precise role: `train` is used to learn, `val` to set the threshold, `pool` to look at real defects during development and `test` to measure the final result.

*Example of `metal_nut`:*

```mermaid
flowchart LR
    train_good["Training folder<br/>220 good"]
    test_folder["Test folder<br/>22 good<br/>93 defective"]
    train_good --> train["train<br/>198 good"]
    train_good --> val["val<br/>22 good"]
    test_folder --> pool["pool<br/>29 defective"]
    test_folder --> test["test, sealed<br/>22 good<br/>64 defective"]
```

The images that go into `val` and `pool` are chosen at random, but with a **fixed seed** so that the split is always the same. For `pool`, we take one third of each defect type, so that they are all represented.

For `metal_nut` and `screw`, the two categories of the final comparison, **the test is sealed**: the code refuses to load it until it has been unlocked on purpose. Otherwise, by looking at the results again and again, we would end up choosing the settings that work on these particular photos, and *the result would no longer be representative*.

## PatchCore

The principle of PatchCore is quite simple: *if a patch looks like nothing seen on good parts, then it is probably a defect*.

To make this comparison, we use **WideResNet-50**, a network that is already trained. It divides each image into 1,024 patches, each described by 1,536 numbers. This network comes from outside and is left untouched: nothing is trained, PatchCore only memorizes.

Keeping every patch would be far too heavy, while most of them look alike, so only **10 %** are kept. We choose those that are the furthest from each other, to represent as well as possible everything that can be seen. This selection is the **coreset**.

When an image is studied, we look at how far each patch is from its nearest neighbour in the coreset. If it is very far (very different) from what resembles it the most, it is probably an anomaly. The score of the image is that of its most abnormal patch, so *a single defect can be enough to reject a part*.

To check that the code works well, it was compared with the PatchCore of anomalib. With the same bank, the results are **identical to within 0.0001** on the 2 images tested.

## The metrics

A single number is not enough to judge the model, so several are used, each answering one question:

| Metric | Question | Mean |
| --- | --- | --- |
| Image AUROC | Does a defective part have a higher score than a good part? | 0.983 |
| Pixel AUROC | Same question, pixel by pixel | 0.978 |
| Pixel AP | Are the flagged pixels really defects? | 0.557 |
| AUPRO | Is each defect well covered, even a small one? | 0.925 |
| Missed defects | How many defective parts are accepted? | 4 % |
| False alarms | How many good parts are rejected? | 16 % |

*Means over the 13 categories whose test is not sealed.*

The **pixel AUROC** should be taken with a grain of salt: since most pixels are normal, it stays high even with many false alarms. The **pixel AP** is much stricter, and shows that PatchCore finds the defects but *outlines them rather poorly*.

Each result is given with a **confidence interval**, since some categories have very few images. For example, `toothbrush` has only 12 good parts, so the image AUROC can vary from 0.806 to 1.000.

## The threshold

The threshold is set to let through about **99 % of the good parts of `val`**. In theory, there should therefore be very few false alarms, but this is not what we observe on `wood`:

| Boards | Median score | Rejected (score of 33.9 or more) |
| --- | --- | --- |
| Good, put aside (`val`) | 31.2 | 1 of 25 |
| Good, test | 34.0 | 12 of 19 |
| Defective | 61.2 | 60 of 60 |

The defective boards are very well separated from the others, so the model works well. The problem comes from the good boards of the test, which have slightly higher scores than those of `val`. This creates a **distribution shift** whose origin is unknown.

In a factory, it would therefore be necessary to *set the threshold on parts taken under real conditions*, and to check it as soon as these conditions change.

## Reproducing the results

Once the project is installed and the data downloaded (see the [README](../README.md)), two sets of commands are enough. A GPU is recommended: the published results were computed on Kaggle.

The 13 categories whose test is not sealed:

```bash
uv run python scripts/train.py experiment=part1 model=patchcore data=mvtec_unsealed "split=[val,pool,test]"
uv run python scripts/evaluate.py data=mvtec_unsealed "split=[val,pool,test]"
```

`metal_nut` and `screw`, with three seeds and without touching the test:

```bash
uv run python scripts/train.py --multirun experiment=part1 model=patchcore data=metal_nut,screw seed=0,1,2 "split=[val,pool]"
uv run python scripts/evaluate.py "data.categories=[metal_nut,screw]" "split=[val,pool]"
```

The metrics are written to `outputs/metrics/`. If the computation is interrupted, just run the same command again: *the steps already finished are skipped*.

Small differences are normal from one machine to another. On `screw`, simply changing the seed makes the image AUROC vary from **0.974 to 0.991**.
