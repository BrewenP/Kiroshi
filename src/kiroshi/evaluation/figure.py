from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from kiroshi.metrics.threshold import threshold_from_normals

SIZE = 256


@dataclass(frozen=True)
class Case:
    category: str
    defect_type: str
    rejected: bool
    title: str


@dataclass(frozen=True)
class Example:
    title: str
    image_path: str
    split: str
    score: float
    threshold: float


def pick_example(scores: pd.DataFrame, case: Case) -> Example:
    """Middle image, by score, of those the case describes: nobody chooses the picture."""
    images = scores[scores["category"] == case.category]
    is_val = images["split"] == "val"
    threshold = threshold_from_normals(images.loc[is_val, "patchcore"].to_numpy())
    rejected = images["patchcore"] >= threshold
    selected = images[
        ~is_val & (images["defect_type"] == case.defect_type) & (rejected == case.rejected)
    ].sort_values("patchcore")
    if selected.empty:
        raise ValueError(f"No image for {case}")
    row = selected.iloc[len(selected) // 2]
    return Example(
        case.title, str(row["image_path"]), str(row["split"]), float(row["patchcore"]), threshold
    )


def mask_path(image_path: str) -> str | None:
    category, _, defect_type, name = image_path.split("/")
    if defect_type == "good":
        return None
    return f"{category}/ground_truth/{defect_type}/{Path(name).stem}_mask.png"


def draw_examples(
    examples: list[Example], maps: list[np.ndarray], mvtec_root: Path, output: Path
) -> None:
    figure, axes = plt.subplots(
        3, len(examples), figsize=(2.3 * len(examples), 7.4), squeeze=False, layout="constrained"
    )
    heatmap = None
    for column, example, anomaly_map in zip(axes.T, examples, maps, strict=True):
        with Image.open(mvtec_root / example.image_path) as opened:
            image = opened.convert("RGB").resize((SIZE, SIZE))
        path = mask_path(example.image_path)
        mask = Image.new("L", (SIZE, SIZE))
        if path is not None:
            with Image.open(mvtec_root / path) as opened:
                mask = opened.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)

        column[0].imshow(image)
        column[0].set_title(example.title, fontsize=10)
        column[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        # Divided by the threshold of its category, every map can share one color scale.
        column[2].imshow(image.convert("L"), cmap="gray")
        heatmap = column[2].imshow(
            anomaly_map / example.threshold, cmap="inferno", vmin=0.4, vmax=1.6, alpha=0.7
        )
        verdict = "rejected" if example.score >= example.threshold else "accepted"
        column[2].set_xlabel(
            f"score {example.score:.1f}, threshold {example.threshold:.1f}\n{verdict}", fontsize=9
        )
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    for axis, label in zip(
        axes[:, 0], ("Image", "Real defect (mask)", "PatchCore heatmap"), strict=True
    ):
        axis.set_ylabel(label, fontsize=10)
    assert heatmap is not None
    figure.colorbar(heatmap, ax=axes[2, :], label="anomaly / threshold", shrink=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130, pil_kwargs={"quality": 88})
    plt.close(figure)
