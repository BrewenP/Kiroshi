import logging
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from kiroshi.data.categories import ALL_CATEGORIES, EXPECTED_COUNTS
from kiroshi.data.splits import list_images
from kiroshi.utils.io import sha256_file

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Archive:
    name: str
    url: str
    sha256: str


# URLs and hashes from anomalib 2.9.0: data/datamodules/image/mvtecad.py (DOWNLOAD_INFO)
# and models/image/draem/lightning_model.py (DTD_DOWNLOAD_INFO).
MVTEC_ARCHIVE = Archive(
    name="mvtec_anomaly_detection.tar.xz",
    url="https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz",
    sha256="cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d",
)
DTD_ARCHIVE = Archive(
    name="dtd-r1.0.1.tar.gz",
    url="https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
    sha256="e42855a52a4950a3b59612834602aa253914755c95b0cff9ead6d07395f8e205",
)
TREE_CHECKSUMS_NAME = "SHA256SUMS"


class DataIntegrityError(RuntimeError):
    pass


def verify_archive(path: Path, archive: Archive) -> None:
    actual = sha256_file(path)
    if actual != archive.sha256:
        raise DataIntegrityError(
            f"SHA-256 mismatch for {path}: expected {archive.sha256}, got {actual}"
        )


def fetch_archive(archive: Archive, download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    path = download_dir / archive.name
    if not path.is_file():
        logger.info("Downloading %s", archive.url)
        partial = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(archive.url) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(path)
    verify_archive(path, archive)
    return path


def extract_archive(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s to %s", path, destination)
    with tarfile.open(path) as tar:
        tar.extractall(destination, filter="data")


def _count_category(root: Path, category: str) -> list[dict]:
    category_dir = root / category
    rows = [
        {
            "category": category,
            "split": "train",
            "defect_type": "good",
            "count": len(list_images(category_dir / "train" / "good")),
        }
    ]
    for defect_dir in sorted(d for d in (category_dir / "test").iterdir() if d.is_dir()):
        images = list_images(defect_dir)
        if defect_dir.name != "good":
            mask_dir = category_dir / "ground_truth" / defect_dir.name
            missing = [i.name for i in images if not (mask_dir / f"{i.stem}_mask.png").is_file()]
            if missing:
                raise DataIntegrityError(f"{category}/{defect_dir.name}: masks missing {missing}")
        rows.append(
            {
                "category": category,
                "split": "test",
                "defect_type": defect_dir.name,
                "count": len(images),
            }
        )
    return rows


def check_expected_counts(counts: list[dict], category: str) -> None:
    expected = EXPECTED_COUNTS[category]
    rows = [r for r in counts if r["category"] == category]
    test = [r for r in rows if r["split"] == "test"]
    defective = [r for r in test if r["defect_type"] != "good"]
    actual = {
        "train_good": sum(r["count"] for r in rows if r["split"] == "train"),
        "test_total": sum(r["count"] for r in test),
        "test_defective": sum(r["count"] for r in defective),
        "defect_types": tuple(sorted(r["defect_type"] for r in defective)),
    }
    if actual != {**expected, "defect_types": tuple(sorted(expected["defect_types"]))}:
        raise DataIntegrityError(f"{category}: expected {expected}, found {actual}")


def verify_mvtec(root: Path, categories: tuple[str, ...] = ALL_CATEGORIES) -> list[dict]:
    missing = [c for c in categories if not (root / c).is_dir()]
    if missing:
        raise DataIntegrityError(f"Missing categories under {root}: {missing}")
    counts = [row for c in categories for row in _count_category(root, c)]
    for category in categories:
        if category in EXPECTED_COUNTS:
            check_expected_counts(counts, category)
    return counts


def write_tree_checksums(root: Path) -> Path:
    lines = [
        f"{sha256_file(p)}  {p.relative_to(root).as_posix()}"
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != TREE_CHECKSUMS_NAME
    ]
    path = root / TREE_CHECKSUMS_NAME
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def verify_tree_checksums(root: Path) -> None:
    for line in (root / TREE_CHECKSUMS_NAME).read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise DataIntegrityError(f"Checksum mismatch: {relative}")


def counts_markdown(counts: list[dict]) -> str:
    header = [
        "# Data",
        "",
        "This folder is never committed, except this file. It is written by "
        "`scripts/download_data.py` after the dataset has been verified.",
        "",
        "MVTec AD is distributed under CC BY-NC-SA 4.0. DTD is for research purposes only.",
        "",
        "## MVTec AD image counts",
        "",
        "| Category | Split | Defect type | Images |",
        "| --- | --- | --- | --- |",
    ]
    rows = [
        f"| {r['category']} | {r['split']} | {r['defect_type']} | {r['count']} |" for r in counts
    ]
    return "\n".join(header + rows) + "\n"
