import tarfile
from pathlib import Path

import pytest

from fake_mvtec import make_fake_category
from kiroshi.data.download import (
    Archive,
    DataIntegrityError,
    counts_markdown,
    extract_archive,
    fetch_archive,
    verify_archive,
    verify_mvtec,
    verify_tree_checksums,
    write_tree_checksums,
)
from kiroshi.utils.io import sha256_file


def test_verify_core_categories(fake_mvtec: Path) -> None:
    counts = verify_mvtec(fake_mvtec, ("metal_nut", "screw", "bottle"))
    assert sum(r["count"] for r in counts if r["category"] == "metal_nut") == 220 + 115
    assert "| screw | train | good | 320 |" in counts_markdown(counts)


def test_missing_category_raises(fake_mvtec: Path) -> None:
    with pytest.raises(DataIntegrityError, match="Missing categories"):
        verify_mvtec(fake_mvtec, ("metal_nut", "carpet"))


def test_wrong_counts_raise(tmp_path: Path) -> None:
    make_fake_category(tmp_path, "screw", train_good=3, test_good=1, defects={"scratch_head": 2})
    with pytest.raises(DataIntegrityError, match="expected"):
        verify_mvtec(tmp_path, ("screw",))


def test_missing_mask_raises(tmp_path: Path) -> None:
    make_fake_category(tmp_path, "toy", train_good=2, test_good=1, defects={"crack": 2})
    (tmp_path / "toy" / "ground_truth" / "crack" / "001_mask.png").unlink()
    with pytest.raises(DataIntegrityError, match="masks missing"):
        verify_mvtec(tmp_path, ("toy",))


def test_tree_checksums_detect_tampering(tmp_path: Path) -> None:
    make_fake_category(tmp_path, "toy", train_good=2, test_good=1, defects={"crack": 1})
    write_tree_checksums(tmp_path)
    verify_tree_checksums(tmp_path)
    (tmp_path / "toy" / "train" / "good" / "000.png").write_bytes(b"corrupted")
    with pytest.raises(DataIntegrityError, match="Checksum mismatch"):
        verify_tree_checksums(tmp_path)


def make_tarball(tmp_path: Path) -> Path:
    source = tmp_path / "src" / "dtd"
    source.mkdir(parents=True)
    (source / "texture.txt").write_text("striped")
    tarball = tmp_path / "dtd.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(source, arcname="dtd")
    return tarball


def test_fetch_verify_and_extract(tmp_path: Path) -> None:
    tarball = make_tarball(tmp_path)
    archive = Archive(name="dtd.tar.gz", url=tarball.as_uri(), sha256=sha256_file(tarball))
    path = fetch_archive(archive, tmp_path / "downloads")
    assert fetch_archive(archive, tmp_path / "downloads") == path
    extract_archive(path, tmp_path / "raw")
    assert (tmp_path / "raw" / "dtd" / "texture.txt").read_text() == "striped"


def test_bad_hash_raises(tmp_path: Path) -> None:
    tarball = make_tarball(tmp_path)
    with pytest.raises(DataIntegrityError, match="SHA-256 mismatch"):
        verify_archive(tarball, Archive(name="x", url="", sha256="0" * 64))
