from pathlib import Path

from omegaconf import OmegaConf

from kiroshi.pipeline import (
    MANIFEST_NAME,
    fingerprint,
    manifest_matches,
    pending,
    should_skip_step,
    write_manifest,
)
from kiroshi.utils.io import read_json


def make_files(tmp_path: Path) -> list[Path]:
    files = []
    for name, text in (("a.txt", "alpha"), ("b.txt", "beta")):
        path = tmp_path / name
        path.write_text(text)
        files.append(path)
    return files


def test_fingerprint_is_order_independent(tmp_path: Path) -> None:
    files = make_files(tmp_path)
    assert fingerprint(files) == fingerprint(reversed(files))
    assert fingerprint(files, content=True) == fingerprint(reversed(files), content=True)


def test_content_fingerprint_detects_same_size_edit(tmp_path: Path) -> None:
    files = make_files(tmp_path)
    by_size, by_content = fingerprint(files), fingerprint(files, content=True)
    files[0].write_text("ALPHA")
    assert fingerprint(files) == by_size
    assert fingerprint(files, content=True) != by_content


def test_manifest_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KIROSHI_GIT_SHA", "abc123")
    cfg = OmegaConf.create({"seed": 0, "data": {"name": "screw"}})
    out = tmp_path / "out"
    assert not manifest_matches(out, cfg, "fp")
    path = write_manifest(out, cfg, "fp")
    assert path.name == MANIFEST_NAME
    assert read_json(path)["git_sha"] == "abc123"
    assert should_skip_step(out, cfg, "fp")
    assert not should_skip_step(out, cfg, "other")
    assert not manifest_matches(out, OmegaConf.create({"seed": 1, "data": {"name": "screw"}}), "fp")


def test_pending(tmp_path: Path) -> None:
    done = tmp_path / "done.png"
    done.write_bytes(b"x")
    todo = tmp_path / "todo.png"
    assert pending([done, todo]) == [todo]
