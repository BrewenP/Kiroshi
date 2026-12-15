import hashlib
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from kiroshi.tracking import git_sha
from kiroshi.utils.io import read_json, sha256_file, write_json

logger = logging.getLogger(__name__)

MANIFEST_NAME = "_manifest.json"


def fingerprint(paths: Iterable[Path], content: bool = False) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        digest.update(path.as_posix().encode("utf-8"))
        if content:
            digest.update(sha256_file(path).encode("utf-8"))
        else:
            digest.update(str(path.stat().st_size).encode("utf-8"))
    return digest.hexdigest()


def build_manifest(cfg: DictConfig, inputs_fingerprint: str) -> dict[str, Any]:
    return {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git_sha": git_sha(),
        "inputs_fingerprint": inputs_fingerprint,
    }


def write_manifest(output_dir: Path, cfg: DictConfig, inputs_fingerprint: str) -> Path:
    path = output_dir / MANIFEST_NAME
    write_json(path, build_manifest(cfg, inputs_fingerprint))
    return path


def manifest_matches(output_dir: Path, cfg: DictConfig, inputs_fingerprint: str) -> bool:
    path = output_dir / MANIFEST_NAME
    if not path.is_file():
        return False
    stored = read_json(path)
    expected = build_manifest(cfg, inputs_fingerprint)
    return (
        stored.get("config") == expected["config"]
        and stored.get("inputs_fingerprint") == expected["inputs_fingerprint"]
    )


def should_skip_step(output_dir: Path, cfg: DictConfig, inputs_fingerprint: str) -> bool:
    if manifest_matches(output_dir, cfg, inputs_fingerprint):
        logger.info("Skipping step: manifest in %s matches", output_dir)
        return True
    return False


def pending(outputs: Iterable[Path]) -> list[Path]:
    return [p for p in outputs if not p.exists()]
