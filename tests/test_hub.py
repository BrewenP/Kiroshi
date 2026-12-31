from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.utils import filter_repo_objects

from kiroshi.hub import upload_outputs


class FakeApi:
    def __init__(self, private: bool = True) -> None:
        self.private = private
        self.sent: list[str] = []

    def whoami(self) -> dict[str, str]:
        return {"name": "someone"}

    def repo_info(self, repo_id: str) -> SimpleNamespace:
        return SimpleNamespace(private=self.private)

    def upload_folder(
        self,
        repo_id: str,
        folder_path: Path,
        allow_patterns: list[str],
        ignore_patterns: list[str],
        commit_message: str,
    ) -> str:
        files = [p.relative_to(folder_path).as_posix() for p in folder_path.rglob("*.*")]
        self.sent = sorted(
            filter_repo_objects(
                files, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns
            )
        )
        return f"https://huggingface.co/{repo_id}"


def test_upload_keeps_results_only(tmp_path: Path) -> None:
    for name in (
        "models/patchcore_screw_s0/model.pt",
        "models_debug/patchcore_screw_s0/model.pt",
        "scores/patchcore_screw_s0/val/maps.npz",
        "mlruns/1/abc/meta.yaml",
        "mlruns/1/abc/artifacts/scores/val/maps.npz",
        "runs/part1/train.log",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    api = FakeApi()
    assert upload_outputs(tmp_path, api).endswith("someone/kiroshi-results")
    assert api.sent == [
        "mlruns/1/abc/meta.yaml",
        "models/patchcore_screw_s0/model.pt",
        "scores/patchcore_screw_s0/val/maps.npz",
    ]


def test_upload_refuses_a_public_repository(tmp_path: Path) -> None:
    api = FakeApi(private=False)
    with pytest.raises(RuntimeError, match="public"):
        upload_outputs(tmp_path, api)
    assert api.sent == []
