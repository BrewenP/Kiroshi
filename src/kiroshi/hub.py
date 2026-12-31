from pathlib import Path

from huggingface_hub import HfApi

REPO_NAME = "kiroshi-results"
UPLOADED = ["models/*", "scores/*", "metrics/*", "mlruns/*"]
# The maps are already in scores/.
IGNORED = ["mlruns/*maps.npz"]


def upload_outputs(output_dir: Path, api: HfApi, repo_name: str = REPO_NAME) -> str:
    # The repository is created by hand, so the token only needs access to this one.
    repo_id = f"{api.whoami()['name']}/{repo_name}"
    if not api.repo_info(repo_id).private:
        raise RuntimeError(f"{repo_id} is public: make it private before uploading")
    commit = api.upload_folder(
        repo_id=repo_id,
        folder_path=output_dir,
        allow_patterns=UPLOADED,
        ignore_patterns=IGNORED,
        commit_message="upload outputs",
    )
    return str(commit)
