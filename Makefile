.PHONY: install lint format typecheck test check data splits dummy crop-loss part1 score evaluate

install:
	uv sync --extra core --extra dev
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run pyright

test:
	uv run pytest --cov --cov-fail-under=80

check: lint typecheck test

# Pipeline steps, in order (spec section 8.4).
data:
	uv run python scripts/download_data.py paths=local

splits:
	uv run python scripts/make_splits.py paths=local

dummy:
	uv run python scripts/train.py experiment=dummy data=screw

crop-loss:
	uv run python scripts/measure_crop_loss.py paths=local

part1:
	uv run python scripts/train.py experiment=part1 model=patchcore $(ARGS)

score:
	uv run python scripts/score.py $(ARGS)

evaluate:
	uv run python scripts/evaluate.py $(ARGS)
