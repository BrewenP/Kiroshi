.PHONY: install lint format typecheck test check data splits dummy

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
