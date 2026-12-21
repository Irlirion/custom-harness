.PHONY: check lint test format

check: lint test

lint:
	uv lock --check
	uv run --locked ruff check .
	uv run --locked ruff format --check .

test:
	uv run --locked python -m unittest discover -s tests
	uv run --locked python -m benchmarks.l1.audit < specs/001-agent/data/l1.jsonl

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .
