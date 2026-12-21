.PHONY: check lint test format

check: lint test

lint:
	uv lock --check
	uv run --locked ruff check .
	uv run --locked ruff format --check .

test:
	uv run --locked python -m unittest discover -s tests
	uv run --locked python -m benchmarks.l1.audit < specs/001-agent/data/l1.jsonl
	uv run --locked python -m benchmarks.l1.audit < specs/001-agent/data/e2b-32768/l1.jsonl
	uv run --locked python -m benchmarks.pilot.report specs/001-agent/data/e2b-8192/A.jsonl specs/001-agent/data/e2b-8192/P.jsonl
	uv run --locked python -m benchmarks.evidence.report specs/002-cli/data/*.jsonl > /dev/null

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

.PHONY: evidence
evidence:
	uv run --locked python -m benchmarks.evidence.report specs/002-cli/data/*.jsonl
