.PHONY: install dev demo test lint typecheck eval check

install:
	uv sync

dev:
	uv run docqa serve

demo:
	uv run docqa ingest samples && uv run docqa serve

eval:
	uv run docqa eval eval/questions.jsonl -k 5

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run mypy src

check: lint typecheck test
