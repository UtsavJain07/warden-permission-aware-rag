.PHONY: up down ps secrets corpus ingest serve test test-unit test-integration lint fmt seceval smoke reconcile verify-audit

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps

secrets:
	uv run python -m warden secrets

corpus:
	uv run python -m warden corpus

ingest:
	uv run python -m warden ingest

serve:
	uv run python -m warden serve

reconcile:
	uv run python -m warden reconcile

verify-audit:
	uv run python -m warden audit-verify

smoke:
	uv run python -m warden smoke

seceval:
	uv run python -m seceval

test:
	uv run pytest -q

test-unit:
	uv run pytest -q -m "not integration and not live"

test-integration:
	uv run pytest -q -m integration

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff format . && uv run ruff check --fix .
