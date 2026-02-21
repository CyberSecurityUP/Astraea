.PHONY: up down migrate api worker test lint fmt

up:
	docker-compose up -d postgres redis minio

down:
	docker-compose down

migrate:
	alembic upgrade head

api:
	uvicorn astraea.main:app --reload --host 0.0.0.0 --port 8000

worker:
	celery -A astraea.tasks.celery_app worker --loglevel=info --concurrency=2

test:
	pytest tests/ -v --cov=astraea --cov-report=term-missing

lint:
	ruff check src/ tests/

fmt:
	ruff format src/ tests/
