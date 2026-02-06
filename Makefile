.PHONY: help install test lint format clean docker-build run-ui run-api

help:
	@echo "Fraud Detection System - Available Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install dependencies"
	@echo "  make install-dev    Install dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make test           Run tests"
	@echo "  make lint           Run linters"
	@echo "  make format         Format code"
	@echo "  make verify         Run verification script"
	@echo ""
	@echo "Run:"
	@echo "  make run-ui         Start web UI"
	@echo "  make run-api        Start API server"
	@echo "  make run-all        Start everything"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build   Build Docker images"
	@echo "  make docker-up      Start Docker containers"
	@echo "  make docker-down    Stop Docker containers"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean          Remove generated files"
	@echo ""

install:
	pip install -r requirements.txt
	pip install -r ui/requirements.txt

install-dev: install
	pip install pytest pytest-cov black flake8 mypy isort pre-commit
	pre-commit install

test:
	pytest tests/ -v --cov=. --cov-report=html

lint:
	flake8 . --max-line-length=120 --ignore=E203,W503
	mypy models/ features/ data/ training/ serving/ --ignore-missing-imports || true

format:
	black . --line-length=120
	isort . --profile=black

verify:
	python verify_implementation.py

run-ui:
	streamlit run ui/streamlit_app.py

run-api:
	uvicorn serving.api:app --reload --port 8000

run-all:
	./scripts/launch_all.sh

docker-build:
	docker build -f docker/Dockerfile.train -t fraud-detection-train .
	docker build -f docker/Dockerfile.serve -t fraud-detection-serve .

docker-up:
	cd docker && docker-compose up -d

docker-down:
	cd docker && docker-compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.pyd" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	rm -f .coverage
	rm -rf dist/ build/
