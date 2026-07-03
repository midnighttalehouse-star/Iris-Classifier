# Convenience targets. Run `make help` to list them.
.PHONY: help install train compare predict figures test lint format clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with dev extras
	pip install -e ".[dev]"

train:  ## Train the default model and write reports
	python -m iris_classifier.train

compare:  ## Cross-validate every estimator
	python -m iris_classifier.compare

predict:  ## Classify a sample flower (setosa)
	python -m iris_classifier.predict 5.1 3.5 1.4 0.2

figures:  ## Regenerate the README figures in assets/
	python -m iris_classifier.figures

test:  ## Run the test suite with coverage
	pytest --cov --cov-report=term-missing

lint:  ## Lint with ruff
	ruff check .

format:  ## Auto-format with ruff
	ruff format .

clean:  ## Remove generated artifacts and caches
	rm -rf models reports .pytest_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
