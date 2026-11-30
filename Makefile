PY ?= .venv/bin/python

.PHONY: help setup preflight data dataset experiments figures test lint all clean

help:
	@echo "make setup        create .venv and install the package"
	@echo "make preflight    check the dataset and the TabPFN weights are reachable"
	@echo "make data         download the 7 matches and cache them as parquet under data/"
	@echo "make dataset      candidates + labels + features -> data/dataset.parquet"
	@echo "make experiments  run all models (LOMO + learning curves) -> results/*.json"
	@echo "make figures      figures and the pitch animation -> figures/"
	@echo "make all          data -> dataset -> experiments -> figures"
	@echo "make test         unit tests"

setup:
	uv venv .venv --python 3.13
	uv pip install --python $(PY) -e ".[dev]"

preflight:
	$(PY) scripts/preflight.py all

data:
	$(PY) -m tracking_events.data

dataset:
	$(PY) -m tracking_events.build_dataset

experiments:
	$(PY) -m tracking_events.run_experiments

figures:
	$(PY) -m tracking_events.visualize

all: data dataset experiments figures

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

clean:
	rm -rf data/dataset.parquet results/cache
