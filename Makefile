PY ?= .venv/bin/python

.PHONY: help setup preflight data dataset experiments figures readme test lint all clean

help:
	@echo "make setup        create .venv and install the package"
	@echo "make preflight    check the dataset and the TabPFN weights are reachable"
	@echo "make data         download the 7 matches and cache them as parquet under data/"
	@echo "make dataset      candidates + labels + features -> data/dataset.parquet"
	@echo "make experiments  run all models (LOMO + learning curves) -> results/*.json (about 5 h on 4 CPU cores)"
	@echo "make figures      figures and the pitch animation -> figures/"
	@echo "make readme       refresh the generated tables in README.md from results/*.json"
	@echo "make all          data -> dataset -> experiments -> figures -> readme"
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
	PY=$(PY) scripts/run_full.sh

figures:
	$(PY) -m tracking_events.visualize

readme:
	$(PY) -m tracking_events.readme_tables

all: data dataset experiments figures readme

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

clean:
	rm -rf data/dataset.parquet data/dataset_rawclock.parquet data/events_labelled.parquet data/events_labelled_rawclock.parquet results/cache
