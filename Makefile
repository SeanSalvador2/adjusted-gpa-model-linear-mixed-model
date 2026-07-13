PY := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
export OMP_NUM_THREADS ?= 2

.PHONY: setup test test-real fixtures fetch fit report clean

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

fixtures:
	$(PY) -c "from gpalmm.synth import build_all_fixtures; print(build_all_fixtures())"
	$(PY) scripts/sanity_planted.py

test:
	$(PYTEST) -q

test-real:
	$(PYTEST) -q -m realdata

fetch:
	$(PY) -c "from gpalmm.data.ingest import fetch_uiuc, ingest_uiuc; \
	  p = fetch_uiuc('data/raw/uiuc-gpa-dataset.csv'); \
	  ingest_uiuc(p, 'data/processed/uiuc.parquet'); print('ingested')"

fit:
	$(PY) -m gpalmm.cli fit data/fixtures/connected_world --method mixed --out reports

report:
	$(PY) -m gpalmm.cli report data/fixtures/connected_world --method mixed --out reports
	$(PY) -m gpalmm.cli report data/fixtures/planted_hard --method mixed --out reports
	$(PY) -m gpalmm.cli report data/fixtures/confounded_2x2 --method mixed --out reports

clean:
	rm -rf .pytest_cache src/gpalmm/__pycache__ tests/__pycache__
