.PHONY: install test reproduce multiseed build-data figures lint env-check clean

PYTHON ?= python
SEED ?= 0
DATA_CONFIG ?= sample_1mo

install:
	$(PYTHON) -m pip install -e ".[dev,tracking]"

test:
	$(PYTHON) -m pytest tests/ -q

reproduce:
	WANDB_MODE=disabled SEED=$(SEED) $(PYTHON) scripts/reproduce.py

multiseed:
	WANDB_MODE=disabled $(PYTHON) scripts/reproduce_multiseed.py

build-data:
	$(PYTHON) scripts/build_data.py --config-name $(DATA_CONFIG)

env-check:
	@test -f .env || (echo "Copy .env.example to .env and fill in keys." && exit 1)
	$(PYTHON) -c "from safegrid.config.env import load_dotenv, wandb_settings; load_dotenv(); print(wandb_settings())"

figures:
	@echo "Figure generation implemented in Phase 7 (safegrid.reports)"

lint:
	$(PYTHON) -m ruff check safegrid tests scripts

clean:
	rm -rf outputs/ .pytest_cache/ *.egg-info build/ dist/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
