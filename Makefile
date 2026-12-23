# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
CODE := src tests
CONFIG ?= configs/ml-1m.yaml

.PHONY: setup hooks test lint format data eval figure smoke clean

setup:            ## everything needed for tests and the offline smoke run
	uv sync --frozen

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check $(CODE)
	$(RUN) ruff format --check $(CODE)

format:
	$(RUN) ruff check --fix $(CODE)
	$(RUN) ruff format $(CODE)

data:             ## download MovieLens 1M (5.9 MB); FROM=path uses a local copy
	$(RUN) recsys data $(if $(FROM),--from $(FROM))

eval:             ## train and score on the test window, writes reports/ml-1m/
	$(RUN) recsys eval -c $(CONFIG) --out reports/ml-1m

figure:           ## redraw docs/images/results.png (installs matplotlib)
	uv run --frozen --extra figures recsys figure

smoke:            ## the same evaluation on synthetic data, offline; writes to runs/
	$(RUN) recsys eval -c configs/smoke.yaml

clean:            ## remove run outputs
	rm -rf runs
