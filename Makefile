# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
CODE := src tests
CONFIG ?= configs/ml-1m.yaml
PORT ?= 8000

.PHONY: setup hooks test lint format data eval eval-val figure train serve serve-bench smoke clean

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

eval-val:         ## the same on the validation window, for choosing settings
	$(RUN) recsys eval -c $(CONFIG) --moment val --out reports/ml-1m-val

figure:           ## redraw docs/images/results.png (installs matplotlib)
	uv run --frozen --extra figures recsys figure

train:            ## fit on all ratings and save the next version in models/
	$(RUN) recsys train -c $(CONFIG)

serve:            ## GET /recommend on 127.0.0.1:PORT from the current model
	$(RUN) recsys serve --port $(PORT)

serve-bench:      ## train if needed, then measure latency; writes reports/ml-1m/serving.md
	test -f models/CURRENT || $(MAKE) train
	$(RUN) recsys bench --out reports/ml-1m

smoke:            ## evaluate, train and load-test on synthetic data, offline; writes to runs/
	$(RUN) recsys eval -c configs/smoke.yaml
	$(RUN) recsys train -c configs/smoke.yaml
	$(RUN) recsys bench --models-dir runs/smoke/models --requests 100 --synthetic-items 5000

clean:            ## remove run outputs
	rm -rf runs
