# Full pipeline: make all
PY := uv run python -u
export PYTHONUNBUFFERED := 1

.PHONY: all data train evaluate plots plots-svg export report test test-py test-ts clean

all: data train evaluate export plots test report

data:        ## simulate the train / val / test LII signals (data/, not committed)
	$(PY) -m soot.data

train:       ## train the neural-network ensembles (checkpoints/)
	$(PY) -m soot.train

evaluate:    ## network vs least-squares baseline (results/)
	$(PY) -m soot.evaluate

plots:       ## figures (graphs/*.png, graphs/*.pdf)
	$(PY) -m soot.plots

plots-svg:   ## language-neutral SVGs keyed for translation (graphs/svg/; svgo through bunx or npx)
	$(PY) -m soot.plots --svg-neutral

export:      ## browser weights, forward-model constants and test vectors (export/)
	$(PY) -m soot.export
	node export/bench.ts

report:      ## docs/report.pdf from docs/report.typ (Typst compiler from PyPI, no system install)
	$(PY) -m soot.report

test: test-py test-ts

test-py:
	uv run pytest

test-ts:     ## plain TypeScript inference and forward model vs Python (Node >= 23.6)
	node --test export/soot-model.test.ts export/soot-forward.test.ts

clean:
	rm -rf data
