# Run from the repository root.
PY := .venv/bin/python

test:
	$(PY) CNN/tests.py

smoke:
	$(PY) CNN/smoke_test.py

figures:
	$(PY) CNN/make_figures.py

# every analysis of the saved models, in order (no training)
analysis:
	$(PY) CNN/compare.py
	$(PY) CNN/forgetting.py
	$(PY) CNN/intruders.py
	$(PY) CNN/intruder_intervention.py
	$(PY) CNN/intruder_intervention.py --full
	$(PY) CNN/intruder_intervention.py --full --lam075
	$(PY) CNN/class_map.py
	$(PY) CNN/predictions.py
	$(PY) CNN/cka.py
	$(PY) CNN/umap_mid.py
	$(PY) CNN/make_figures.py
