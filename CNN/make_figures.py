"""
Redraw the report figures into CNN/figures from saved results (no training, no forward pass, ~1 min).
accuracies, weight/update spectra and the two older UMAPs are made by compare.py and only copied here.

Run from the repo root: python CNN/make_figures.py
"""
import json
import os
import shutil
import subprocess
import sys

import cka
import intruders
import predictions
import umap_mid
from config import RESULTS, FIGURES, CNN_DIR

os.makedirs(FIGURES, exist_ok=True)
intruders.plot(json.load(open(f"{RESULTS}/intruders.json")), FIGURES)
subprocess.run([sys.executable, str(CNN_DIR / "intruder_intervention.py"), "--plot-only", "--out", FIGURES], check=True)
cka.plot(json.load(open(f"{RESULTS}/cka.json")))
predictions.plot_groups(json.load(open(f"{RESULTS}/group_accuracy.json")))
umap_mid.plot()
for f in ("accuracies.png", "weight_spectra.png", "update_spectra.png", "umap.png", "umap_layers.png"):
    shutil.copy(f"{RESULTS}/{f}", f"{FIGURES}/{f}")
print("figures in", FIGURES, sorted(os.listdir(FIGURES)))
