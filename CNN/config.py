"""Paths, seeds and shared constants (absolute paths, so scripts work from any directory)."""
from pathlib import Path

CNN_DIR = Path(__file__).resolve().parent
RESULTS = str(CNN_DIR / "results")
FIGURES = str(CNN_DIR / "figures")                       # final report figures (make_figures.py)
DATA = str(CNN_DIR)                                      # CIFAR-10 in CNN/cifar-10-batches-py
FROM_SCRATCH_CKPT = str(CNN_DIR / "results" / "from_scratch_cnn.pth")

SEED = 0            # training / evaluation
SPLIT_SEED = 27     # CIFAR-10 train/val split
SUBSET_SEED = 0     # fixed ImageNet subsets (10 per class, 2 per class)

# 8 hand-picked, visually distinct ImageNet classes for the UMAP figures
UMAP_CLASSES = ["goldfish", "tree frog", "golden retriever", "tabby", "zebra", "airliner", "sports car", "pizza"]
COLOR = {"Pretrained": "#2a78d6", "FFT": "#eb6834", "LoRA": "#1baf7a", "From scratch": "#eda100", "GeoLoRA": "#6250d6"}
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
