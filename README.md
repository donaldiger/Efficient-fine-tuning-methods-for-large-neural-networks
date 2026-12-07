# Efficient-fine-tuning-methods-for-large-neural-networks

An ImageNet-pretrained ResNet18 is fine-tuned on CIFAR-10 with full fine-tuning (FFT), LoRA (r = 8) and GeoLoRA.
Forgetting is measured on ImageNet with the original head, then analysed through weight geometry, intruder
dimensions, CKA and class groups.

| model | CIFAR-10 test | ImageNet top-1 |
|---|---|---|
| Pretrained ResNet18 | – | 69.75 % |
| FFT | 95.51 % | 36.90 % |
| LoRA r = 8 | 95.33 % | 48.74 % |
| GeoLoRA | 91.84 % | 44.72 % |
| Small CNN from scratch (32×32) | 80.99 % | – |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login              # ImageNet-1k is gated: accept its terms on Hugging Face first
```
CIFAR-10 (python version) goes in `CNN/cifar-10-batches-py`. The ImageNet validation set (~6.4 GB) downloads on
first use. Keep the Mac plugged in with Low Power Mode off.

## Run (from the repository root)

| step | command | time |
|---|---|---|
| training | `python CNN/scratch.py`, `CNN/FFT.py`, `CNN/LoRA.py`, `CNN/GeoLoRA.py` | ~2 h each for FFT / LoRA |
| all analyses (no training) | `make analysis` | ~2.5 h |
| figures from saved results | `make figures` → `CNN/figures/` | ~1 min |
| unit tests / reproduction check | `make test` / `make smoke` | seconds / ~2 min |

## Files

`CNN/config.py` paths and seeds · `CNN/common.py` shared code (data, training loop, LoRA, GeoLoRA, geometry,
intruders, CKA) · training scripts · analyses: `compare.py`, `forgetting.py`, `intruders.py`,
`intruder_intervention.py`, `class_map.py`, `predictions.py`, `cka.py`, `umap_mid.py` · `CNN/results/` models and
numbers · `CNN/results/archive/` superseded runs (see its README) · `CNN/figures/` report figures.

## Note on usage of AI

Claude code was used for debugging and some code implementation while all the experimental design and analysis was strictly done without the usage of any AI tools

