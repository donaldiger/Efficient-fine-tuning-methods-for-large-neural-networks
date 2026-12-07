# Archive: superseded runs and files

Nothing here is used by the current code or quoted as a final result. Kept for the record (the defense page,
section "All runs at a glance", describes each run). Files were moved here unchanged on 26 Nov 2026.

| Folder / file | What it is |
|---|---|
| `run1_fft/resnet18_cifar_fft.pth` | FFT **run 1** (lr 0.01, weight decay 5e-4, BatchNorm in training mode): CIFAR-10 96.00 %, ImageNet 8.89 %. Saved as `nn.Sequential(Upsample, ResNet18)` (keys start with `1.`), by an earlier version of FFT.py. Identified by date (19 Nov, 21:20, before the diverged run) and format; its accuracy was not re-measured. |
| `diverged_fft_lr0.01/` | The **diverged run** (lr 0.01 with frozen BatchNorm statistics): loss stuck at ln 10, then NaN. The saved model is the collapsed epoch-1 model (10 % CIFAR-10); its numbers measure nothing. Formerly `results/DIVERGED_*.bak`. |
| `run2_fft_bn_affine_trained/` | FFT **run 2** (BatchNorm statistics frozen, gamma/beta trained): CIFAR-10 95.53 %, ImageNet 35.61 %. Superseded by run 3 (`results/fft.pth`), which freezes gamma/beta as LoRA does. `accuracies_bn_trained.png` is the accuracy figure of that time. |
| `logs/forgetting_firstgrid.log` | First linear-probe run of forgetting.py with an L2 grid that stopped at 1e-3 (always chosen); the grid was then extended. |
| `old_code/scratch.ipynb` | First exploratory notebook (a different CNN from scratch); replaced by `CNN/scratch.py`. |
| `old_code/test.py` | Environment check from the first week (GPT-2 text generation on MPS); unrelated to the CNN results. |
| `cka_first_run_biased_ci/` | First run of cka.py (26 Nov 2026). Point estimates are correct and identical to the current `cka.json`, but its 95 % intervals were percentile intervals of a with-replacement bootstrap; duplicated images inflate CKA, so several intervals did not contain the estimate. Replaced by estimate ± 1.96 bootstrap SD. |
