# Machine Learning Tek5 2026-2027 project

Five independent exercises, each in its own folder with its own README (objective, data,
protocol, results, discussion, how to run).

| Exercise | Folder | Task | Best result |
|---|---|---|---|
| 2.2 | `mnist-optimization/` | Reach 0.97 accuracy on MNIST as fast as possible | 60.6 s (course code) to **1.00 s** total (loading + training), x60 |
| 2.3 | `uvr/` | Vocal removal: benchmark, small network from scratch, fine-tuning of an MDX-Net model | Pre-trained UVR **10.38 dB** SDR (test, clean); small net 4.25 dB; fine-tuning did not help |
| 2.4 | `food-compression/` | Compress a ResNet-50 on Food-101 | Pruning 50 %: **87.29 %** top-1 for 45.71 MB (baseline 88.14 %, 95.18 MB) |
| 2.5 | `tabular-covertype/` | Best model on Covertype (7 tree species, 581,012 samples) | Random forest + engineered features: **0.973** test accuracy |
| 2.6 | `fashion-clustering/` | Clustering of Fashion-MNIST without labels | UMAP + GMM: NMI **0.654**, ARI 0.494 |

Exercise 2.1 (general ML knowledge) is covered in the defense slides only.

## Conventions

- Every score is labelled **train**, **validation**, **test** or **cross-validation**.
  Choices (model, hyperparameters, epoch) are made on validation; the test set is scored
  once, for the selected models only.
- Seeds are fixed. Datasets are downloaded automatically by the scripts (they are not
  stored in the repository).
- All code is Python 3.12. Each folder has its own `requirements.txt` (or `pyproject.toml`
  for `uvr/`).

## Repository structure

```text
.
├── mnist-optimization/    2.2  train.py, sweep.py, profile_train.py, report.py, src/
├── uvr/                   2.3  my_models/ (numbered scripts 0 to 8, src/), pyproject.toml
├── food-compression/      2.4  src/ (train, quantize, prune, finetune, distill), results/
├── tabular-covertype/     2.5  analysis.py, models.py, advanced.py, src/
└── fashion-clustering/    2.6  clustering.py, src/
```

## How to run

Create a virtual environment per exercise (example with `uv`):

```bash
cd <folder>
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

| Exercise | Commands (from the folder) | Duration |
|---|---|---|
| 2.2 | `python prepare_data.py` then `python train.py --experiment best --n-seeds 10`; `python sweep.py` for the batch size x learning rate grid; `python report.py` for the table | seconds to minutes |
| 2.3 | `cd my_models && export PYTHONPATH=.` then run `0_download_data.py` to `8_final_table.py` in order with `uv run --project .. python <script>` (details in `uvr/README.md`, including the UVR GUI fixes needed on Linux) | about 5 min per training |
| 2.4 | `python -m src.train`, `src.baseline`, `src.quantize`, `src.prune`, `src.finetune`, `src.distill`, then `src.plot_results` | several epochs of fine-tuning per step (GPU recommended) |
| 2.5 | `python analysis.py`, `python models.py`, `python advanced.py` | about 10 + 20 min |
| 2.6 | `python clustering.py` | about 5 min |

## Hardware

| Exercise | Machine |
|---|---|
| 2.2 MNIST | Intel Core i7-9750H (6 cores, 2.6 GHz base), 16 GB, NVIDIA GTX 1660 Ti, Windows 11 |
| 2.3 UVR | Intel Core i7-10870H (8 cores, 2.2 GHz base), 7.7 GB, NVIDIA RTX 2060 (6 GB), WSL2 |
| 2.4 Food-101 | NVIDIA GTX 1660 Ti, Windows (int8 model measured on CPU) |
| 2.5 Tabular, 2.6 Clustering | Apple M4 Pro (14 cores, 24 GB); the MLP of 2.5 runs on the GPU (MPS) |

Times and latencies are only comparable within one exercise.

## Summary of each exercise

### 2.2 MNIST training time (`mnist-optimization/`)
Supervised 10-class classification, 28 x 28 images. Measured: loading + time to reach 0.97
validation accuracy, median over 5-10 seeds. One change at a time: stopping at the target,
fused Adam (x1.3), batch size 512 with learning rate 8e-3 (x4), uint8 loading with
normalisation on the GPU. `.item()` removal and data on the GPU are not significant alone.
Final: 1.00 s, about 0.97 test accuracy, inference about 23 ms for 10,000 images.

### 2.3 Vocal removal (`uvr/`)
Source separation as regression on spectrograms. Metric: SDR (signal-to-distortion ratio, dB)
on 50 test clips of MUSDB18-7. Benchmark (centre channel) -4.96 dB, small network from
scratch (9,778 parameters) 4.25 dB, pre-trained UVR HQ_3 10.38 dB. Fine-tuning on
reverberated + band-passed ("phone") audio did not improve the test score (9.25 vs 9.26 dB);
failed trials (BatchNorm statistics overwritten) are documented.

### 2.4 Model compression on Food-101 (`food-compression/`)
Criterion fixed before the experiments: top-1 within 1 point of the ResNet-50 (88.14 %) and
at most half of its size (95.18 MB). Both **int8 quantization** (87.69 %, 24.30 MB, CPU) and
**structured pruning 50 %** (87.29 %, 45.71 MB, GPU latency 11.07 to 8.78 ms) meet it; pruning
is selected because it also reduces parameters (23.71 M to 11.36 M) and GPU latency.
Distillation to a ResNet-18 (83.09 %, 44.99 MB) does not meet the score threshold.

### 2.5 Tabular data, Covertype (`tabular-covertype/`)
Supervised 7-class classification, 54 features. 8 model families compared (accuracy, balanced
accuracy, macro F1, time, size, robustness to noise, interpretability), then an advanced study:
standardisation, feature engineering (+1 point), feature selection (15 of 54 features keep
99.7 % of the accuracy), grid search, Optuna on an MLP (0.965 test, 3.3 MB), CatBoost, 5-fold
cross-validation (0.965 +- 0.001).

### 2.6 Fashion-MNIST clustering (`fashion-clustering/`)
Unsupervised, 70,000 images. 4 representations (raw pixels, cosine, PCA-50, UMAP-10) x 4
algorithms (k-means, GMM, Ward, HDBSCAN), scored with NMI, ARI, matched accuracy and
silhouette. The representation matters more than the algorithm; without labels the data shows
about 4 natural groups, not 10.
