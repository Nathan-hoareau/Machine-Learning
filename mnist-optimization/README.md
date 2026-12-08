# Exercise 2.2 - Training time optimization on MNIST

**Objective.** Find the fastest way to reach 0.97 accuracy on MNIST, measuring the
complete learning procedure (data loading + optimization), and track the effect of each
change on training and inference time.

**Task.** Supervised multiclass classification, 10 classes (digits 0-9).
Input: a 28x28 grayscale image (784 features, pixel values scaled to [0, 1]).
Output: 10 logits, predicted class = argmax.
Data: 55,000 train / 5,000 validation (held out from the original train set) / 10,000 test images.

## Results (summary)

All times are medians over several seeds, on the hardware below. "Total" = data loading +
time to reach 0.97 **validation** accuracy. Scores are always labelled train / val / test.

| Step | Change | Total time (s) | Speedup vs baseline |
|---|---|---|---|
| Course code | fixed 10 epochs, no early stop (not comparable) | 60.6 | - |
| Baseline | stop at 0.97 val. accuracy (bs 32, lr 1e-3, Adam) | 7.36 | 1.00 |
| 2a | no per-step `.item()` | 7.11 | 1.03 (not significant) |
| 2b | data on GPU | 7.18 | 1.02 (not significant) |
| 2c | both | 6.73 | 1.09 (not significant) |
| 3 | + fused Adam | 5.64 - 5.74 | 1.3 |
| 4 | + batch size 512, lr 8e-3 | 1.37 | 5.4 |
| 5 | + uint8 loading, normalization on GPU | **1.00** | **7.4** |

Final configuration: test accuracy at stop [0.97xx], inference on 10,000 images [about 23 ms].
Total improvement over the original course code: about x60.

![sweep](results/sweep_batch_lr.png)

## Method

- **Stopping rule.** Training stops when the validation accuracy reaches 0.97 (checked every
  3,200 images seen, outside the timed section). The test set is only used for the final score.
- **Noise.** Each experiment is repeated over 5-10 seeds; we report the median. The standard
  deviation of the baseline is about 18 % of its median, so gains below 10-15 % are not
  distinguishable from noise.
- **Timing.** `time.perf_counter` with `cuda.synchronize` before each read, plus a warm-up
  before the first timed run. Moving the data to the GPU is counted in the loading time.

## Findings

1. Stopping at the target (instead of 10 fixed epochs) gives most of the first x8 gain.
2. Removing per-step synchronizations and moving data to the GPU, taken alone, are not
   significant. A CPU profile shows why: Adam's own step takes 35 % of the step time and
   triggers one `.item()` per parameter tensor.
3. Fused Adam removes these syncs and cuts the step time (Adam step: 3.7 ms to 0.7 ms
   under the profiler); about x1.3 on the total time.
4. The step is dominated by fixed per-step costs: time per step is flat (about 2 ms) from batch
   32 to 128, then grows (2.3 ms at 256, 3.8 ms at 512, 6.7 ms at 1024). The optimum lies just
   after this knee: batch 256-512 with lr 8e-3 to 1.6e-2.
5. The largest stable learning rate grows with the batch size (batch 32 diverges at 8e-3,
   batch 512 still works at 3.2e-2). The best lr is roughly proportional to the batch size up to 256.
6. After these changes, loading was 30 % of the total; keeping images as `uint8` and normalizing
   on the GPU cut it from about 0.4 s to 0.10 s.

## Limitations

- Stopping on a noisy validation score is optimistic; the test accuracy at stop is reported next to every time.
- One machine, one model (the course CNN), one dataset.
- The PyTorch profiler did not record GPU events on this Windows setup, so GPU idle time is inferred, not measured.
- Inference time varied across sessions (GPU state); it is not an effect of the training changes.
- 5 seeds in the sweep: the top configurations (batch 256/512) are statistically equivalent.

## Hardware and software

Intel Core i7-9750H (6 cores / 12 threads, 2.6 GHz base, up to 4.5 GHz turbo), 16 GB RAM,
NVIDIA GeForce GTX 1660 Ti, Windows 11, Python 3.12, PyTorch 2.6.0+cu124, CUDA 12.4.

## Repository structure

```
train.py            one experiment: python train.py --experiment NAME [options]
sweep.py            batch size x learning rate grid
report.py           comparison table of all runs (results/summary.csv)
plot_sweep.py       figures of the sweep
profile_train.py    torch.profiler CPU trace (baseline vs --fused)
bench_load.py       float32 vs uint8 data loading benchmark
prepare_data.py     creates data/*.npy from MNIST
check_gpu.py        checks that PyTorch sees the GPU
src/                config (Config dataclass + presets), data loading, model, training loop, evaluation, results
results/            one JSON per run, summary.csv, figures
```

## Installation (uv)

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install numpy matplotlib pandas
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Usage

```powershell
python check_gpu.py
python prepare_data.py
python train.py --experiment baseline --preset baseline --n-seeds 10   # reference baseline
python train.py --experiment best --n-seeds 10                         # best configuration (defaults)
python sweep.py                                                        # batch size x lr grid
python report.py --val-size 5000 --prefix bs --ref baseline_run2       # results table
python plot_sweep.py                                                   # figures
python profile_train.py --batch-size 32 --lr 1e-3 [--no-fused-adam]    # profiling
```

## Literature

- Kingma & Ba, *Adam: A Method for Stochastic Optimization* (ICLR 2015): optimizer used.
- Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour* (2017): linear
  scaling of the learning rate with the batch size (stated for SGD). The sweep tests empirically
  whether a similar relation holds here with Adam.