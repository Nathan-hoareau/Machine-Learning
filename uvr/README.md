# 2.3 Training and fine tuning for vocal removal (UVR / MDX-Net)

## Objective

Source separation, formulated as a **supervised regression** on spectrograms: given the
spectrogram of a stereo mixture, predict the spectrogram of the vocals (the other stem is
`mixture - vocals`).

- **Input:** spectrogram `[batch, 4, DIM_F, 256]` of a 5.9 s chunk (44.1 kHz stereo):
  4 channels = left real / left imaginary / right real / right imaginary.
  Features per sample: 4 x 2048 x 256 (our models) or 4 x 3072 x 256 (UVR HQ_3).
- **Output:** spectrogram of the same shape (vocals; for HQ_3 the instrumental).
- **Data:** MUSDB18-7 (7 s excerpts): 94 train clips, 50 test clips.
  We split the 94 train clips into **84 train / 10 validation**. The test clips are only
  used for the final scores.
- **Metric:** SDR (dB) = 10 log10(||ref||^2 / ||ref - estimate||^2), computed per clip on the
  first 5.9 s chunk, then averaged over the 50 test clips. 0 dB = error as strong as the
  signal. All scores below are **test** scores unless stated.

## Results (test, 50 clips, mean SDR in dB)

| Model | Parameters | Clean: vocals | Clean: accomp. | Phone: vocals | Phone: accomp. |
|---|---|---|---|---|---|
| benchmark (centre channel) | 0 | -4.96 | 0.29 | 0.03 | 0.03 |
| small net from scratch | 9,778 | 4.25 | 9.50 | 4.30 | 4.30 |
| UVR pre-trained Inst_HQ_3 | 16.7 M | 10.38 | 15.63 | 9.26 | 9.26 |
| HQ_3 fine-tuned on phone audio | 16.7 M | 9.58 | 14.83 | 9.25 | 9.25 |

Standard errors over the 50 clips are 0.4-0.6 dB (`results/final_table.csv`,
`results/final_sdr.png`). Differences below about 1 dB between two models are not significant.
Reference points: vocals = silence gives 0 dB; vocals = mixture gives -5.25 dB.

![final](my_models/results/final_sdr.png)

## Steps

### Benchmark (`1_create_benchmark_model.py`, `2_evaluate_benchmark.py`)
`vocals = (L + R) / 2`, zero parameters. Vocals are often centred, but so are bass and kick,
so the SDR is negative on clean audio (-4.96 dB): worse than outputting silence.
On phone audio it reaches 0.03 dB because the band-pass filter removes bass and kick.

### Small network from scratch (`3_train_small_nn.py`, `src/small_nn.py`)
5 dilated 3x3 conv layers (16 channels, BatchNorm, ReLU) predicting a **mask in [0, 1]** from
the log-magnitude of L and R; estimated vocals = mixture x mask (phase kept). L1 loss on the
spectrogram, Adam lr 1e-3, batch 4, 3000 steps, fp16 autocast, best checkpoint chosen on the
validation set. Added to UVR as `small_nn.onnx`.

| Run | Val SDR (dB) | Test SDR vocals (dB) |
|---|---|---|
| with remix augmentation | 3.26 | 3.82 |
| without remix | 3.66 | 4.25 |

Remix (vocals of one clip + accompaniment of another) gave no measurable gain, one seed per
run and +-0.4 dB fluctuations between checkpoints. The model is under-fitted (loss still
decreasing), so extra regularisation is not what it needs. It is far below HQ_3
(-6 dB): 84 short clips and 10k parameters are not enough.
Trained on clean audio, it loses 5 dB on the accompaniment of phone audio (domain shift).

### Fine tuning on degraded audio (`5_degrade_data.py`, `6_finetune.py`)
Degradation: synthetic room reverb (rt60 0.3-1 s, 20-50 % wet) + 100-300 Hz / 3-5 kHz band-pass
("phone recording"). It costs the pre-trained model 1.1 dB on vocals and 6.4 dB on accompaniment.
The .onnx weights are converted to PyTorch with `onnx2pytorch` (checked: max abs difference
with onnxruntime 1.6e-4). Loss: L1 between the predicted instrumental spectrogram and the
degraded accompaniment. Adam, batch 2, fp16.

| Run | lr | steps | best val SDR | test phone vocals | test clean vocals |
|---|---|---|---|---|---|
| (1) BatchNorm updating | 1e-6 / 1e-5 / 1e-4 | 500 | never above step 0 | not better than start | |
| (2) BatchNorm frozen | 1e-5 | 500 | 8.42 | 9.15 | 9.60 |
| (2) BatchNorm frozen | 1e-4 | 500 | never above step 0 | 9.26 (= start) | 10.38 |
| (3) BatchNorm frozen | 1e-5 | 2000 | 8.43 | 9.25 | 9.58 |

Starting point: val 8.36 dB, test 9.26 dB on phone audio.

- **Unsuccessful trial (1)** (`results/failed_bn_updating/`): the validation SDR dropped as soon as
  training started, even at lr 1e-6, while the training loss decreased. The network has 27
  BatchNorm layers whose running statistics were overwritten by batches of 2 chunks.
- **Fix (2):** BatchNorm layers kept in eval mode (weights still trained). The validation SDR now
  rises smoothly, but only by +0.06 dB, and plateaus at lr 1e-5 (3).
- **Conclusion:** fine tuning did **not** improve the test score on phone audio
  (9.25 vs 9.26 dB) and degraded clean audio by 0.8 dB (forgetting). lr 1e-4 is too large.
  Likely reasons: only 84 clips of 7 s for 16.7 M parameters; the degradation is mild, and
  the model is already robust to it; the L1 spectrogram loss is not the SDR. Not tested:
  stronger degradations, more data (full MUSDB18), freezing early layers, a time-domain or
  SDR loss, and several seeds.

## Hardware and software
Intel Core i7-10870H (8 cores / 16 threads, 2.2 GHz base), 7.7 GB RAM (WSL2),
NVIDIA GeForce RTX 2060 (6 GB). Python 3.12, PyTorch 2.15 (CUDA 13).
Timings depend on the laptop being plugged in: the same 3000-step run took 1074 s on
battery and 280 s plugged in. fp16 autocast made a step 2.6x faster (0.36 s to 0.14 s).

## Audio examples
`my_models/results/audio/<clip>/<clean|phone>/`: mixture, true stems, and the vocals /
accompaniment estimated by each method (first 5.9 s of 2 test clips).
Generated models can be loaded in the UVR GUI (MDX-Net, Segment Size 256).

## Reproduce
```bash
# UVR v5.6 is cloned in uvr/ultimatevocalremovergui (git-ignored); apt: ffmpeg python3-tk
cd uvr && uv sync
cd my_models && export PYTHONPATH=.
uv run --project .. python 0_download_data.py        # MUSDB18-7 (147 MB)
uv run --project .. python 1_create_benchmark_model.py
uv run --project .. python 2_evaluate_benchmark.py
uv run --project .. python 3_train_small_nn.py --name small_nn_noremix --no-remix
uv run --project .. python 5_degrade_data.py
# download UVR-MDX-NET-Inst_HQ_3.onnx into ultimatevocalremovergui/models/MDX_Net_Models/
uv run --project .. python 4_evaluate_pretrained.py
uv run --project .. python 6_finetune.py --name ft_lr1e-5_2000steps --lr 1e-5 --steps 2000
uv run --project .. python 8_final_table.py
uv run --project .. python 7_make_audio_examples.py ft_lr1e-5_2000steps
```
To run the GUI on Linux with recent libraries, three small fixes are needed in the
(git-ignored) UVR clone: lowercase symlinks for the fonts (`gui_data/fonts/centurygothic/*.TTF` -> `*.ttf`),
`Image.ANTIALIAS` -> `Image.LANCZOS` (Pillow >= 10), and `self.winfo_width()` -> `self.main_window_width`
at the banner loading line of `UVR.py` (the window is still withdrawn there, so its width is 1 px).

Dependencies differ from UVR's pinned `requirements.txt` (from 2022, not installable today);
`Dora` and `soundstretch` were dropped, they are not needed for MDX-Net.

## Literature
- Défossez et al., *Music Source Separation in the Waveform Domain* (Demucs, 2019) and
  Kim et al., *KUIELab-MDX-Net* (2021): MDX-Net architecture family used by UVR.
- Ioffe & Szegedy, *Batch Normalization* (2015): why running statistics break with tiny batches.
