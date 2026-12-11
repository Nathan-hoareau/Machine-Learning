"""Scoring of vocal-removal models: Signal to Distortion Ratio (SDR).

SDR = 10 * log10( ||reference||^2 / ||reference - estimate||^2 )   [dB]
The higher, the closer the estimate is to the true stem. 0 dB means the error
has as much energy as the signal itself; +10 dB means the error is 10x weaker.
It is computed on the waveform (both channels together), per clip.
"""

from pathlib import Path

import numpy as np
import torch

from src.data_preparation import load
from src.spectrograms import (
    DIM_F,
    N_SAMPLES_IN_CHUNK,
    N_SAMPLES_IN_WINDOW,
    istft,
    stft,
)


def sdr(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1e-8):
    """SDR in dB of two waveforms of identical shape."""
    signal_energy = (reference**2).sum()
    error_energy = ((reference - estimate) ** 2).sum()
    return float(10 * torch.log10((signal_energy + eps) / (error_energy + eps)))


@torch.no_grad()
def separate_chunk(
    model,
    mixture: torch.Tensor,
    device: str = "cpu",
    n_fft: int = N_SAMPLES_IN_WINDOW,
    dim_f: int = DIM_F,
    primary: str = "vocals",
    compensate: float = 1.0,
):
    """mixture: [2, N_SAMPLES_IN_CHUNK] -> estimated vocals, same shape.

    primary: which stem the model outputs. UVR's Inst_HQ_3 outputs the
    *instrumental*; the vocals are then mixture - instrumental, as in UVR.
    compensate: UVR multiplies the primary stem by this factor.
    """
    model = model.to(device).eval()
    mixture = mixture[None].to(device)
    out = istft(model(stft(mixture, n_fft, dim_f)), n_fft)[:, :, : mixture.shape[2]]
    out = out * compensate
    vocals = out if primary == "vocals" else mixture - out
    return vocals[0].cpu()


def evaluate(model, clips, device: str = "cpu", **separate_kwargs):
    """SDR of the vocals and of the accompaniment, on every clip of `clips`
    (a folder containing clip folders, or a list of clip folders).

    Each 7 s clip is scored on its first 5.9 s chunk (= one UVR segment).
    The accompaniment estimate is mixture - estimated vocals (as UVR does).
    Returns a dict of per-clip arrays; use .mean() / np.median() on them.
    """
    voc_sdr, acc_sdr = [], []
    clip_list = sorted(clips.iterdir()) if isinstance(clips, Path) else clips
    for clip in clip_list:
        mix = load(clip / "mixture.wav")[:, :N_SAMPLES_IN_CHUNK]
        voc = load(clip / "vocals.wav")[:, :N_SAMPLES_IN_CHUNK]
        acc = load(clip / "accompaniment.wav")[:, :N_SAMPLES_IN_CHUNK]
        est_voc = separate_chunk(model, mix, device, **separate_kwargs)
        voc_sdr.append(sdr(voc, est_voc))
        acc_sdr.append(sdr(acc, mix - est_voc))
    return {"vocals_sdr": np.array(voc_sdr), "accompaniment_sdr": np.array(acc_sdr)}
