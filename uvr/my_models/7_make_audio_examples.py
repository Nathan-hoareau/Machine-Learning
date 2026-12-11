"""Step 7: audio examples to listen to and compare the approaches.

Usage (from uvr/my_models):
    PYTHONPATH=. uv run --project .. python 7_make_audio_examples.py [finetuned_name]

For 2 test clips, on the clean and on the phone-degraded version, writes in
results/audio/<clip>/<clean|phone>/ : mixture, true vocals / accompaniment, and
the vocals + accompaniment estimated by each method (first 5.9 s chunk, 44.1 kHz).
Methods: benchmark (centre channel), small_nn (trained from scratch), pretrained
UVR-MDX-NET-Inst_HQ_3, and optionally the fine-tuned model.
"""

import sys
from pathlib import Path

import soundfile as sf
import torch

from src.data_preparation import PHONE_TEST_DIR, TEST_DIR, load
from src.evaluation import sdr, separate_chunk
from src.pretrained import load_uvr_model
from src.small_nn import SmallMaskNet
from src.spectrograms import N_SAMPLES_IN_CHUNK

OUT = Path(__file__).resolve().parent / "results" / "audio"
CLIPS = ["AM Contra - Heart Peripheral", "Punkdisco - Oral Hygiene"]
HERE = Path(__file__).resolve().parent / "results"


class CentreChannel(torch.nn.Module):
    def forward(self, s):
        mid = (s[:, 0:2] + s[:, 2:4]) / 2
        return torch.cat([mid, mid], dim=1)


small = SmallMaskNet()
small.load_state_dict(torch.load(HERE / "small_nn_noremix.pt"))
pre, s = load_uvr_model("UVR-MDX-NET-Inst_HQ_3")
uvr_kw = dict(n_fft=s["mdx_n_fft_scale_set"], dim_f=s["mdx_dim_f_set"],
              primary="instrumental", compensate=s["compensate"])
methods = {"benchmark": (CentreChannel(), {}), "small_nn": (small, {}),
           "pretrained_HQ3": (pre, uvr_kw)}
if len(sys.argv) > 1:
    ft, _ = load_uvr_model("UVR-MDX-NET-Inst_HQ_3")
    ft.load_state_dict(torch.load(HERE / f"{sys.argv[1]}.pt"))
    methods["finetuned"] = (ft, uvr_kw)

for clip in CLIPS:
    for kind, root in [("clean", TEST_DIR), ("phone", PHONE_TEST_DIR)]:
        d = root / clip
        out = OUT / clip / kind
        out.mkdir(parents=True, exist_ok=True)
        mix, voc, acc = [load(d / f"{n}.wav")[:, :N_SAMPLES_IN_CHUNK]
                         for n in ("mixture", "vocals", "accompaniment")]
        for name, wave in [("mixture", mix), ("true_vocals", voc), ("true_accompaniment", acc)]:
            sf.write(out / f"{name}.wav", wave.T.numpy(), 44100)
        for name, (model, kw) in methods.items():
            est = separate_chunk(model, mix, "cuda", **kw)
            sf.write(out / f"{name}_vocals.wav", est.T.numpy(), 44100)
            sf.write(out / f"{name}_accompaniment.wav", (mix - est).T.numpy(), 44100)
            print(f"{clip} [{kind}] {name}: vocals SDR {sdr(voc, est):.2f} dB, "
                  f"accompaniment SDR {sdr(acc, mix - est):.2f} dB")
