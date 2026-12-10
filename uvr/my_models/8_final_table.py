"""Step 8: final comparison of all models on the 50 test clips (clean and phone).

Usage (from uvr/my_models):  PYTHONPATH=. uv run --project .. python 8_final_table.py
Writes results/final_table.csv and results/final_sdr.png.
All scores are TEST scores (50 clips, first 5.9 s chunk of each), in dB.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data_preparation import PHONE_TEST_DIR, TEST_DIR
from src.evaluation import evaluate
from src.pretrained import load_uvr_model
from src.small_nn import SmallMaskNet

HERE = Path(__file__).resolve().parent / "results"


class CentreChannel(torch.nn.Module):
    def forward(self, s):
        mid = (s[:, 0:2] + s[:, 2:4]) / 2
        return torch.cat([mid, mid], dim=1)


small = SmallMaskNet()
small.load_state_dict(torch.load(HERE / "small_nn_noremix.pt"))
pre, s = load_uvr_model("UVR-MDX-NET-Inst_HQ_3")
ft, _ = load_uvr_model("UVR-MDX-NET-Inst_HQ_3")
ft.load_state_dict(torch.load(HERE / "ft_lr1e-5_2000steps.pt"))
uvr_kw = dict(n_fft=s["mdx_n_fft_scale_set"], dim_f=s["mdx_dim_f_set"],
              primary="instrumental", compensate=s["compensate"])
models = [
    ("benchmark (centre channel)", CentreChannel(), {}, "0"),
    ("small net from scratch", small, {}, f"{sum(p.numel() for p in small.parameters())}"),
    ("UVR pre-trained HQ_3", pre, uvr_kw, "16.7M"),
    ("HQ_3 fine-tuned on phone audio", ft, uvr_kw, "16.7M"),
]
rows = []
for name, model, kw, n_params in models:
    row = {"model": name, "params": n_params}
    for kind, d in [("clean", TEST_DIR), ("phone", PHONE_TEST_DIR)]:
        r = evaluate(model, d, device="cuda", **kw)
        for stem in ("vocals", "accompaniment"):
            sdrs = r[f"{stem}_sdr"]
            row[f"{kind}_{stem}_mean"] = round(float(sdrs.mean()), 2)
            row[f"{kind}_{stem}_std_error"] = round(float(sdrs.std(ddof=1) / np.sqrt(len(sdrs))), 2)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(HERE / "final_table.csv", index=False)
print(df.to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, kind in zip(axes, ["clean", "phone"]):
    x = np.arange(len(df))
    for i, stem in enumerate(["vocals", "accompaniment"]):
        ax.bar(x + (i - 0.5) * 0.38, df[f"{kind}_{stem}_mean"], 0.38,
               yerr=df[f"{kind}_{stem}_std_error"], label=stem, capsize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, ["benchmark", "small net", "HQ_3", "HQ_3 fine-tuned"], rotation=20)
    ax.set_title(f"Test audio: {kind} (50 clips, mean ± s.e.)")
    ax.set_xlabel("model")
axes[0].set_ylabel("SDR (dB), higher is better")
axes[0].legend()
plt.tight_layout()
plt.savefig(HERE / "final_sdr.png", dpi=150)
