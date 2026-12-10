"""Step 4: SDR (dB) of the pre-trained UVR-MDX-NET-Inst_HQ_3, before any fine-tuning,
on the clean test clips and on the degraded ("phone recording") test clips.

Usage (from uvr/my_models):  PYTHONPATH=. uv run --project .. python 4_evaluate_pretrained.py
"""

import json
from pathlib import Path

from src.data_preparation import PHONE_TEST_DIR, TEST_DIR
from src.evaluation import evaluate
from src.pretrained import load_uvr_model

model, s = load_uvr_model("UVR-MDX-NET-Inst_HQ_3")
kw = dict(
    n_fft=s["mdx_n_fft_scale_set"],
    dim_f=s["mdx_dim_f_set"],
    primary=s["primary_stem"].lower(),
    compensate=s["compensate"],
)
out = {}
for name, d in [("clean", TEST_DIR), ("phone", PHONE_TEST_DIR)]:
    r = evaluate(model, d, device="cuda", **kw)
    out[name] = {k: float(v.mean()) for k, v in r.items()}
    print(f"pretrained HQ_3, test {name}: vocals SDR {out[name]['vocals_sdr']:.2f} dB, "
          f"accompaniment SDR {out[name]['accompaniment_sdr']:.2f} dB")
Path("results/pretrained_baseline.json").write_text(json.dumps(out, indent=2))
