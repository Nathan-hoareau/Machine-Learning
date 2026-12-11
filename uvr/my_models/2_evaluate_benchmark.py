"""Step 2: SDR (dB) of the reference points, on the 50 MUSDB18-7 test clips.

Usage (from uvr/my_models):  PYTHONPATH=. uv run --project .. python 2_evaluate_benchmark.py

Three "models", none of them trained:
  - identity: vocals = mixture (removes nothing)
  - zero:     vocals = 0       (removes everything)
  - centre:   vocals = (L+R)/2 (the benchmark added to UVR in step 1)
"""

import torch

from src.data_preparation import TEST_DIR
from src.evaluation import evaluate


class Identity(torch.nn.Module):
    def forward(self, s):
        return s


class Zero(torch.nn.Module):
    def forward(self, s):
        return torch.zeros_like(s)


class CentreChannel(torch.nn.Module):
    def forward(self, s):
        mid = (s[:, 0:2] + s[:, 2:4]) / 2
        return torch.cat([mid, mid], dim=1)


if __name__ == "__main__":
    print(f"{'model':10s} {'vocals SDR (dB)':>16s} {'accomp. SDR (dB)':>17s}   [test, mean over 50 clips]")
    for name, model in [("identity", Identity()), ("zero", Zero()), ("centre", CentreChannel())]:
        r = evaluate(model, TEST_DIR)
        print(f"{name:10s} {r['vocals_sdr'].mean():16.2f} {r['accompaniment_sdr'].mean():17.2f}")
