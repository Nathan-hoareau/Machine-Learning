"""Step 3: train a small network from scratch to extract vocals, add it to UVR.

Usage (from uvr/my_models):
    PYTHONPATH=. uv run --project .. python 3_train_small_nn.py --name small_nn --steps 3000

Split: 84 train clips / 10 validation clips (taken from MUSDB train) / 50 test clips.
Validation SDR selects the best checkpoint; test SDR is computed once at the end.
Loss: L1 between predicted and true vocals spectrograms.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.data_preparation import TEST_DIR, TRAIN_DIR, load, make_batch
from src.evaluation import evaluate
from src.model_saving import MDX_DIR, export_onnx, install_in_uvr
from src.small_nn import SmallMaskNet
from src.spectrograms import stft

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--name", default="small_nn")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden", type=int, default=16)
p.add_argument("--no-remix", action="store_true", help="disable data augmentation")
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-install", action="store_true")
args = p.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
device = "cuda"

clip_dirs = sorted(TRAIN_DIR.iterdir())
val_dirs, train_dirs = clip_dirs[:10], clip_dirs[10:]  # fixed split


def load_clip_list(dirs):
    return [(load(d / "vocals.wav"), load(d / "accompaniment.wav")) for d in dirs]


train_clips = load_clip_list(train_dirs)
model = SmallMaskNet(hidden=args.hidden).to(device)
n_params = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
# mixed precision (fp16): 2.6x faster per step on this GPU; the scaler avoids fp16 gradient underflow
scaler = torch.amp.GradScaler()
print(f"{args.name}: {n_params} parameters, {len(train_dirs)} train / {len(val_dirs)} val clips")

history, best_val, best_state = [], -1e9, None
start = time.perf_counter()
run_loss = 0.0
for step in range(1, args.steps + 1):
    model.train()
    mix, voc = make_batch(train_clips, args.batch_size, remix=not args.no_remix)
    mix_spec, voc_spec = stft(mix.to(device)), stft(voc.to(device))
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(mix_spec)
    loss = (prediction.float() - voc_spec).abs().mean()  # L1
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    run_loss += loss.item()
    if step % args.eval_every == 0 or step == args.steps:
        val = evaluate(model, val_dirs, device)["vocals_sdr"].mean()
        entry = dict(step=step, train_loss=run_loss / args.eval_every, val_vocals_sdr=float(val),
                     elapsed_s=time.perf_counter() - start)
        history.append(entry)
        print(entry)
        run_loss = 0.0
        if val > best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
test = evaluate(model, TEST_DIR, device)
result = dict(
    args=vars(args), n_params=n_params, best_val_vocals_sdr=float(best_val),
    test_vocals_sdr=float(test["vocals_sdr"].mean()),
    test_accompaniment_sdr=float(test["accompaniment_sdr"].mean()),
    train_time_s=time.perf_counter() - start, history=history,
)
print({k: v for k, v in result.items() if k != "history"})
(RESULTS / f"{args.name}.json").write_text(json.dumps(result, indent=2))
torch.save(best_state, RESULTS / f"{args.name}.pt")
if not args.no_install:
    out = MDX_DIR / f"{args.name}.onnx"
    export_onnx(model, out)
    install_in_uvr(out)
