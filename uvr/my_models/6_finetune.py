"""Step 6: fine-tune UVR-MDX-NET-Inst_HQ_3 on degraded ("phone recording") audio.

Usage (from uvr/my_models):
    PYTHONPATH=. uv run --project .. python -u 6_finetune.py --name ft_lr1e-5 --lr 1e-5 --steps 600

Starts from the pre-trained weights (16.7 M parameters), keeps training them on the
phone-degraded train clips with a small learning rate. The model outputs the
*instrumental* spectrogram, so the target is the degraded accompaniment (L1 loss).
Validation = 10 degraded clips taken from the train split (selects the checkpoint);
test = the 50 degraded test clips, and the 50 clean test clips (to see if the model
forgets the clean case). Test is scored once, at the end.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.data_preparation import (
    PHONE_TEST_DIR,
    PHONE_TRAIN_DIR,
    TEST_DIR,
    load,
    make_batch_stems,
)
from src.evaluation import evaluate
from src.model_saving import MDX_DIR, export_onnx, install_in_uvr
from src.pretrained import load_uvr_model
from src.spectrograms import stft

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--name", default="ft")
p.add_argument("--steps", type=int, default=600)
p.add_argument("--batch-size", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--remix", action="store_true", help="data augmentation by remixing stems")
p.add_argument("--update-bn", action="store_true",
               help="let BatchNorm update its running statistics (default: frozen)")
p.add_argument("--eval-every", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-install", action="store_true")
args = p.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
device = "cuda"

model, settings = load_uvr_model("UVR-MDX-NET-Inst_HQ_3")
model = model.to(device)
kw = dict(
    n_fft=settings["mdx_n_fft_scale_set"],
    dim_f=settings["mdx_dim_f_set"],
    primary="instrumental",
    compensate=settings["compensate"],
)

clip_dirs = sorted(PHONE_TRAIN_DIR.iterdir())
val_dirs, train_dirs = clip_dirs[:10], clip_dirs[10:]
train_clips = [(load(d / "vocals.wav"), load(d / "accompaniment.wav")) for d in train_dirs]
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
scaler = torch.amp.GradScaler()


def score(dirs):
    model.eval()
    return evaluate(model, dirs, device, **kw)


val0 = float(score(val_dirs)["vocals_sdr"].mean())
print(f"step 0: val vocals SDR {val0:.2f} dB", flush=True)
history = [dict(step=0, val_vocals_sdr=val0)]
best_val, best_state = val0, {k: v.detach().clone() for k, v in model.state_dict().items()}
start, run_loss = time.perf_counter(), 0.0
for step in range(1, args.steps + 1):
    model.train()
    if not args.update_bn:
        # With batches of 2 clips, BatchNorm would overwrite the pre-trained running
        # statistics with noisy ones. Keep those layers in eval mode (weights still train).
        for module in model.modules():
            if "BatchNorm" in type(module).__name__:
                module.eval()
    mix, _, acc = make_batch_stems(train_clips, args.batch_size, remix=args.remix)
    mix_spec = stft(mix.to(device), kw["n_fft"], kw["dim_f"])
    acc_spec = stft(acc.to(device), kw["n_fft"], kw["dim_f"])
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(mix_spec)
    loss = (prediction.float() - acc_spec).abs().mean()
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    run_loss += loss.item()
    if step % args.eval_every == 0 or step == args.steps:
        val = float(score(val_dirs)["vocals_sdr"].mean())
        entry = dict(step=step, train_loss=run_loss / args.eval_every, val_vocals_sdr=val,
                     elapsed_s=time.perf_counter() - start)
        history.append(entry)
        print(entry, flush=True)
        run_loss = 0.0
        if val > best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
phone, clean = score(PHONE_TEST_DIR), score(TEST_DIR)
result = dict(
    args=vars(args), best_val_vocals_sdr=best_val, train_time_s=time.perf_counter() - start,
    test_phone_vocals_sdr=float(phone["vocals_sdr"].mean()),
    test_phone_accompaniment_sdr=float(phone["accompaniment_sdr"].mean()),
    test_clean_vocals_sdr=float(clean["vocals_sdr"].mean()),
    test_clean_accompaniment_sdr=float(clean["accompaniment_sdr"].mean()),
    history=history,
)
print({k: v for k, v in result.items() if k != "history"}, flush=True)
(RESULTS / f"{args.name}.json").write_text(json.dumps(result, indent=2))
torch.save(best_state, RESULTS / f"{args.name}.pt")
if not args.no_install:
    out = MDX_DIR / f"{args.name}.onnx"
    export_onnx(model.cpu(), out, dim_f=settings["mdx_dim_f_set"])
    install_in_uvr(out, settings=settings)
