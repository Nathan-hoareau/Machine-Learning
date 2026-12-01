from dataclasses import replace
from src.config import Config
from train import run

GRID = ([(bs, lr) for bs in (32, 64, 128, 256, 512) for lr in (1.6e-2, 3.2e-2)]
        + [(1024, lr) for lr in (2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)])

for bs, lr in GRID:
    run(replace(Config(), experiment=f"bs{bs}_lr{lr:g}", batch_size=bs, lr=lr))