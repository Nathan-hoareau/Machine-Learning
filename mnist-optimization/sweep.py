from dataclasses import replace
from itertools import product

from src.config import Config
from train import run

BATCH_SIZES = [32, 64, 128, 256, 512]
LRS = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3]

for bs, lr in product(BATCH_SIZES, LRS):
    run(replace(Config(), experiment=f"bs{bs}_lr{lr:g}", batch_size=bs, lr=lr))