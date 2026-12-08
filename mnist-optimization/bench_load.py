import statistics
import time
import torch

from src.config import DEVICE
from src.data_loader import load_data
from src.utils import sync


def once(as_uint8: bool) -> float:
    sync(DEVICE)
    t0 = time.perf_counter()
    tensors = load_data(5000, as_uint8=as_uint8)
    tensors = [t.to(DEVICE) for t in tensors]
    if as_uint8:
        tensors = [t.float().div_(255) if t.dtype == torch.uint8 else t for t in tensors]
    sync(DEVICE)
    return time.perf_counter() - t0


torch.zeros(1, device=DEVICE)
times = {False: [], True: []}
for _ in range(10):
    for as_uint8 in (False, True):
        times[as_uint8].append(once(as_uint8))

print(f"float32 CPU puis transfert : {statistics.median(times[False]):.3f} s (médiane de 10)")
print(f"uint8 puis conversion GPU   : {statistics.median(times[True]):.3f} s (médiane de 10)")