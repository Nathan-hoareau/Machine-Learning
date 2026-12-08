import torch

def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
