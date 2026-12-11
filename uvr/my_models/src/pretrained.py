"""Load a pre-trained UVR MDX-Net .onnx model as a trainable PyTorch module."""

import json

import onnx
import torch
from onnx2pytorch import ConvertModel

from src.model_saving import MDX_DIR, uvr_hash


def load_uvr_model(name: str):
    """Returns (pytorch_model, uvr_settings). Weights are the ONNX initializers."""
    path = MDX_DIR / f"{name}.onnx"
    settings = load_settings_from_hash(path)
    # experimental=True lets onnx2pytorch handle a dynamic batch dimension
    model = ConvertModel(onnx.load(str(path)), experimental=True)
    return model, settings


def load_settings_from_hash(path):
    own = MDX_DIR / "model_data" / f"{uvr_hash(path)}.json"
    if own.exists():
        return json.loads(own.read_text())
    shared = json.loads((MDX_DIR / "model_data" / "model_data.json").read_text())
    return shared[uvr_hash(path)]
