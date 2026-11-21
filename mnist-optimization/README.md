# Exercise 2.2 - Training time optimization on MNIST

**Objective**: reach 0.97 test accuracy on MNIST as fast as possible
(data loading + optimization time), and measure the effect of each
optimization on training and inference time.

## Structure

```
train.py   reference training
prepare_data.py     creates data/*.npy from MNIST
check_gpu.py        checks that PyTorch sees the GPU
src/                config, data loading, model, training loop, evaluation
results/            measurements of each experiment
```

## Installation (uv)

Run from the `mnist-optimization/` folder.

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install numpy matplotlib pandas
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Usage

```powershell
python check_gpu.py
python prepare_data.py
python train.py
```
