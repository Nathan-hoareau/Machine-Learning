# Launch Instructions

## 1. Create and activate the environment

``` bash
py -3.12 -m venv .venv
source .venv\Scripts\activate
```

## 2. Install PyTorch with CUDA support

``` bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```
## 3. Install the other dependencies

``` bash
python -m pip install numpy matplotlib pandas scikit-learn tqdm
```

## 4. Check the GPU

``` bash
python check_gpu.py
```

## 5. Run training

``` bash
python train.py
```

MNIST is downloaded automatically if it is not already present.

## Note

Run these commands from the project root with the virtual environment
activated. The first data loading may take longer because of the initial
download.
