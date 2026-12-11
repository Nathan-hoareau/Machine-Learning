# Model compression for Food-101 classification

Exercise 2.4 of the ML Tek5 project: find the **lightest** network that keeps a
score close to the state of the art on Food-101, and measure the size / accuracy
trade-off.

## Success criterion

I fix the criterion before running any experiment:

> Keep the test top-1 within **1 point** of the reference ResNet-50, with a file
> size **at most half** of its size.

With the measured reference (88.14% and 95.18 MB), this gives:

- test top-1 >= **87.14%**
- size <= **47.59 MB**

Only one of the tested methods passes the criterion, and it passes both
conditions at the same time (see the table).

## Model inputs and outputs

- **Input**: one RGB image, 224 x 224 pixels, normalised with the ImageNet mean
  and standard deviation.
- **Output**: 101 scores (logits). The predicted class is the index of the
  largest score. The classes are the 101 dishes of Food-101 (`apple_pie`,
  `baby_back_ribs`, ...).
- **Metrics**: top-1 and top-5, in percent of correctly classified images.

## Data and protocol

Food-101: 101,000 images, 1,000 per class.

| Split | Images | Use |
|---|---|---|
| train | 70,750 | learning, with augmentation |
| validation | 5,000 | best-epoch choice, no augmentation |
| test | 25,250 | **one single** evaluation, at the end, per method |

The 5,000 validation images come from the official train split, with a fixed
seed (`seed=0`). They only choose the epoch: the test set is never looked at
during tuning. This rule is what makes the numbers in the table comparable.

Warning: the `validation` split of the `ethz/food101` dataset on Hugging Face
**is** the official test set. Do not use it as validation.

Training augmentation: `RandomResizedCrop(224, scale=(0.35, 1.0))`, horizontal
flip, `TrivialAugmentWide`. At evaluation time: resize 256 then centre-crop 224.

## Installation

Create `requirements.txt` at the root of the project:

```text
# Python 3.12
# torch 2.2 is the first version that supports Python 3.12.
torch>=2.2
torchvision>=0.17
matplotlib>=3.8
```

Then install:

```bash
uv venv --python 3.12
.venv\Scripts\activate        # Windows
uv pip install -r requirements.txt
```

Torch with CUDA (Windows, GTX 1660 Ti):

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Steps

Each step writes its result to `results/<name>.json`, with the same keys
(`model`, `top1`, `top5`, `params_m`, `size_mb`, `latency_ms`, `device`). The
table and the figures are built from these files, with no manual copy.

| Step | Command | What it does |
|---|---|---|
| 1 | `python -m src.train` | fine-tune ResNet-50 (12 epochs), keep the best on validation |
| 1b | `python -m src.baseline` | evaluate the reference on the test set |
| 2 | `python -m src.quantize` | static int8 quantization (FX + calibration) |
| 3 | `python -m src.prune` | structured pruning 50% + 4 fine-tuning epochs |
| 3b | `python -m src.finetune` | 8 more fine-tuning epochs on the pruned model |
| 4 | `python -m src.distill` | distillation ResNet-50 -> ResNet-18 |
| 5 | `python -m src.plot_results` | markdown table + 2 figures in `results/figures/` |

## Results

| Method | Params (M) | Size (MB) | Test top-1 (%) | Test top-5 (%) | Latency (ms) | Device |
|---|---|---|---|---|---|---|
| ResNet-50 int8 | 23.71 | 24.30 | 87.69 | 97.75 | 33.47 | cpu |
| ResNet-18 distilled | 11.23 | 44.99 | 83.09 | 96.42 | 3.79 | cuda |
| ResNet-50 pruned 50% | 11.36 | 45.71 | 87.29 | 97.53 | 8.78 | cuda |
| ResNet-50 (reference) | 23.71 | 95.18 | 88.14 | 97.78 | 11.07 | cuda |

Size = serialisation of the weights on disk, in decimal MB (1 MB = 10^6 bytes).
Latency = median over 30 runs after 10 warm-up runs, batch of 1 image.

**Selected result: the ResNet-50 pruned to 50%.** 45.71 MB instead of 95.18 MB
(2.08x smaller) for 87.29% instead of 88.14% (-0.85 point). The criterion is
met.

### Size / accuracy trade-off

![Model size in MB on the x axis, test top-1 in % on the y axis](results/figures/size_vs_top1.png)

Red line: reference minus 1 point (87.14%). Green line: half the size
(47.59 MB). A good model must be above both lines and to the left of the green
one.

### Validation curves

![Epoch on the x axis, validation top-1 in % on the y axis](results/figures/val_curves.png)

## Discussion

**Why structured pruning and not simple pruning.** Setting weights to zero does
not shrink the file: the zeros stay inside the tensor. Here whole channels are
removed from the 1x1 -> 3x3 -> 1x1 layers of the Bottleneck blocks of `layer3`
and `layer4`, so the tensors really get smaller (23.71 M -> 11.36 M
parameters). The kept channels follow the L1 norm of the 3x3 filter (Li et al.,
2016): a filter close to zero carries little information.

**The cut breaks the network, fine-tuning repairs it.** Right after the cut, the
validation top-1 falls to 8.36% (random is 1%). This is not a bug: the BatchNorm
statistics no longer match the new activations. Fine-tuning recomputes them from
the first epoch and the score jumps to 71.04%. After 4 epochs, 80.68%: still 3
points below the reference, and the curve is still going up. A second cycle of
8 epochs (restarted learning rate, cosine) reaches 82.56% on validation and
87.29% on the test set.

**int8 quantization: good ratio, but CPU latency.** The weights go from 32 to 8
bits: 95.18 -> 24.30 MB (3.9x smaller) for only -0.45 point. The latency,
however, goes up to 33.47 ms, because the quantized model runs on CPU (the int8
operators of PyTorch target the CPU) and this machine has a CPU slower than its
GPU. The parameter count stays the one of the fp32 model: `count_params` reads
tensor shapes, and a quantized model stores its weights in packs, so it returns
about 0.

**Distillation: loses at equal budget.** The distilled ResNet-18 gets 83.09% for
44.99 MB, almost the same size as the pruned model but 4.2 points lower. Two
reasons. First, the teacher is only 0.85 point above the potential student, so
there is little margin to transfer. Second, the student is under-trained: it was
still gaining 0.4 point per epoch at the end of the 12 epochs, while its 11.23 M
parameters need more epochs than a large pre-trained network that we cut. A
useful conclusion for the discussion: at equal size, cutting a large network
that is already good beats training a small network, for a given epoch budget.

**Validation / test gap.** Validation gives 83.74% for the reference, the test
set 88.14%: a gap of 4.4 points. This gap is real and not a bug: the 5,000
images taken from the train split are not representative of the official test
set (their difficulty is higher). Consequence: I never compare a validation
score with a test score, and I only use the test set to compare the methods with
each other, all evaluated on exactly the same 25,250 images.

**Latencies are not comparable.** The values in the table cannot be compared
with each other: three rows are measured on GPU, the int8 row on CPU. This is
why the `Device` column exists. An honest speed comparison would require
measuring everything on the same device.

## Limits and next steps

- Quantize the **pruned** model: about 45.71 / 4 = 12 MB, with a score expected
  close to 87%. This would be the most interesting row of the table.
- Give the distilled student more epochs (or a stronger teacher) to see if
  distillation catches up with pruning.
- Measure all latencies on the same device, and with a batch of 8 images (closer
  to a real use than one image at a time).
- Try `keep_ratio = 0.3`: 7.91 M parameters and 31.91 MB, at the cost of a lower
  score.

## References

- Li, Kadav, Durdanovic, Samet, Graf. *Pruning Filters for Efficient ConvNets*,
  ICLR 2017.
- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network*, 2015.
- Nagel et al. *A White Paper on Neural Network Quantization*, 2021.
- Jacob et al. *Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference*, CVPR 2018.
- Bossard, Guillaumin, Van Gool. *Food-101 - Mining Discriminative Components
  with Random Forests*, ECCV 2014.

## Structure

```
2_4_model_compression/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py           # splits, transforms, DataLoader
│   ├── metrics.py        # params, size, top-1/top-5, latency
│   ├── train.py          # training + early stopping
│   ├── baseline.py       # reference evaluation
│   ├── quantize.py       # int8
│   ├── prune.py          # structured pruning + short fine-tuning
│   ├── finetune.py       # long fine-tuning of the pruned model
│   ├── distill.py        # distillation
│   └── plot_results.py   # table + figures
└── results/              # one JSON per methob, + figures/
```