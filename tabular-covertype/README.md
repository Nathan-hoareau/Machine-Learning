# 2.5 Finding the best model on a tabular dataset (Covertype)

## Objective

Supervised **multi-class classification**: predict the dominant tree species (7 classes)
of a 30 m x 30 m forest cell in the Roosevelt National Forest (Colorado) from
cartographic features.

- **Samples:** 581,012 cells, no missing values.
- **Features (54):**
  - 10 numeric:
    - elevation (m)
    - aspect (degrees azimuth)
    - slope (degrees)
    - horizontal and vertical distance to water (m)
    - distance to roads (m)
    - distance to fire ignition points (m)
    - hill shade index at 9am, noon and 3pm (0-255)
  - 4 one-hot wilderness areas.
  - 40 one-hot soil types.
- **Output:** one class among Spruce/Fir, Lodgepole Pine, Ponderosa Pine,
  Cottonwood/Willow, Aspen, Douglas-fir, Krummholz.
- **Split** (stratified, seed 0, see `src/data.py`):
  - 60 % **train**: 348,607 samples.
  - 20 % **validation**: 116,202 samples, used for model selection.
  - 20 % **test**: 116,203 samples, scored once for the selected models only.

## How to run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python analysis.py   # dataset analysis -> figures/, results/analysis.txt
.venv/bin/python models.py     # model comparison -> figures/, results/*.csv (~10 min)
```

The dataset is downloaded automatically (`sklearn.datasets.fetch_covtype`) into `data/`.

**Hardware used:** Apple M4 Pro (14 CPU cores, 24 GB RAM). The MLP runs on the GPU
(MPS backend). Everything else runs on the CPU.

## Dataset analysis (`analysis.py`)

- **Strong class imbalance.**
  - Lodgepole Pine is 48.8 % of the samples and Spruce/Fir 36.5 %.
  - Cottonwood/Willow is only 0.47 % of the samples.
  - So a constant predictor already gets 0.49 accuracy. For this reason we also report
    **balanced accuracy** and **macro F1**.
- **The one-hot blocks are consistent.**
  - Every row has exactly one wilderness area and exactly one soil type.
  - Soil_Type_14 has fewer than 100 samples.
- **Elevation separates the classes, as intuition suggests**
  (`figures/elevation_per_class.png`):
  - Krummholz, the stunted trees found at the treeline, has a median elevation of 3363 m.
  - Spruce/Fir: 3146 m.
  - Lodgepole Pine: 2935 m.
  - Ponderosa Pine and Douglas-fir: about 2400 m.
  - Cottonwood/Willow, which grows along low rivers: 2231 m.
- **The correlations are consistent with the geometry of the terrain**
  (`figures/correlation_matrix.png`):
  - Hillshade_9am and Hillshade_3pm are strongly anti-correlated (-0.78). A slope lit
    in the morning faces east, so it is in shadow in the afternoon.
  - Aspect is correlated with Hillshade_3pm (+0.65) and Hillshade_9am (-0.58), because
    the shade index is computed from the aspect and the slope.
  - The horizontal and vertical distances to water are correlated (+0.61).
- **Outliers** (1.5 x IQR rule):
  - Up to 5.4 % of the values are flagged, for the vertical distance to water and the
    distance to fire points. These are real terrain values (long tails), not errors,
    so they are kept.
  - Hillshade_3pm = 0 in 1,338 rows. This is probably a placeholder for a missing
    value, but these rows are kept.

## Models compared (`models.py`)

Each configuration is fitted on the train set and scored on the validation set. The best
configuration of each family is then scored on the test set. Scale-sensitive models
(logistic regression, k-NN, MLP) get standardised inputs. Tree models use the raw
features.

| Family | Selected config | Train acc | Validation acc | **Test acc** | Test balanced acc | Test macro F1 | Training time (s) | Inference time (µs/sample) | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|
| Dummy (most frequent) | - | 0.488 | 0.488 | 0.488 | 0.143 | 0.094 | 0.0 | 0.003 | 0.0006 |
| Logistic regression | C=0.1 | 0.724 | 0.725 | 0.726 | 0.509 | 0.532 | 4.4 | 0.13 | 0.004 |
| Gradient boosting (HGB) | lr=0.1, 63 leaves, 300 iters | 0.882 | 0.861 | 0.860 | 0.714 | 0.725 | 150 | 24.5 | 15 |
| k-NN | k=1 | 1.000 | 0.931 | 0.928 | 0.877 | 0.878 | 0.07 | 100 | 78 |
| Decision tree | max_depth=30 | 0.997 | 0.930 | 0.929 | 0.884 | 0.888 | 2.9 | 0.21 | 4.7 |
| Extra trees | 100 trees | 1.000 | 0.948 | 0.947 | 0.900 | 0.918 | 4.8 | 6.4 | 2533 |
| MLP (PyTorch) | 512-512-256, BatchNorm, 30 epochs | 0.973 | 0.957 | 0.956 | 0.926 | 0.930 | 15.0 | 2.5 | 1.7 |
| **Random forest** | 100 trees, max_features=0.5 | 1.000 | 0.964 | **0.963** | 0.924 | **0.936** | 14.7 | 2.0 | 474 |

Full validation results for every configuration: `results/validation.csv`.

### Observations

- **Linear models are not enough.**
  - Logistic regression reaches 0.726 test accuracy.
  - The class boundaries are strongly non-linear: species live in elevation *bands*, and
    the soil type interacts with the elevation.
- **Overfitting of a single tree** (`figures/decision_tree_depth.png`):
  - The train accuracy goes up to 1.0 as the depth grows.
  - The validation accuracy stops improving at about 0.93 from depth 30.
  - The gap between the two is the variance of the tree.
- **Ensembles reduce this variance.**
  - The random forest gets the best test accuracy (0.963) even though its train
    accuracy is 1.0.
  - Using 50 % of the features at each split works better than sqrt(54) ≈ 7 features
    (validation 0.964 vs 0.949). A few features, mostly elevation, carry most of the
    information, so a split must be able to see them often.
- **Unsuccessful trials with gradient boosting (HGB).**
  - With 300 iterations it reached only 0.86: it is under-fitted. HGB builds one tree per
    class at each iteration, so it is slow here (150 s).
  - A more aggressive setting (learning rate 0.2, 255 leaves) **diverged**: validation
    0.54, barely better than the constant predictor.
  - A proper tuning (more iterations, early stopping) would likely improve it, but it is
    the most expensive model to train here.
- **The neural network is the best compromise.**
  - Test accuracy 0.956, only 0.007 below the random forest.
  - Size 1.7 MB instead of 474 MB, which is about 280 times smaller.
  - Inference time is of the same order.
  - The deeper and wider network (0.957) is better than 256-256 (0.925). The best epoch
    is selected on the validation set, so the MLP's validation score is slightly
    optimistic. Its test score (0.956) is the one to report.
  - Its inference time is measured on the GPU (MPS), while all the other models run on
    the CPU, so the times are not measured on the same hardware. Its size is the size
    of its float32 weights. For the other models, it is the size of the pickled model.
- **k-NN** reaches 0.928, but it stores the whole training set (78 MB) and is the slowest
  model at inference (100 µs per sample).
- **Remaining errors** (`figures/confusion_matrix_best.png`, random forest):
  - 15 % of Aspen samples are predicted as Lodgepole Pine.
  - 10 % of Cottonwood/Willow samples are predicted as Ponderosa Pine.
  - These are rare classes living at the same elevations as the confused species. This is
    why the balanced accuracy (0.924) is lower than the accuracy.

### Interpretability

- The permutation importance of the random forest (`figures/permutation_importance.png`)
  ranks the features as follows:
  1. Elevation
  2. Distance to roads
  3. Distance to fire points
  4. Distance to water
  5. Hillshade_Noon
- This matches the dataset analysis.
- **Caveat:** each one-hot column is shuffled on its own. So the effect of the soil type
  is split over 40 columns, and shuffling a column creates rows with zero or two soil
  types. The soil and wilderness importances are therefore underestimated. Shuffling a
  whole one-hot block at once would measure them better.
- Single trees and logistic regression are directly readable. A 100-tree forest and the
  MLP are not.

### Robustness (`figures/robustness_noise.png`, `results/robustness.csv`)

Gaussian noise is added to the numeric test features. Its standard deviation is
alpha × the feature's standard deviation. Test accuracy for each noise level:

| Model | alpha = 0 | alpha = 0.1 | alpha = 0.2 | alpha = 0.5 |
|---|---|---|---|---|
| Random forest | 0.963 | 0.889 | 0.808 | 0.665 |
| MLP | 0.956 | 0.904 | 0.822 | 0.652 |
| Extra trees | 0.947 | 0.903 | 0.839 | 0.731 |
| k-NN | 0.928 | 0.915 | 0.865 | 0.722 |
| Decision tree | 0.929 | 0.814 | 0.719 | 0.580 |

- The single tree is the most fragile, because its thresholds are sharp.
- Among the accurate models, k-NN and extra trees degrade the most slowly. Extra trees
  use random thresholds, so their decision boundaries are smoother.
- Logistic regression loses the least accuracy (0.726 → 0.632 at alpha = 0.5), because
  its decision boundaries are simple. It is robust, but it starts from a much lower
  score.
- Ensembles are much more robust than a single tree.

## Conclusions

- **Best test accuracy:** random forest (100 trees, max_features=0.5) with **0.963 test
  accuracy** and 0.936 test macro F1. It is quick to train (15 s) but heavy (474 MB).
- **Best deployable model:** the MLP, with 0.956 test accuracy for 1.7 MB. It is the one
  we would use on a constrained device.
- **Expected precision on unseen data:** about 96 % accuracy on cells from the same
  forest. The precision is lower on the rare classes (Aspen 83 %, Cottonwood/Willow 86 %
  recall).
- **Limit:** the train/test split is random, so neighbouring cells can be in both sets.
  On a geographically different forest, the score would likely be lower.

**Next steps:**
- Tune HGB properly (more iterations, early stopping).
- Use class weights for the rare classes.
- Try a spatial split.
- Engineer features, for example the Euclidean distance to water.
