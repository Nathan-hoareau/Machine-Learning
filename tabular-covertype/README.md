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
.venv/bin/python advanced.py   # advanced study -> figures/adv_*, results/adv_*.csv (~20 min)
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

## Advanced study (`advanced.py`)

Same split as above. Every choice is made on validation (or by cross-validation on
train + validation); the test set is only scored for the model selected in each section.

### Pre-processing: standardisation (`figures/adv_preprocessing.png`)

Validation accuracy, raw features vs standardised (mean 0, std 1 per feature):

| Model | Raw | Standardised |
|---|---|---|
| Logistic regression | 0.667 | **0.725** |
| MLP 512-512-256 | 0.943 | **0.957** |
| Random forest | 0.964 | 0.964 |
| k-NN (k=1) | **0.962** | 0.931 |

- Gradient-based models (logistic regression, MLP) need it: without it, elevation
  (~3000 m) dominates the 0/1 one-hot columns and the optimisation is badly conditioned.
- Trees are invariant to it: a split threshold does not care about the scale.
- **k-NN gets worse**: in the raw scale the Euclidean distance is dominated by elevation
  and the distances (m), which are the most informative features. Standardising gives
  the same weight to each of the 44 binary columns, which adds noise to the distance.
  So "always standardise" is not a rule: the scale is a hyperparameter of k-NN.
- `models.py` used the standardised k-NN (0.928 test); the raw k-NN is a better model.

### Feature engineering (`src/features.py`, `figures/adv_engineering_importance.png`)

13 new features built from domain knowledge: Euclidean distance to water, elevation of
the nearest water (`Elevation - Vertical_Distance_To_Hydrology`), sums and differences of
the distances to water / roads / fire points, mean hill shade, aspect as sin/cos (an
angle: 0° = 360°), soil and wilderness as a single index.

| Random forest | Val acc | Test acc | Test balanced acc | Fit time |
|---|---|---|---|---|
| 54 raw features | 0.964 | 0.963 | 0.924 | 13 s |
| 54 + 13 engineered | **0.973** | **0.973** | **0.942** | 25 s |

- **+1 point of accuracy, i.e. 26 % fewer errors**: the largest gain of the whole study,
  bigger than any hyperparameter tuning.
- `Elevation_Of_Hydrology` becomes the most important feature, ahead of elevation itself.
  `Soil_index` is 3rd: one integer is easier to split on than 40 binary columns.
- 10 of the 15 most important features are engineered ones.

### Feature selection (`figures/adv_selection.png`, `results/adv_feature_scores.csv`)

Random forest trained on the k best-ranked features only. Two rankings: mutual
information (a statistical score computed before any model) and the random forest's own
importance.

| k | 1 | 3 | 5 | 10 | 15 | 20 | 54 |
|---|---|---|---|---|---|---|---|
| Mutual information | 0.673 | 0.647 | 0.878 | 0.942 | 0.961 | 0.958 | 0.964 |
| Random forest importance | 0.673 | 0.839 | 0.939 | 0.955 | 0.959 | 0.961 | 0.964 |

- Elevation alone gives 0.673.
- **15 features out of 54 keep 99.7 % of the accuracy** (0.961 vs 0.964), and the model
  trains faster.
- The model-based ranking is better for small k (0.939 vs 0.878 at k=5): mutual
  information scores each feature alone, so it ranks binary columns like
  `Wilderness_Area_3` high, although they add little once elevation is known. The
  forest's ranking takes interactions into account and picks the distances instead.

### Grid search (`figures/adv_grid.png`)

Random forest (50 trees), 5 x 3 grid on `max_features` x `min_samples_leaf`, scored on
the fixed validation set (`GridSearchCV` with `PredefinedSplit`), ~2 min.

- Best: `max_features=0.7`, `min_samples_leaf=1` (val 0.9637 with 50 trees). With 100
  trees: val 0.965, test 0.964, i.e. +0.1 point over the setting of `models.py`.
- `sqrt` (the sklearn default) is clearly worse (0.948): with many useless binary
  columns, trying only 7 features per split often misses elevation.
- Bigger leaves (`min_samples_leaf=5`) lose 1 point: here, regularising the trees hurts.
  The ensemble already handles the variance.

### Bayesian search with Optuna (`figures/adv_optuna.png`)

20 trials of the TPE sampler on the MLP: width, number of layers, learning rate, batch
size, weight decay. 15 epochs per trial, ~5 min. The search learns which regions are good
and samples them more (trials 12-19 are all above 0.935).

- Best: 4 layers of 512, lr 0.0057, batch 512, almost no weight decay.
- Retrained 30 epochs: **val 0.965, test 0.965, balanced 0.943**. It is better than the
  hand-tuned MLP (0.956) and slightly better than the random forest (0.963), for 3.3 MB
  (824k parameters) instead of 474 MB.
- The validation score is still optimistic because the best epoch is chosen on it, but
  the test score confirms it.

### CatBoost

Gradient boosting (ordered boosting, symmetric trees), lr 0.3, up to 2000 iterations
with early stopping on validation.

| Depth | Train acc | Val acc | Fit time |
|---|---|---|---|
| 6 | 0.961 | 0.940 | 52 s |
| 8 | 0.987 | 0.956 | 104 s |
| 10 | 0.999 | **0.961** | 180 s |

- Depth 10 selected: **test 0.960**, balanced 0.929. Much better than sklearn's HGB of
  `models.py` (0.860), but still below the random forest.
- Early stopping never triggered (2000 iterations used): the models were still improving.
  More iterations would probably close the gap, at a higher training time.

### Cross-validation (`figures/adv_cv.png`, `results/adv_cv.csv`)

5-fold stratified cross-validation on train + validation (464,809 samples):

| Model | CV accuracy (mean ± std) | CV balanced accuracy |
|---|---|---|
| Random forest | **0.9649 ± 0.0009** | 0.926 ± 0.004 |
| Extra trees | 0.9492 ± 0.0007 | 0.901 ± 0.003 |
| k-NN (k=1, standardised) | 0.9314 ± 0.0008 | 0.881 ± 0.003 |
| Decision tree (depth 30) | 0.9312 ± 0.0006 | 0.884 ± 0.001 |
| Logistic regression | 0.7243 ± 0.0020 | 0.509 ± 0.003 |

- The standard deviation is below 0.1 point: with this many samples, one fixed
  validation set is reliable. It confirms the choice made in `models.py` of a single
  split.
- The ranking is the same as on the test set. The gap between the random forest and
  the next model (1.6 points) is about 17 times the noise. k-NN and the single tree are
  tied (0.931 both), as on the test set.
- The CV scores match the test scores (random forest: 0.965 CV vs 0.963 test): no sign
  of overfitting to the validation set.

## Conclusions

- **Best test accuracy:** random forest with engineered features, **0.973 test accuracy**
  (0.942 balanced). Feature engineering helped more than any tuning.
- **Best on raw features:** the Optuna-tuned MLP (0.965 test, 3.3 MB) and the random
  forest (0.963-0.964 test, 474 MB), confirmed by 5-fold cross-validation (0.965 ± 0.001).
- **Best deployable model:** the MLP, 140 times smaller than the forest for the same
  accuracy.
- **Expected precision on unseen data:** about 96-97 % accuracy on cells from the same
  forest. The precision is lower on the rare classes (Aspen, Cottonwood/Willow).
- **Limit:** the train/test split is random, so neighbouring cells can be in both sets.
  On a geographically different forest, the score would likely be lower.

**Next steps:**
- Combine the engineered features with the tuned MLP and CatBoost.
- Train CatBoost longer (it had not converged).
- Use class weights for the rare classes.
- Try a spatial split.
