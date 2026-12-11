# 2.6 Clustering on the Fashion-MNIST dataset

## Objective

**Unsupervised learning (clustering).** We group the images of clothes into k = 10 clusters
without using the labels. The labels are only used afterwards, to measure how well the
clusters match the true classes.

- **Samples:** 70,000 grayscale images of 28 x 28 pixels.
  - The original 60,000 train and 10,000 test images are merged, since no label is used
    for fitting.
  - The dataset is balanced: 7,000 images per class.
- **Input features:** 784 values, the pixel intensities rescaled from [0, 255] to [0, 1].
- **Output:** a cluster index for each image.
- **Classes used for evaluation (10):** T-shirt/top, Trouser, Pullover, Dress, Coat,
  Sandal, Shirt, Sneaker, Bag, Ankle boot.

## How to run

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python clustering.py   # ~5 min on an Apple M4 Pro -> figures/, results/
```

The dataset is downloaded automatically from the Zalando Research GitHub repository
into `data/`.

## Method

Pipeline: **representation (embedding or dimensionality reduction) → clustering algorithm →
comparison with the true classes.**

**Representations compared:**

| Representation | Dimension | Distance |
|---|---|---|
| Raw pixels | 784 | Euclidean |
| Raw pixels, L2-normalised | 784 | Euclidean on unit vectors, equivalent to the **cosine** distance |
| PCA | 50 | Euclidean. Keeps 86.3 % of the variance (`figures/pca_explained_variance.png`) |
| UMAP on PCA-50 | 10 | Non-linear: 15 neighbours, min_dist = 0 |

**Algorithms compared:**
- **k-means:** spherical clusters of similar size.
- **Gaussian mixture (GMM)**, full covariance: elliptic clusters.
- **Agglomerative clustering (Ward):** run on a random subsample of 10,000 images, because
  it needs O(n²) memory.
- **HDBSCAN:** density-based. It chooses the number of clusters itself.

**Scores:**
- **NMI** (normalized mutual information) and **ARI** (adjusted Rand index): 1 means the
  clusters are identical to the classes, 0 means they are as good as random.
- **Matched accuracy:** the accuracy after the best one-to-one assignment of clusters to
  classes (Hungarian algorithm).
- **Silhouette:** it does not use the labels, so it is the only one of these scores usable
  in a real unsupervised setting. It is computed in each representation's own space, so it
  cannot be compared across representations.

## Results (`results/scores.csv`, `figures/scores.png`)

All scores are computed on the 70,000 images, except for the agglomerative clustering
(10,000-image subsample). There is no train/test split: the labels are never used for
fitting.

| Representation | Algorithm | NMI | ARI | Matched acc. | Time (s) |
|---|---|---|---|---|---|
| raw pixels (784) | k-means | 0.512 | 0.349 | 0.476 | 4.4 |
| raw pixels, cosine | k-means | 0.607 | 0.413 | 0.530 | 2.9 |
| PCA (50) | k-means | 0.512 | 0.348 | 0.476 | 0.5 |
| PCA (50) | GMM | 0.581 | 0.374 | 0.500 | 4.6 |
| PCA (50) | Ward (10k) | 0.567 | 0.384 | 0.518 | 1.2 |
| UMAP (10) | k-means | 0.635 | 0.459 | 0.554 | 27.2 |
| UMAP (10) | Ward (10k) | 0.636 | 0.461 | 0.591 | 0.7 (+ UMAP) |
| **UMAP (10)** | **GMM** | **0.654** | **0.494** | **0.588** | 27.3 |
| UMAP (10) | HDBSCAN | 0.621 | 0.304 | 0.386 | 41.0 |

Times include the PCA and UMAP steps, except for the Ward rows. UMAP alone takes about 27 s
(41 s on a first run). The scores are identical from one run to the next, because
everything is seeded.

## Discussion

- **The representation matters more than the algorithm.**
  - With k-means, going from pixels to UMAP raises the NMI from 0.51 to 0.64.
  - On the same representation, changing the algorithm changes the NMI by about 0.02 to 0.07.
- **PCA alone changes nothing for k-means** (NMI 0.512 in both cases).
  - PCA is a rotation followed by dropping low-variance directions, so Euclidean distances
    are almost preserved.
  - It only makes the clustering about 8 times faster (4.4 s → 0.5 s).
- **The metric matters.**
  - Normalising the vectors (cosine distance) improves k-means on pixels: NMI 0.512 → 0.607.
  - The cosine distance ignores the overall brightness of an image (a dark coat vs a light
    coat) and keeps its shape, which is what defines the class.
- **The non-linear embedding (UMAP) helps the most.**
  - The classes lie on curved manifolds in pixel space. UMAP keeps the local neighbourhoods
    and separates these groups (`figures/umap_2d.png`). This figure uses a separate 2D UMAP,
    only for visualisation: the clustering itself is done in the 10D UMAP.
  - The best result is GMM on UMAP: NMI 0.654, ARI 0.494, 58.8 % matched accuracy.
  - A GMM beats k-means here because the UMAP groups are elongated, not spherical.
  - Ward on UMAP has a slightly higher matched accuracy (0.591), but it is computed on a
    10,000-image subsample only, so it is not directly comparable.
- **HDBSCAN finds only 4 clusters** (with min_cluster_size = 500):
  - trousers;
  - bags;
  - footwear (sandals, sneakers and boots together);
  - all the other clothes (tops, shirts, pullovers, coats and dresses together).

  Its NMI is still good (0.62), because these 4 groups are real and well separated, but its
  ARI and matched accuracy are low, because it merges classes. It is an interesting
  unsuccessful trial: **without labels, the "natural" structure of the data is 4 groups,
  not 10.**
- **Choosing k without labels** (`figures/k_selection.png`):
  - The inertia (elbow method) decreases smoothly, with no clear elbow.
  - The silhouette is highest at k = 2-4.
  - The NMI with the true classes rises until k ≈ 7, then stays between 0.50 and 0.55
    (maximum 0.554 at k = 15).
  - So the label-free criteria would not have chosen k = 10, which is consistent with the
    HDBSCAN result.

### Which classes are found (`figures/contingency_best.png`, `figures/cluster_examples.png`)

- **Well isolated:**
  - **Trouser**: one cluster that is 100 % trousers.
  - **Bag**: split into two clusters that are 95-98 % bags. The example images show two
    shapes: tall bags with a handle, and flat, wide bags (clutches).
- **Mixed:**
  - **Pullover, Coat and Shirt**: long sleeves and a similar silhouette at 28 x 28 pixels.
    No cluster has Shirt as its majority class.
  - **Sandals** are split by shape:
    - high-heeled sandals go with the ankle boots;
    - flat sandals go with the sneakers.

    The clustering groups shoes by **silhouette**, not by category.
  - **T-shirt and Dress**: partly merged.
- **This is consistent with intuition:** the confused classes are the ones a human would
  also hesitate on with such small images. The same pairs are the hardest ones for
  supervised classifiers on Fashion-MNIST.

## Conclusions

- The best clustering (UMAP + GMM) recovers the classes only partially: **NMI 0.65,
  ARI 0.49**. About 59 % of the images are in a cluster that matches their class.
- **What matters most:**
  1. the representation (non-linear embedding with UMAP);
  2. the metric (cosine is better than Euclidean on raw pixels);
  3. the algorithm, which matters much less.
- The pixel space separates silhouettes (trousers, bags, shoes, tops), not the fine
  categories. Splitting shirt, pullover and coat would need features that describe texture
  and details. For example, the features of a CNN pretrained on images could be used as
  the embedding. This is a possible next step.
- **In practice,** this clustering could be used to pre-sort a catalogue into 4 to 6
  coarse families, not to replace a supervised classifier for the 10 classes.
