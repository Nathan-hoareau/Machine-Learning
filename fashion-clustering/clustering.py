"""Clustering of Fashion-MNIST, compared with the (unused) labels.

Pipeline: representation (embedding / dimensionality reduction) -> clustering algorithm
-> comparison of the clusters with the true classes.

Representations compared:
- raw pixels (784 dimensions, Euclidean distance)
- raw pixels L2-normalised (equivalent to the cosine distance for k-means)
- PCA, 50 components
- UMAP (non-linear, 10 dimensions), computed on the PCA-50 representation

Algorithms compared: k-means, Gaussian mixture (GMM), agglomerative clustering (Ward),
HDBSCAN (density-based, finds the number of clusters itself).

Scores (labels are used only here): NMI, ARI, and the accuracy of the best one-to-one
matching between clusters and classes (Hungarian algorithm). The silhouette score is
also computed: it does not use the labels, so it is the only score usable in practice.

Outputs: results/scores.csv, results/k_selection.csv, figures/*.png
"""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from src.data import CLASS_NAMES, FIGURES_DIR, RESULTS_DIR, SEED, load

K = 10
SUBSAMPLE = 10_000  # agglomerative clustering is O(n^2) in memory: run on a subsample
rng = np.random.default_rng(SEED)


def matched_accuracy(y, labels):
    """Accuracy after the best one-to-one assignment of clusters to classes.
    Noise points (label -1, HDBSCAN) count as errors."""
    clusters = np.unique(labels[labels >= 0])
    cm = np.array([[np.sum((labels == c) & (y == k)) for k in range(K)] for c in clusters])
    rows, cols = linear_sum_assignment(-cm)
    return cm[rows, cols].sum() / len(y)


def score(name, rep, algo, y, labels, X_rep, seconds):
    n_clusters = len(np.unique(labels[labels >= 0]))
    idx = rng.choice(len(y), size=min(10_000, len(y)), replace=False)
    sil = silhouette_score(X_rep[idx], labels[idx]) if n_clusters > 1 else np.nan
    row = {
        "representation": rep, "algorithm": algo, "n_samples": len(y), "n_clusters": n_clusters,
        "NMI": normalized_mutual_info_score(y, labels), "ARI": adjusted_rand_score(y, labels),
        "matched_accuracy": matched_accuracy(y, labels), "silhouette": sil, "time_s": seconds,
    }
    print(f"{name:<45} NMI {row['NMI']:.3f}  ARI {row['ARI']:.3f}  acc {row['matched_accuracy']:.3f}  "
          f"clusters {n_clusters:>3}  {seconds:6.1f} s")
    return row


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def plot_contingency(y, labels, title, path):
    """Rows: clusters (ordered by their majority class), columns: true classes."""
    ids = np.unique(labels)
    cm = contingency_matrix(labels, y)
    order = np.argsort(cm.argmax(axis=1), kind="stable")
    ids = ids[order]
    cm = cm[order] / cm[order].sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(cm)), [f"cluster {i}" for i in ids])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("true class (not used for clustering)")
    ax.set_ylabel("cluster")
    fig.colorbar(im, ax=ax, label="fraction of the cluster's images")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y = load()
    print(f"X {X.shape}, classes {np.bincount(y)}")

    # Example images
    fig, axes = plt.subplots(K, 8, figsize=(8, 10))
    for k in range(K):
        for j, i in enumerate(rng.choice(np.flatnonzero(y == k), 8, replace=False)):
            axes[k, j].imshow(X[i].reshape(28, 28), cmap="gray_r")
            axes[k, j].axis("off")
        axes[k, 0].set_title(CLASS_NAMES[k], fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "examples_per_class.png", dpi=120)
    plt.close(fig)

    # Representations
    pca_full = PCA(n_components=200, random_state=SEED).fit(X)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, 201), cum)
    ax.axvline(50, color="gray", ls="--", label=f"50 components: {cum[49]:.1%} of the variance")
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("cumulative explained variance (fraction)")
    ax.set_title("PCA on Fashion-MNIST pixels")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_explained_variance.png", dpi=150)
    plt.close(fig)
    print(f"PCA: 50 components keep {cum[49]:.3f} of the variance")

    X_pca, t_pca = timed(lambda: PCA(n_components=50, random_state=SEED).fit_transform(X))
    X_umap, t_umap = timed(lambda: umap.UMAP(
        n_components=10, n_neighbors=15, min_dist=0.0, random_state=SEED).fit_transform(X_pca))
    X_umap2, _ = timed(lambda: umap.UMAP(n_components=2, random_state=SEED).fit_transform(X_pca))
    print(f"PCA {t_pca:.1f} s, UMAP-10 {t_umap:.1f} s")
    reps = {
        "raw pixels (784)": X,
        "raw pixels L2-normalised (cosine)": normalize(X),
        "PCA (50)": X_pca,
        "UMAP (10) on PCA-50": X_umap,
    }
    extra_time = {"PCA (50)": t_pca, "UMAP (10) on PCA-50": t_pca + t_umap}

    rows, labels_of = [], {}
    for rep, Xr in reps.items():
        lab, t = timed(lambda Xr=Xr: KMeans(K, n_init=10, random_state=SEED).fit_predict(Xr))
        rows.append(score(f"k-means / {rep}", rep, "k-means", y, lab, Xr, t + extra_time.get(rep, 0)))
        labels_of[("k-means", rep)] = lab
    for rep in ["PCA (50)", "UMAP (10) on PCA-50"]:
        Xr = reps[rep]
        lab, t = timed(lambda Xr=Xr: GaussianMixture(K, covariance_type="full", random_state=SEED).fit_predict(Xr))
        rows.append(score(f"GMM / {rep}", rep, "GMM (full covariance)", y, lab, Xr, t + extra_time[rep]))
        labels_of[("GMM", rep)] = lab
        idx = rng.choice(len(y), SUBSAMPLE, replace=False)
        lab, t = timed(lambda Xr=Xr, idx=idx: AgglomerativeClustering(K, linkage="ward").fit_predict(Xr[idx]))
        rows.append(score(f"Agglomerative Ward / {rep} (10k)", rep, "agglomerative (Ward, 10k subsample)",
                          y[idx], lab, Xr[idx], t))
    lab, t = timed(lambda: HDBSCAN(min_cluster_size=500).fit_predict(X_umap))
    rows.append(score("HDBSCAN / UMAP (10)", "UMAP (10) on PCA-50", "HDBSCAN (min_cluster_size=500)",
                      y, lab, X_umap, t + extra_time["UMAP (10) on PCA-50"]))
    print(f"HDBSCAN noise fraction: {(lab == -1).mean():.3f}")
    labels_of[("HDBSCAN", "UMAP")] = lab
    scores = pd.DataFrame(rows)
    scores.to_csv(RESULTS_DIR / "scores.csv", index=False)

    # Figure: scores
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [f"{a}\n{r}" for a, r in zip(scores.algorithm, scores.representation)]
    yy = np.arange(len(scores))
    ax.barh(yy - 0.2, scores.NMI, 0.4, label="NMI")
    ax.barh(yy + 0.2, scores.ARI, 0.4, label="ARI")
    ax.set_yticks(yy, names, fontsize=7)
    ax.set_xlabel("score (1 = clusters identical to the classes, 0 = random)")
    ax.set_xlim(0, 1)
    ax.set_title("Agreement between clusters and true classes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scores.png", dpi=150)
    plt.close(fig)

    # Choice of k without labels (k-means on PCA-50)
    k_rows = []
    sil_idx = rng.choice(len(y), 10_000, replace=False)
    for k in range(2, 21):
        km = KMeans(k, n_init=5, random_state=SEED).fit(X_pca)
        k_rows.append({"k": k, "inertia": km.inertia_,
                       "silhouette": silhouette_score(X_pca[sil_idx], km.labels_[sil_idx]),
                       "NMI": normalized_mutual_info_score(y, km.labels_)})
    kdf = pd.DataFrame(k_rows)
    kdf.to_csv(RESULTS_DIR / "k_selection.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, ylabel in zip(axes, ["inertia", "silhouette", "NMI"],
                               ["inertia (sum of squared distances)", "silhouette score", "NMI with true classes"]):
        ax.plot(kdf.k, kdf[col], "o-")
        ax.axvline(10, color="gray", ls="--")
        ax.set_xlabel("number of clusters k")
        ax.set_ylabel(ylabel)
    axes[2].set_title("(uses the labels)")
    fig.suptitle("Choosing k for k-means on PCA-50 (dashed: 10 true classes)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "k_selection.png", dpi=150)
    plt.close(fig)

    # UMAP 2D: true classes vs clusters
    best = scores[scores.n_samples == len(y)].sort_values("NMI").iloc[-1]
    key = next(k for k in labels_of if k[1] == best.representation and best.algorithm.startswith(k[0]))
    best_labels = labels_of[key]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, lab, title in [(axes[0], y, "true classes"), (axes[1], best_labels, f"clusters: {best.algorithm}")]:
        sc = ax.scatter(X_umap2[:, 0], X_umap2[:, 1], c=lab, cmap="tab10", s=0.3)
        ax.set_xlabel("UMAP dimension 1 (no unit)")
        ax.set_ylabel("UMAP dimension 2 (no unit)")
        ax.set_title(title)
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(k / 9)) for k in range(K)]
    axes[0].legend(handles, CLASS_NAMES, fontsize=7, markerscale=1.5)
    fig.suptitle("2D UMAP projection of the 70,000 images")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "umap_2d.png", dpi=150)
    plt.close(fig)

    plot_contingency(y, best_labels, f"Best: {best.algorithm} on {best.representation}",
                     FIGURES_DIR / "contingency_best.png")
    plot_contingency(y, labels_of[("k-means", "raw pixels (784)")], "Baseline: k-means on raw pixels",
                     FIGURES_DIR / "contingency_kmeans_raw.png")

    # Example images of each cluster of the best clustering
    clusters = np.unique(best_labels[best_labels >= 0])
    fig, axes = plt.subplots(len(clusters), 10, figsize=(10, len(clusters)))
    for r, c in enumerate(clusters):
        members = np.flatnonzero(best_labels == c)
        major = np.bincount(y[members], minlength=K).argmax()
        for j, i in enumerate(rng.choice(members, 10, replace=False)):
            axes[r, j].imshow(X[i].reshape(28, 28), cmap="gray_r")
            axes[r, j].axis("off")
        axes[r, 0].set_title(f"cluster {c} (majority: {CLASS_NAMES[major]})", fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cluster_examples.png", dpi=120)
    plt.close(fig)

    print("\n" + scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
