"""Exploratory analysis of the Covertype dataset.

Produces figures in figures/ and a text summary in results/analysis.txt:
- class distribution (imbalance)
- consistency of the one-hot blocks (exactly one wilderness area and one soil type per row)
- numeric feature statistics and IQR outlier counts
- correlation matrix of the numeric features
- elevation per class (the feature we expect to matter most: species follow altitude)
- wilderness area vs class
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import CLASS_NAMES, FIGURES_DIR, NUMERIC_FEATURES, RESULTS_DIR, load_frame


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y = load_frame()
    lines = [f"samples: {len(X)}, features: {X.shape[1]}, classes: {y.nunique()}"]
    lines.append(f"missing values: {int(X.isna().sum().sum())}")

    # Class distribution
    counts = y.value_counts().sort_index()
    lines.append("\nclass distribution:")
    for k, c in counts.items():
        lines.append(f"  {CLASS_NAMES[k]:<18} {c:>7}  ({100 * c / len(y):5.2f} %)")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(CLASS_NAMES, counts.values)
    ax.set_ylabel("number of samples")
    ax.set_xlabel("cover type (class)")
    ax.set_title("Class distribution")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # One-hot consistency
    wild = X.filter(like="Wilderness_Area")
    soil = X.filter(like="Soil_Type")
    lines.append(
        f"\nrows with exactly one wilderness area: {(wild.sum(axis=1) == 1).mean():.4f}"
    )
    lines.append(f"rows with exactly one soil type: {(soil.sum(axis=1) == 1).mean():.4f}")
    rare_soils = soil.sum()[soil.sum() < 100]
    lines.append(f"soil types with < 100 samples: {len(rare_soils)} {list(rare_soils.index)}")

    # Numeric statistics and IQR outliers
    num = X[NUMERIC_FEATURES]
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    outliers = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum()
    stats = num.describe().T[["mean", "std", "min", "max"]]
    stats["iqr_outliers_%"] = 100 * outliers / len(num)
    lines.append("\nnumeric features:\n" + stats.round(2).to_string())

    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    units = ["m", "deg", "deg", "m", "m", "m", "index", "index", "index", "m"]
    for ax, col, unit in zip(axes.ravel(), NUMERIC_FEATURES, units):
        ax.hist(num[col], bins=60)
        ax.set_title(col.replace("_", " "), fontsize=8)
        ax.set_xlabel(unit)
        ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "numeric_histograms.png", dpi=150)
    plt.close(fig)

    # Correlations
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    short = [c.replace("Horizontal_Distance_To_", "HD_").replace("Vertical_Distance_To_", "VD_") for c in NUMERIC_FEATURES]
    ax.set_xticks(range(len(short)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation of numeric features")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_matrix.png", dpi=150)
    plt.close(fig)
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    lines.append("\nstrongest correlations (|r| > 0.5):")
    for (a, b), r in pairs[pairs.abs() > 0.5].sort_values().items():
        lines.append(f"  {a} / {b}: {r:.2f}")

    # Elevation per class
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([X.loc[y == k, "Elevation"] for k in range(7)], showfliers=False)
    ax.set_xticks(range(1, 8), CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("elevation (m)")
    ax.set_xlabel("cover type (class)")
    ax.set_title("Elevation per class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "elevation_per_class.png", dpi=150)
    plt.close(fig)
    lines.append("\nmedian elevation per class (m):")
    for k in range(7):
        lines.append(f"  {CLASS_NAMES[k]:<18} {X.loc[y == k, 'Elevation'].median():.0f}")

    # Wilderness area vs class (row-normalised)
    area = wild.to_numpy().argmax(axis=1)
    table = np.zeros((4, 7))
    np.add.at(table, (area, y.to_numpy()), 1)
    table /= table.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    im = ax.imshow(table, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(4), [f"Wilderness {i}" for i in range(4)])
    fig.colorbar(im, ax=ax, label="fraction of the area's samples")
    ax.set_title("Class distribution inside each wilderness area")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "wilderness_vs_class.png", dpi=150)
    plt.close(fig)

    text = "\n".join(lines)
    (RESULTS_DIR / "analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
