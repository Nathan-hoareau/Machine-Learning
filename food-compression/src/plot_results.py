import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt

RESULTS = Path("results")
FIG_DIR = RESULTS / "figures"

LABELS = {
    "resnet50": "ResNet-50 (reference)",
    "resnet50_fp32": "ResNet-50 (reference)",
    "resnet50_int8": "ResNet-50 int8",
    "resnet50_pruned": "ResNet-50 pruned 50%",
    "resnet18_distill": "ResNet-18 distilled",
}

# Where to put each name, so the labels do not cover each other.
OFFSETS = {
    "resnet50": ((-14, 0), "right"),
    "resnet50_fp32": ((-14, 0), "right"),
    "resnet50_int8": ((8, 8), "left"),
    "resnet50_pruned": ((8, 8), "left"),
    "resnet18_distill": ((8, 0), "left"),
}

HISTORIES = [
    ("ResNet-50 reference", ["checkpoints/resnet50_history.json"]),
    ("ResNet-50 pruned 50%", ["checkpoints/pruned/resnet50_history.json",
                              "checkpoints/pruned_long/resnet50_history.json"]),
    ("ResNet-18 distilled", ["checkpoints/distill/resnet18_history.json"]),
]


def load_rows():
    """Read every results/*.json file, smallest model first."""
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        row = json.loads(path.read_text())
        row["file"] = path.stem
        rows.append(row)
    if not rows:
        raise SystemExit("no JSON found in results/: run the steps first")
    return sorted(rows, key=lambda row: row["size_mb"])


def print_table(rows):
    """Markdown table, easy to paste in the README."""
    print("| Method | Params (M) | Size (MB) | Top-1 (%) | Top-5 (%) | Latency (ms) | Device |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        name = LABELS.get(row["model"], row["model"])
        print(
            f"| {name} | {row['params_m']:.2f} | {row['size_mb']:.2f} | "
            f"{row['top1']:.2f} | {row['top5']:.2f} | {row['latency_ms']:.2f} | {row['device']} |"
        )


def plot_size_vs_top1(rows):
    """x: model size in MB, y: test top-1 in %."""
    base = max(rows, key=lambda row: row["size_mb"])  # the uncompressed model

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for row in rows:
        ax.scatter(row["size_mb"], row["top1"], s=90, zorder=3)
        offset, align = OFFSETS.get(row["model"], ((8, 8), "left"))
        ax.annotate(
            LABELS.get(row["model"], row["model"]),
            (row["size_mb"], row["top1"]),
            textcoords="offset points",
            xytext=offset,
            ha=align,
            fontsize=9,
        )

    # The two goals written in the README.
    ax.axhline(base["top1"] - 1.0, color="tab:red", linestyle="--", linewidth=1,
               label=f"reference - 1 point ({base['top1'] - 1.0:.2f} %)")
    ax.axvline(base["size_mb"] / 2, color="tab:green", linestyle="--", linewidth=1,
               label=f"half the size ({base['size_mb'] / 2:.2f} MB)")

    ax.set_xlabel("Model size on disk (MB)")
    ax.set_ylabel("Test top-1 accuracy (%)")
    ax.set_title("Food-101: compression / accuracy trade-off")
    ax.set_xlim(0, base["size_mb"] * 1.1)
    lowest = min(row["top1"] for row in rows)
    ax.set_ylim(lowest - 1.2, base["top1"] + 0.9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()

    path = FIG_DIR / "size_vs_top1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved -> {path}")


def plot_curves():
    """x: epoch, y: validation top-1 in %, one line per method."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for label, files in HISTORIES:
        epochs, scores = [], []
        for name in files:
            path = Path(name)
            if not path.exists():
                continue
            offset = epochs[-1] if epochs else 0
            for entry in json.loads(path.read_text()):
                epochs.append(offset + entry["epoch"])
                scores.append(entry["val_top1"])
        if epochs:
            ax.plot(epochs, scores, marker="o", markersize=4, label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation top-1 accuracy (%)")
    ax.set_title("Recovery after each change")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()

    path = FIG_DIR / "val_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved -> {path}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    print_table(rows)
    plot_size_vs_top1(rows)
    plot_curves()


if __name__ == "__main__":
    main()
