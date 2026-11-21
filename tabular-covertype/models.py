"""Compare estimators on Covertype: benchmarks, linear, k-NN, trees, ensembles, neural network.

Protocol (split defined in src/data.py):
1. every configuration is fitted on the train set and scored on the validation set;
2. for each model family, the configuration with the best validation accuracy is kept;
3. only these selected models are scored on the test set (scores reported in the defense).

Points of view: accuracy (train / validation / test), balanced accuracy and macro F1
(the classes are imbalanced), training time, inference time, model size, robustness to
noise on the numeric features, interpretability (permutation importance).

Outputs: results/validation.csv, results/test.csv, results/robustness.csv, figures/*.png
"""

import pickle
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import CLASS_NAMES, FIGURES_DIR, NUMERIC_FEATURES, RESULTS_DIR, SEED, load_frame, load_splits
from src.mlp import MLPClassifier

SEED_KW = {"random_state": SEED}

# family -> list of (config label, estimator factory)
CANDIDATES = {
    "Dummy (most frequent)": [("-", lambda: DummyClassifier(strategy="most_frequent"))],
    "Logistic regression": [
        (f"C={c}", lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)))
        for c in (0.1, 1.0)
    ],
    "k-NN": [
        (f"k={k}", lambda k=k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, n_jobs=-1)))
        for k in (1, 5)
    ],
    "Decision tree": [
        (f"max_depth={d}", lambda d=d: DecisionTreeClassifier(max_depth=d, **SEED_KW))
        for d in (5, 10, 15, 20, 25, 30, 40, None)
    ],
    "Random forest": [
        (f"max_features={m}", lambda m=m: RandomForestClassifier(n_estimators=100, max_features=m, n_jobs=-1, **SEED_KW))
        for m in ("sqrt", 0.5)
    ],
    "Extra trees": [
        ("max_features=sqrt", lambda: ExtraTreesClassifier(n_estimators=100, n_jobs=-1, **SEED_KW))
    ],
    "Gradient boosting (HGB)": [
        (
            f"lr={lr}, leaves={leaves}, iters={it}",
            lambda lr=lr, leaves=leaves, it=it: HistGradientBoostingClassifier(
                learning_rate=lr, max_leaf_nodes=leaves, max_iter=it, early_stopping=False, **SEED_KW
            ),
        )
        for lr, leaves, it in ((0.1, 63, 300), (0.2, 255, 500))
    ],
    "MLP (PyTorch)": [
        (f"hidden={h}", lambda h=h: MLPClassifier(hidden=h, epochs=30))
        for h in ((256, 256), (512, 512, 256))
    ],
}


def model_size(model) -> tuple[float, int | None]:
    """Serialized size in MB, and number of learned parameters / tree nodes when meaningful."""
    if isinstance(model, MLPClassifier):
        return model.n_parameters() * 4 / 1e6, model.n_parameters()
    size = len(pickle.dumps(model)) / 1e6
    if hasattr(model, "estimators_"):
        return size, int(sum(t.tree_.node_count for t in model.estimators_))
    if hasattr(model, "tree_"):
        return size, int(model.tree_.node_count)
    return size, None


def fit(model, X, y, X_val, y_val):
    if isinstance(model, MLPClassifier):
        return model.fit(X, y, X_val, y_val)
    return model.fit(X, y)


def timed_predict(model, X):
    start = time.perf_counter()
    pred = model.predict(X)
    return pred, time.perf_counter() - start


def add_noise(X, alpha, std, rng):
    """Gaussian noise of standard deviation alpha * std on the numeric columns only."""
    X = X.copy()
    n = len(NUMERIC_FEATURES)
    X[:, :n] += rng.normal(size=(len(X), n)).astype(np.float32) * alpha * std
    return X


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    splits = load_splits()
    X_tr, y_tr = splits["train"]
    X_val, y_val = splits["val"]
    X_te, y_te = splits["test"]
    print(f"train {X_tr.shape}, val {X_val.shape}, test {X_te.shape}")

    rows, best = [], {}
    for family, configs in CANDIDATES.items():
        for label, factory in configs:
            model = factory()
            start = time.perf_counter()
            fit(model, X_tr, y_tr, X_val, y_val)
            fit_time = time.perf_counter() - start
            pred_val, pred_time = timed_predict(model, X_val)
            train_acc = float((model.predict(X_tr) == y_tr).mean())
            val_acc = float((pred_val == y_val).mean())
            size_mb, n_params = model_size(model)
            rows.append({
                "family": family, "config": label, "train_acc": train_acc, "val_acc": val_acc,
                "fit_time_s": fit_time, "predict_us_per_sample": 1e6 * pred_time / len(X_val),
                "size_MB": size_mb, "n_params_or_nodes": n_params,
            })
            print(f"{family:<24} {label:<30} train {train_acc:.4f}  val {val_acc:.4f}  fit {fit_time:7.1f} s")
            if family not in best or val_acc > best[family][1]:
                best[family] = (model, val_acc, label)
    val_df = pd.DataFrame(rows)
    val_df.to_csv(RESULTS_DIR / "validation.csv", index=False)

    # Test scores of the selected configuration of each family
    test_rows = []
    for family, (model, _, label) in best.items():
        pred, pred_time = timed_predict(model, X_te)
        r = val_df[(val_df.family == family) & (val_df.config == label)].iloc[0]
        test_rows.append({
            "family": family, "config": label, "train_acc": r.train_acc, "val_acc": r.val_acc,
            "test_acc": float((pred == y_te).mean()),
            "test_balanced_acc": balanced_accuracy_score(y_te, pred),
            "test_macro_f1": f1_score(y_te, pred, average="macro"),
            "fit_time_s": r.fit_time_s, "predict_us_per_sample": 1e6 * pred_time / len(X_te),
            "size_MB": r.size_MB,
        })
    test_df = pd.DataFrame(test_rows).sort_values("test_acc")
    test_df.to_csv(RESULTS_DIR / "test.csv", index=False)
    print("\n" + test_df.round(4).to_string(index=False))

    # Figure: decision tree depth -> overfitting
    dt = val_df[val_df.family == "Decision tree"]
    depths = [c.split("=")[1] for c in dt.config]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(depths, dt.train_acc, "o-", label="train accuracy")
    ax.plot(depths, dt.val_acc, "o-", label="validation accuracy")
    ax.set_xlabel("max_depth of the tree")
    ax.set_ylabel("accuracy")
    ax.set_title("Decision tree: train vs validation accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "decision_tree_depth.png", dpi=150)
    plt.close(fig)

    # Figure: test scores per family
    fig, ax = plt.subplots(figsize=(9, 4.5))
    yy = np.arange(len(test_df))
    ax.barh(yy - 0.2, test_df.test_acc, 0.4, label="test accuracy")
    ax.barh(yy + 0.2, test_df.test_balanced_acc, 0.4, label="test balanced accuracy")
    ax.set_yticks(yy, test_df.family)
    ax.set_xlabel("score")
    ax.set_xlim(0, 1)
    ax.set_title("Test scores of the selected model of each family")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "test_scores.png", dpi=150)
    plt.close(fig)

    # Figure: trade-offs (accuracy vs training time, inference time, size)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col, xlabel in zip(
        axes,
        ["fit_time_s", "predict_us_per_sample", "size_MB"],
        ["training time (s)", "inference time (µs / sample)", "model size (MB)"],
    ):
        d = test_df[test_df.family != "Dummy (most frequent)"]
        ax.scatter(d[col], d.test_acc)
        for _, r in d.iterrows():
            ax.annotate(r.family, (r[col], r.test_acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel + " [log scale]")
        ax.set_ylabel("test accuracy")
    fig.suptitle("Accuracy trade-offs")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "tradeoffs.png", dpi=150)
    plt.close(fig)

    # Figure: confusion matrix of the best model
    top_family = test_df.iloc[-1].family
    top_model = best[top_family][0]
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_te, top_model.predict(X_te), display_labels=CLASS_NAMES, normalize="true",
        values_format=".2f", ax=ax, xticks_rotation=45, colorbar=False,
    )
    ax.set_title(f"Test confusion matrix (row-normalised) - {top_family}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # Robustness: Gaussian noise on numeric features (test set)
    rng = np.random.default_rng(SEED)
    std = X_tr[:, : len(NUMERIC_FEATURES)].std(axis=0)
    alphas = [0.0, 0.05, 0.1, 0.2, 0.5]
    rob_rows = []
    for family, (model, _, _) in best.items():
        if family == "Dummy (most frequent)":
            continue
        for a in alphas:
            acc = float((model.predict(add_noise(X_te, a, std, rng)) == y_te).mean())
            rob_rows.append({"family": family, "alpha": a, "test_acc": acc})
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(RESULTS_DIR / "robustness.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for family, d in rob.groupby("family"):
        ax.plot(d.alpha, d.test_acc, "o-", label=family)
    ax.set_xlabel("noise std / feature std (numeric features only)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Robustness to Gaussian noise on the numeric features")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "robustness_noise.png", dpi=150)
    plt.close(fig)

    # Interpretability: permutation importance of the best model (validation subsample)
    feature_names = list(load_frame()[0].columns)
    idx = rng.choice(len(X_val), size=20000, replace=False)
    imp = permutation_importance(top_model, X_val[idx], y_val[idx], n_repeats=3, random_state=SEED, n_jobs=1)
    order = np.argsort(imp.importances_mean)[-15:]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feature_names[i] for i in order], imp.importances_mean[order], xerr=imp.importances_std[order])
    ax.set_xlabel("drop in validation accuracy when the feature is shuffled")
    ax.set_title(f"Permutation importance (top 15) - {top_family}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)
    print("\ntop features:", [feature_names[i] for i in order[::-1][:5]])


if __name__ == "__main__":
    main()
