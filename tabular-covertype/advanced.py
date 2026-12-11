"""Advanced study on Covertype, on top of models.py (same train / validation / test split).

Sections (run all, or only some: `python advanced.py preprocessing cv`):
- preprocessing:       effect of standardisation on the scale-sensitive models
- engineering:         new features built from domain knowledge (src/features.py)
- selection:           keep only the k most informative features (mutual information vs
                       random-forest importance ranking)
- grid:                grid search of the random forest hyperparameters
- optuna:              Bayesian search (TPE, Optuna) of the MLP hyperparameters
- catboost:            gradient boosting with CatBoost, early stopping on validation
- cv:                  5-fold stratified cross-validation of the main models

Model choices are always made on the validation set (or by cross-validation on
train + validation); the test set is only used to report the final models of each section.
Outputs: results/adv_*.csv, figures/adv_*.png
"""

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import FIGURES_DIR, RESULTS_DIR, SEED, load_frame, load_splits
from src.features import engineer, with_engineered
from src.mlp import MLPClassifier

S = load_splits()
X_tr, y_tr = S["train"]
X_val, y_val = S["val"]
X_te, y_te = S["test"]
FEATURES = list(load_frame()[0].columns)
RF = dict(n_estimators=100, max_features=0.5, n_jobs=-1, random_state=SEED)  # best of models.py


def acc(model, X, y):
    return float((np.asarray(model.predict(X)).ravel() == y).mean())


def timed_fit(model, *args, **kwargs):
    start = time.perf_counter()
    model.fit(*args, **kwargs)
    return time.perf_counter() - start


def save(df, name):
    df.to_csv(RESULTS_DIR / f"adv_{name}.csv", index=False)
    print(f"\n[{name}]\n" + df.round(4).to_string(index=False))


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"adv_{name}.png", dpi=150)
    plt.close(fig)


def preprocessing():
    """Same models with and without StandardScaler (validation accuracy)."""
    models = {
        "Logistic regression": lambda s: (make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
                                          if s else LogisticRegression(max_iter=500)),
        "k-NN (k=1)": lambda s: (make_pipeline(StandardScaler(), KNeighborsClassifier(1, n_jobs=-1))
                                 if s else KNeighborsClassifier(1, n_jobs=-1)),
        "MLP 512-512-256": lambda s: MLPClassifier(hidden=(512, 512, 256), standardize=s),
        "Random forest": lambda s: (make_pipeline(StandardScaler(), RandomForestClassifier(**RF))
                                    if s else RandomForestClassifier(**RF)),
    }
    rows = []
    for name, factory in models.items():
        for s in (False, True):
            m = factory(s)
            args = (X_tr, y_tr, X_val, y_val) if isinstance(m, MLPClassifier) else (X_tr, y_tr)
            t = timed_fit(m, *args)
            rows.append({"model": name, "standardised": s, "val_acc": acc(m, X_val, y_val), "fit_time_s": t})
            print(rows[-1])
    df = pd.DataFrame(rows)
    save(df, "preprocessing")
    piv = df.pivot(index="model", columns="standardised", values="val_acc")
    fig, ax = plt.subplots(figsize=(8, 4))
    yy = np.arange(len(piv))
    ax.barh(yy - 0.2, piv[False], 0.4, label="raw features")
    ax.barh(yy + 0.2, piv[True], 0.4, label="standardised features")
    ax.set_yticks(yy, piv.index)
    ax.set_xlabel("validation accuracy")
    ax.set_xlim(0.5, 1)
    ax.set_title("Effect of standardisation (mean 0, std 1 per feature)")
    ax.legend(loc="lower right")
    savefig(fig, "preprocessing")


def engineering():
    """Random forest on the raw 54 features vs the 54 + 13 engineered features."""
    rows, models = [], {}
    for label, f in [("raw (54 features)", lambda X: X), ("raw + engineered (67 features)", with_engineered)]:
        m = RandomForestClassifier(**RF)
        t = timed_fit(m, f(X_tr), y_tr)
        models[label] = m
        rows.append({"features": label, "val_acc": acc(m, f(X_val), y_val), "test_acc": acc(m, f(X_te), y_te),
                     "test_balanced_acc": balanced_accuracy_score(y_te, m.predict(f(X_te))), "fit_time_s": t})
    save(pd.DataFrame(rows), "engineering")
    # Importance of the new features inside the forest (impurity-based, cheap)
    names = FEATURES + engineer(X_tr[:1])[1]
    imp = pd.Series(models["raw + engineered (67 features)"].feature_importances_, index=names)
    top = imp.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    new = set(engineer(X_tr[:1])[1])
    ax.barh(top.index, top.values, color=["tab:orange" if n in new else "tab:blue" for n in top.index])
    ax.set_xlabel("impurity importance (fraction of the total, no unit)")
    ax.set_title("Top 15 features of the random forest (orange = engineered)")
    savefig(fig, "engineering_importance")


def selection():
    """Validation accuracy of a random forest trained on the k top-ranked features only."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_tr), 50_000, replace=False)
    discrete = np.array([False] * 10 + [True] * 44)
    mi = mutual_info_classif(X_tr[idx], y_tr[idx], discrete_features=discrete, random_state=SEED)
    rf_full = RandomForestClassifier(**RF).fit(X_tr, y_tr)
    rankings = {"mutual information (statistical, before any model)": np.argsort(-mi),
                "random forest importance (model-based)": np.argsort(-rf_full.feature_importances_)}
    rows = []
    for name, order in rankings.items():
        for k in (1, 2, 3, 5, 10, 15, 20, 30, 54):
            cols = order[:k]
            m = RandomForestClassifier(**RF)
            t = timed_fit(m, X_tr[:, cols], y_tr)
            rows.append({"ranking": name, "k": k, "val_acc": acc(m, X_val[:, cols], y_val), "fit_time_s": t,
                         "features": ", ".join(FEATURES[c] for c in cols[:5]) + (" ..." if k > 5 else "")})
            print(rows[-1]["ranking"][:20], k, round(rows[-1]["val_acc"], 4))
    df = pd.DataFrame(rows)
    save(df, "selection")
    pd.DataFrame({"feature": FEATURES, "mutual_information": mi,
                  "rf_importance": rf_full.feature_importances_}).sort_values(
        "mutual_information", ascending=False).to_csv(RESULTS_DIR / "adv_feature_scores.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, d in df.groupby("ranking"):
        ax.plot(d.k, d.val_acc, "o-", label=name)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 54], ["1", "2", "3", "5", "10", "20", "54"])
    ax.set_xlabel("number of features kept k [log scale]")
    ax.set_ylabel("validation accuracy (random forest)")
    ax.set_title("Feature selection: accuracy vs number of features")
    ax.legend(fontsize=8)
    savefig(fig, "selection")


def grid():
    """Grid search of the random forest, scored on the fixed validation set (PredefinedSplit)."""
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    split = PredefinedSplit(np.r_[np.full(len(X_tr), -1), np.zeros(len(X_val))])
    params = {"max_features": ["sqrt", 0.3, 0.5, 0.7, 1.0], "min_samples_leaf": [1, 2, 5]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=SEED), params,
                      cv=split, scoring="accuracy", refit=False, return_train_score=True, n_jobs=1)
    start = time.perf_counter()
    gs.fit(X, y)
    print(f"grid search: {time.perf_counter() - start:.0f} s")
    res = pd.DataFrame(gs.cv_results_)[["param_max_features", "param_min_samples_leaf", "mean_train_score",
                                         "mean_test_score", "mean_fit_time"]]
    res.columns = ["max_features", "min_samples_leaf", "train_acc", "val_acc", "fit_time_s"]
    save(res, "grid")
    best = {"max_features": gs.cv_results_["params"][int(np.argmax(gs.cv_results_["mean_test_score"]))]["max_features"],
            "min_samples_leaf": gs.cv_results_["params"][int(np.argmax(gs.cv_results_["mean_test_score"]))]["min_samples_leaf"]}
    m = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED, **best).fit(X_tr, y_tr)
    save(pd.DataFrame([{**best, "n_estimators": 100, "val_acc": acc(m, X_val, y_val),
                        "test_acc": acc(m, X_te, y_te)}]), "grid_best")
    res["max_features"] = res["max_features"].astype(str)
    piv = res.pivot(index="min_samples_leaf", columns="max_features", values="val_acc")
    piv = piv[[c for c in ["sqrt", "0.3", "0.5", "0.7", "1.0"] if c in piv.columns]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    im = ax.imshow(piv.values, cmap="viridis")
    ax.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.4f}", ha="center", va="center", fontsize=8, color="white")
    ax.set_xlabel("max_features (fraction of features tried at each split)")
    ax.set_ylabel("min_samples_leaf")
    fig.colorbar(im, ax=ax, label="validation accuracy")
    ax.set_title("Grid search, random forest (50 trees)")
    savefig(fig, "grid")


def optuna_search():
    """Bayesian optimisation (Tree-structured Parzen Estimator) of the MLP, 20 trials."""
    def objective(trial):
        width = trial.suggest_categorical("width", [128, 256, 512, 1024])
        depth = trial.suggest_int("n_layers", 1, 4)
        m = MLPClassifier(hidden=(width,) * depth, epochs=15,
                          lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                          batch_size=trial.suggest_categorical("batch_size", [512, 1024, 2048]),
                          weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True))
        m.fit(X_tr, y_tr, X_val, y_val)
        return max(m.history)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    start = time.perf_counter()
    study.optimize(objective, n_trials=20)
    print(f"optuna: {time.perf_counter() - start:.0f} s, best {study.best_value:.4f} {study.best_params}")
    trials = study.trials_dataframe()[["number", "value", "params_width", "params_n_layers", "params_lr",
                                        "params_batch_size", "params_weight_decay"]]
    trials.columns = ["trial", "val_acc", "width", "n_layers", "lr", "batch_size", "weight_decay"]
    save(trials, "optuna")
    p = study.best_params
    m = MLPClassifier(hidden=(p["width"],) * p["n_layers"], epochs=30, lr=p["lr"], batch_size=p["batch_size"],
                      weight_decay=p["weight_decay"])
    t = timed_fit(m, X_tr, y_tr, X_val, y_val)
    save(pd.DataFrame([{**p, "epochs": 30, "val_acc": acc(m, X_val, y_val), "test_acc": acc(m, X_te, y_te),
                        "test_balanced_acc": balanced_accuracy_score(y_te, m.predict(X_te)),
                        "n_parameters": m.n_parameters(), "fit_time_s": t}]), "optuna_best")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(trials.trial, trials.val_acc, "o", label="trial")
    ax.plot(trials.trial, trials.val_acc.cummax(), "-", label="best so far")
    ax.set_xlabel("trial number")
    ax.set_ylabel("validation accuracy (15 epochs)")
    ax.set_title("Bayesian search (Optuna TPE) of the MLP hyperparameters")
    ax.legend()
    savefig(fig, "optuna")


def catboost():
    """CatBoost (ordered gradient boosting on oblivious trees), early stopping on validation."""
    rows, models = [], []
    for depth in (6, 8, 10):
        m = CatBoostClassifier(iterations=2000, depth=depth, learning_rate=0.3, loss_function="MultiClass",
                               thread_count=-1, random_seed=SEED, verbose=0, od_type="Iter", od_wait=100,
                               allow_writing_files=False)
        t = timed_fit(m, X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
        rows.append({"depth": depth, "iterations_used": m.get_best_iteration() + 1, "train_acc": acc(m, X_tr, y_tr),
                     "val_acc": acc(m, X_val, y_val), "fit_time_s": t})
        models.append(m)
        print(rows[-1])
    df = pd.DataFrame(rows)
    best = int(df.val_acc.idxmax())  # selected on validation; only this one is scored on test
    df.loc[best, "test_acc"] = acc(models[best], X_te, y_te)
    df.loc[best, "test_balanced_acc"] = balanced_accuracy_score(y_te, models[best].predict(X_te).ravel())
    save(df, "catboost")


def cv():
    """5-fold stratified cross-validation on train + validation (464,809 samples)."""
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
        "k-NN (k=1)": make_pipeline(StandardScaler(), KNeighborsClassifier(1, n_jobs=-1)),
        "Decision tree (depth 30)": DecisionTreeClassifier(max_depth=30, random_state=SEED),
        "Extra trees": ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
        "Random forest": RandomForestClassifier(**RF),
    }
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, m in models.items():
        r = cross_validate(m, X, y, cv=folds, scoring=["accuracy", "balanced_accuracy"], n_jobs=1)
        rows.append({"model": name, "cv_acc_mean": r["test_accuracy"].mean(), "cv_acc_std": r["test_accuracy"].std(),
                     "cv_bal_acc_mean": r["test_balanced_accuracy"].mean(),
                     "cv_bal_acc_std": r["test_balanced_accuracy"].std(), "fit_time_s_mean": r["fit_time"].mean()})
        print(name, round(rows[-1]["cv_acc_mean"], 4), "+-", round(rows[-1]["cv_acc_std"], 4))
    df = pd.DataFrame(rows)
    save(df, "cv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(df.cv_acc_mean, df.model, xerr=df.cv_acc_std, fmt="o", capsize=4)
    ax.set_xlabel("5-fold cross-validation accuracy (mean ± std)")
    ax.set_title("Cross-validation on train + validation (464,809 samples)")
    savefig(fig, "cv")


SECTIONS = {"preprocessing": preprocessing, "engineering": engineering, "selection": selection, "grid": grid,
            "optuna": optuna_search, "catboost": catboost, "cv": cv}

if __name__ == "__main__":
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    for name in sys.argv[1:] or SECTIONS:
        start = time.perf_counter()
        SECTIONS[name]()
        print(f"== {name} done in {time.perf_counter() - start:.0f} s")
