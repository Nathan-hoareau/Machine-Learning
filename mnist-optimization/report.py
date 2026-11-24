import argparse

import pandas as pd

COLS = ["name", "batch_size", "lr", "fused_adam", "reached_all", "t_load_s",
        "t_train_s", "t_train_std_s", "t_total_s", "speedup", "test_accuracy",
        "t_inference_10k_ms"]
ROUND = {"t_load_s": 2, "t_train_s": 2, "t_train_std_s": 2, "t_total_s": 2,
         "speedup": 2, "test_accuracy": 4, "t_inference_10k_ms": 1}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-size", type=int, default=None, help="ne garder que cette taille de validation")
    p.add_argument("--ref", default=None, help="run de référence (défaut : dernier 'baseline')")
    p.add_argument("--prefix", default=None, help="keep all runs who the name start with this")
    args = p.parse_args()

    df = pd.read_csv("results/summary.csv")
    if args.val_size is not None:
        df = df[df["val_size"] == args.val_size]

    if args.prefix:
        df = df[df["name"].str.startswith(args.prefix)]

    if args.ref:
        ref = df[df["name"] == args.ref].iloc[0]
    else:
        ref = df[df["name"].str.startswith("baseline")].iloc[-1]
    df["speedup"] = ref["t_total_s"] / df["t_total_s"]

    out = df.reindex(columns=COLS).round(ROUND).fillna("-")
    print(f"référence : {ref['name']} ({ref['t_total_s']:.2f} s)\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
