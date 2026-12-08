import argparse

import pandas as pd

COLS = ["name", "batch_size", "lr", "fused_adam", "reached_all", "t_load_s",
        "t_train_s", "t_train_std_s", "t_total_s", "speedup", "test_accuracy",
        "t_inference_10k_ms"]
ROUND = {"t_load_s": 2, "t_train_s": 2, "t_train_std_s": 2, "t_total_s": 2,
         "speedup": 2, "test_accuracy": 4, "t_inference_10k_ms": 1}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-size", type=int, default=None, help="keep only runs with validation size")
    p.add_argument("--ref", default=None, help="reference run name (default : last 'baseline' run)")
    p.add_argument("--prefix", default=None, help="keep ony runs whose name starts with this prefix")
    args = p.parse_args()

    df = pd.read_csv("results/summary.csv")
    if args.val_size is not None:
        df = df[df["val_size"] == args.val_size]

    pool = df
    if args.prefix:
        df = df[df["name"].str.startswith(args.prefix)]

    if df.empty:
        print("No run matches this filter. Run the baseline first:")
        print("\tpython train.py --experiment baseline --preset baseline --n-seeds 10")
        return

    ref = None
    if args.ref:
        match = pool[pool["name"] == args.ref]
        if match.empty:
            print(f"Reference '{args.ref}' not found. Available names :")
            print(", ".join(pool["name"]))
            return
        ref = match.iloc[0]
    else:
        base = pool[pool["name"].str.startswith("baseline")]
        if len(base):
            ref = base.iloc[-1]

    if ref is None:
        df["speedup"] = float("nan")
        print("reference : no 'baseline' run for this filter\n")
    else:
        df["speedup"] = ref["t_total_s"] / df["t_total_s"]
        print(f"reference : {ref['name']} ({ref['t_total_s']:.2f} s)\n")

    out = df.reindex(columns=COLS).round(ROUND).fillna("-")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
