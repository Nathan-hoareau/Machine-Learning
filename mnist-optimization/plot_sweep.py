import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter

df = pd.read_csv("results/summary.csv")
df = df[df["name"].str.startswith("bs") & (df["val_size"] == 5000)]
df = df.drop_duplicates(subset=["batch_size", "lr"], keep="last")
df = df.assign(reached_all=df["reached_all"].astype(bool))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

for bs, g in df.groupby("batch_size"):
    g = g.sort_values("lr")
    ok = g[g["reached_all"]]
    ax1.errorbar(ok["lr"], ok["t_train_s"], yerr=ok["t_train_std_s"],
                 marker="o", capsize=3, label=f"batch {bs}")
    ko = g[~g["reached_all"]]
    ax1.scatter(ko["lr"], ko["t_train_s"], marker="x", color="red")
ax1.set_xscale("log")
ax1.set_yscale("log")
lrs = sorted(df["lr"].unique())
ax1.set_xticks(lrs)
ax1.set_xticklabels([f"{v:g}" for v in lrs])
ax1.xaxis.set_minor_formatter(NullFormatter())
ax1.set_xlabel("Learning rate")
ax1.set_ylabel("Time to reach 0.97 val. accuracy (s)")
ax1.set_title("Time to target vs learning rate (red x: target not reached)")
ax1.legend()

best = (df[df["reached_all"]].sort_values("t_train_s")
        .groupby("batch_size").head(1).sort_values("batch_size"))
ax2.plot(best["batch_size"], best["t_ms_per_step"], marker="o")
ax2.set_xscale("log", base=2)
ax2.set_xlabel("Batch size (images)")
ax2.set_ylabel("Median time per step (ms)")
ax2.set_title("Time per step at the best learning rate")

plt.tight_layout()
plt.savefig("results/sweep_batch_lr.png", dpi=150)
plt.show()