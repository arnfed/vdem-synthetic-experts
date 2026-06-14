import pandas as pd
import matplotlib.pyplot as plt


coders = [1005, 1465, 964, 1453, 1262, 1264, 240, 608, 1491, 626, 1386, 265, 1069, 474, 1364, 792, 1339, 1308, 234, 421]
modes = ["baseline", "context", "zero"]
rows = []

for coder_id in coders:
    for mode in modes:
        path = f"lc_{coder_id}_{mode}/{coder_id}__metrics.csv"
        df = pd.read_csv(path).copy()
        df["coder_id"] = coder_id
        df["mode"] = mode
        rows.append(df)

all_df = pd.concat(rows, ignore_index=True)
max_train = (
    all_df.groupby(["coder_id", "mode"])["train_size"]
    .max()
    .reset_index()
    .rename(columns={"train_size": "max_train_size"}))

all_df = all_df.merge(max_train, on=["coder_id", "mode"], how="left")
all_df["train_share"] = all_df["train_size"] / all_df["max_train_size"]

bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
labels = ["20%", "40%", "60%", "80%", "100%"]
all_df["bin"] = pd.cut(all_df["train_share"], bins=bins, labels=labels, include_lowest=True)

coder_bin_mean = (
    all_df.groupby(["coder_id", "mode", "bin"], as_index=False)
    .agg(mean_rmse=("rmse", "mean")))

summary = (
    coder_bin_mean.groupby(["mode", "bin"], as_index=False)
    .agg(
        mean_rmse=("mean_rmse", "mean"),
        sd_rmse=("mean_rmse", "std"),
        n_coders=("coder_id", "nunique"),
    )
)

summary["bin"] = pd.Categorical(summary["bin"], categories=labels, ordered=True)
summary = summary.sort_values(["mode", "bin"])

summary.to_csv("all_20_coders_binned_rmse_summary.csv", index=False)

plt.figure(figsize=(9, 6))
for mode in modes:
    part = summary[summary["mode"] == mode].sort_values("bin")
    plt.plot(part["bin"], part["mean_rmse"], marker="o", label=mode)

plt.xlabel("Relative training size bin")
plt.ylabel("Mean RMSE across coders")
plt.title("RMSE across 20 coders by relative training size")
plt.legend()
plt.tight_layout()
plt.savefig("all_20_coders_binned_rmse.png", dpi=200)
plt.close()

print(summary.to_string(index=False))