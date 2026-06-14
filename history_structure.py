from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


coders = [1005, 1465, 964, 1453, 1262, 1264, 240, 608, 1491, 626, 1386, 265, 1069, 474, 1364, 792, 1339, 1308, 234, 421]
modes = ["baseline", "context", "zero"]
indicator_cols = [
    "v2clrspct", "v2cltrnslw", "v2clacjstm", "v2clacjstw", "v2clprptym",
    "v2clprptyw", "v2cltort", "v2clkill", "v2clslavem", "v2clslavef",
    "v2clrelig", "v2clfmove", "v2cldmovem", "v2cldmovew", "v2exrescon",
    "v2juhcind", "v2juncind", "v2juhccomp", "v2jucomp", "v2lgqstexp",
    "v2lginvstp", "v2lgotovst", "v2lgoppart"]


def get_history_features(coder_id: int) -> dict:
    path = Path(f"coder_{coder_id}.csv")
    df = pd.read_csv(path)

    vals = []
    present = set()

    for col in indicator_cols:
        if col in df.columns:
            s = df[col].dropna()
            if len(s):
                vals.extend(s.tolist())
                present.add(col)

    vals = pd.Series(vals, dtype="float64")
    filled_per_row = df[[c for c in indicator_cols if c in df.columns]].notna().sum(axis=1)

    return {
        "coder_id": coder_id,
        "n_rows": len(df),
        "n_ratings": int(len(vals)),
        "n_indicators": int(len(present)),
        "mean_value": float(vals.mean()),
        "variance": float(vals.var(ddof=1)),
        "std": float(vals.std(ddof=1)),
        "zero_share": float((vals == 0).mean()),
        "mean_filled_per_row": float(filled_per_row.mean()),}


def get_best_rmse(coder_id: int, mode: str) -> float:
    path = Path(f"lc_{coder_id}_{mode}") / f"{coder_id}__metrics.csv"
    df = pd.read_csv(path)
    return float(df["rmse"].min())


def get_rmse_row(coder_id: int) -> dict:
    row = {"coder_id": coder_id}
    for mode in modes:
        row[f"best_rmse_{mode}"] = get_best_rmse(coder_id, mode)
    return row


def corr_table(df: pd.DataFrame, y: str, xs: list[str]) -> pd.DataFrame:
    rows = []
    for x in xs:
        sub = df[[x, y]].dropna()
        r = sub[x].corr(sub[y]) if len(sub) >= 3 else np.nan
        rows.append({
            "feature": x,
            "target": y,
            "pearson_r": r,
            "n": len(sub),
        })
    return pd.DataFrame(rows)


def run_reg(df: pd.DataFrame, y: str, xs: list[str], out_file: str):
    sub = df[[y] + xs].dropna().copy()
    x = sm.add_constant(sub[xs])
    model = sm.OLS(sub[y], x).fit()
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())
    return model


def scatter(df: pd.DataFrame, x: str, y: str, out_file: str):
    sub = df[[x, y, "coder_id"]].dropna().copy()
    plt.figure(figsize=(7, 5))
    plt.scatter(sub[x], sub[y])
    for _, row in sub.iterrows():
        plt.annotate(str(int(row["coder_id"])), (row[x], row[y]), fontsize=8)

    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(f"{y} vs {x}")
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()

def main():
    feat_df = pd.DataFrame([get_history_features(coder_id) for coder_id in coders])
    rmse_df = pd.DataFrame([get_rmse_row(coder_id) for coder_id in coders])
    df = feat_df.merge(rmse_df, on="coder_id", how="inner")
    df.to_csv("history_structure_table.csv", index=False)
    features = [
        "variance",
        "std",
        "zero_share",
        "n_rows",
        "n_indicators",
        "n_ratings",
        "mean_filled_per_row",]

    corr_df = pd.concat([
        corr_table(df, "best_rmse_baseline", features),
        corr_table(df, "best_rmse_context", features),
        corr_table(df, "best_rmse_zero", features),
    ], ignore_index=True)
    corr_df.to_csv("history_structure_correlations.csv", index=False)

    scatter(df, "variance", "best_rmse_baseline", "variance_vs_rmse_baseline.png")
    scatter(df, "zero_share", "best_rmse_baseline", "zero_share_vs_rmse_baseline.png")
    scatter(df, "variance", "best_rmse_context", "variance_vs_rmse_context.png")
    scatter(df, "zero_share", "best_rmse_context", "zero_share_vs_rmse_context.png")

    run_reg(df, "best_rmse_baseline", ["variance", "zero_share", "n_rows"], "regression_baseline.txt")
    run_reg(df, "best_rmse_context", ["variance", "zero_share", "n_rows"], "regression_context.txt")
    run_reg(df, "best_rmse_zero", ["variance", "zero_share", "n_rows"], "regression_zero.txt")

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()