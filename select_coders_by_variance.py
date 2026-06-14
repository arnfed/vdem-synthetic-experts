import pandas as pd

input_file = "cleaned_data-2.csv"
id_col = "coder_id"
meta_cols = ["coder_id", "country_id", "historical_date", "country_text_id"]

min_rows = 80
max_zero_share = 0.10
top_n = 15

df = pd.read_csv(input_file)
indicator_cols = [c for c in df.columns if c not in meta_cols]
df["_nonempty"] = df[indicator_cols].notna().any(axis=1)
df = df[df["_nonempty"]].copy()
row_counts = df.groupby(id_col).size().rename("n_rows")

long_df = df.melt(
    id_vars=meta_cols,
    value_vars=indicator_cols,
    var_name="indicator",
    value_name="value"
).dropna(subset=["value"])
stats = long_df.groupby(id_col).agg(
    n_ratings=("value", "size"),
    mean_value=("value", "mean"),
    variance=("value", lambda s: s.var(ddof=1)),
    std=("value", lambda s: s.std(ddof=1)),
    n_indicators=("indicator", "nunique"),
    zero_share=("value", lambda s: (s == 0).mean()))

stats = stats.join(row_counts).reset_index()

filtered = stats[
    (stats["n_rows"] >= min_rows) &
    (stats["zero_share"] <= max_zero_share)].copy()

filtered = filtered.sort_values(
    by=["variance", "n_rows", "n_indicators"],
    ascending=[False, False, False]).reset_index(drop=True)

print("Top candidates by variance with low zero share:")
print(filtered.head(top_n).to_string(index=False))

filtered.to_csv("high_variance_low_zero_candidates.csv", index=False)

print("\nTop 10 coder_id:")
print(filtered["coder_id"].head(10).tolist())