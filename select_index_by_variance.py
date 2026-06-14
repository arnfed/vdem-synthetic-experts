import pandas as pd

file = "V-Dem-CY-Core-v15.csv"

cols = [
    "v2x_polyarchy",
    "v2x_libdem",
    "v2x_partipdem",
    "v2x_delibdem",
    "v2x_egaldem",
]

df = pd.read_csv(file)
df = df[df["year"] == 2018]

var_table = pd.DataFrame({
    "index_name": cols,
    "variance": [df[c].var(ddof=1) for c in cols]
}).sort_values("variance", ascending=False)

print(var_table.to_string(index=False))