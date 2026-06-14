from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel

from indicator_meta import indicator_meta_full as indicator_meta


id_col = "coder_id"
country_id_col = "country_id"
country_col = "country_text_id"
date_col = "historical_date"
test_rows = 30
indicator_cols = list(indicator_meta)


class RatingItem(BaseModel):
    indicator: str
    value: float


class PredictionItem(BaseModel):
    row_id: int
    ratings: list[RatingItem]


class PredictionResponse(BaseModel):
    coder_id: int
    predictions: list[PredictionItem]


def norm(v):
    if pd.isna(v):
        return None
    x = float(v)
    return int(x) if x.is_integer() else x


def load_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    return df


def get_train_sizes(n: int) -> list[int]:
    frac = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.75, 1.00]
    vals = sorted({max(1, min(n, round(n * f))) for f in frac})
    if vals[0] != 1:
        vals = [1] + vals
    if vals[-1] != n:
        vals.append(n)
    return vals


def row_to_obj(row: pd.Series, mode: str, train: bool) -> dict:
    d = {"row_id": int(row["_row_id"])}

    if mode != "zero":
        d["coder_id"] = int(row[id_col])
        d["country_id"] = int(row[country_id_col]) if pd.notna(row[country_id_col]) else None
        d["country_text_id"] = str(row[country_col])
        d["historical_date"] = row[date_col].strftime("%Y-%m-%d")

    if train:
        d["ratings"] = [
            {"indicator": c, "value": norm(row[c])}
            for c in indicator_cols
            if pd.notna(row[c])
        ]
    else:
        d["indicators_to_predict"] = [c for c in indicator_cols if pd.notna(row[c])]

    return d


def indicator_ref() -> str:
    rows = []
    for k, v in indicator_meta.items():
        rows.append(
            f"- {k} | component: {v['component']} | title: {v['title']} | "
            f"allowed_values: {v['allowed_values']} | question: {v['question']} | "
            f"clarification: {v['clarification']}"
        )
    return "\n".join(rows)


def system_prompt(mode: str) -> str:
    base = """
You are participating in a measurement study based on the V-Dem coder-level dataset.

Your task is to simulate one specific historical coder and reproduce the responses that this coder would most likely have given for the held-out observations.

Core rules:
1. Use only the information provided in the prompt.
2. Do not use external knowledge about the country, year, or historical context.
3. Preserve coder-specific response patterns when they are visible in the training data.
4. Strictly follow the allowed scale values for each indicator.
5. Predict only the indicators explicitly requested for each test row.
6. Return the answer in JSON format only.
7. Return ratings as a list of objects with fields "indicator" and "value".
8. Never return null.
9. Never invent additional fields, indicators, or rows.
10. Do not avoid extreme scale values. If the training data show that the coder genuinely uses low or high scores, predict 0, 1, 4, or 5 where appropriate.
11. Do not artificially smooth the answers or shift predictions toward the middle of the scale out of caution.
12. If the coder's observed style includes extreme evaluations, reproduce that tendency.
""".strip()

    if mode == "context":
        extra = """
Additionally, take into account the country, historical date, and the temporal position of the observation.
If the training history suggests that the coder responds differently across countries or periods, reproduce those differences.
Treat each test row as a context-dependent observation.
""".strip()
        return f"{base}\n\n{extra}"

    if mode == "zero":
        return """
You are participating in a measurement study based on the V-Dem coder-level dataset.

Your task is to use a coder's past response history to reproduce the values that this coder would most likely have given for the held-out test rows.

Core rules:
1. Use only the information provided in the prompt.
2. Do not use external knowledge.
3. Rely only on the response patterns visible in the training array.
4. Strictly follow the allowed scale values for each indicator.
5. Predict only the indicators explicitly requested for each test row.
6. Return the answer in JSON format only.
7. Return ratings as a list of objects with fields "indicator" and "value".
8. Never return null.
9. Never invent additional fields, indicators, or rows.
10. Do not artificially smooth the answers or shift predictions toward the middle of the scale.
11. If the training data show that the coder uses extreme values, reproduce that feature.
""".strip()

    return base


def user_prompt(coder_id: int, train_df: pd.DataFrame, test_df: pd.DataFrame, mode: str) -> str:
    tr = [row_to_obj(r, mode, True) for _, r in train_df.iterrows()]
    te = [row_to_obj(r, mode, False) for _, r in test_df.iterrows()]

    tail = f"""
Return the answer strictly as JSON and nothing else.

The output must have the following structure:
{{
  "coder_id": {coder_id},
  "predictions": [
    {{
      "row_id": 123,
      "ratings": [
        {{"indicator": "v2clacjstm", "value": 3}},
        {{"indicator": "v2clacjstw", "value": 2}}
      ]
    }}
  ]
}}

Do not add explanations, comments, or any text outside the JSON.
""".strip()

    if mode == "zero":
        return (
            f"Below is the training array of one coder's past responses.\n\n"
            f"Training array:\n{json.dumps(tr, ensure_ascii=False)}\n\n"
            f"Below are the held-out test rows. For each row, predict values only for the "
            f'indicators explicitly listed in the field "indicators_to_predict".\n\n'
            f"Test rows:\n{json.dumps(te, ensure_ascii=False)}\n\n"
            f"{tail}"
        )

    return (
        f"Target coder_id: {coder_id}\n\n"
        f"Below is the indicator reference, including indicator names, questions, scales, and clarifications.\n\n"
        f"Indicator reference:\n{indicator_ref()}\n\n"
        f"Below is the training history of this coder.\n\n"
        f"Training history:\n{json.dumps(tr, ensure_ascii=False)}\n\n"
        f"Below are the held-out test rows. For each row, predict values only for the "
        f'indicators explicitly listed in the field "indicators_to_predict".\n\n'
        f"Test rows:\n{json.dumps(te, ensure_ascii=False)}\n\n"
        f"{tail}"
    )


def wide_to_long(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    out = df.melt(
        id_vars=["_row_id", id_col, country_id_col, country_col, date_col],
        value_vars=indicator_cols,
        var_name="indicator",
        value_name=value_name,
    )
    out = out[out[value_name].notna()].copy()
    return out.rename(columns={"_row_id": "row_id"})


def pred_to_wide(data: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    out = test_df[["_row_id", id_col, country_id_col, country_col, date_col]].copy()

    for c in indicator_cols:
        out[c] = pd.NA

    mp = {
        int(x["row_id"]): {y["indicator"]: y["value"] for y in x["ratings"]}
        for x in data["predictions"]
    }

    for i, r in out.iterrows():
        d = mp.get(int(r["_row_id"]), {})
        for k, v in d.items():
            out.at[i, k] = v

    return out.sort_values([date_col, country_col, "_row_id"], kind="mergesort").reset_index(drop=True)


def rmse(s: pd.Series) -> float:
    s = s.dropna()
    return float("nan") if s.empty else math.sqrt((s ** 2).mean())


def prepare_data(input_path: str, outdir: str, coder_id: int, mode: str) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_df(input_path)
    df = df[df[id_col] == coder_id].copy()
    df["_row_id"] = range(len(df))
    df = df[df[indicator_cols].notna().any(axis=1)].copy()
    df = df.sort_values([date_col, country_col, "_row_id"], kind="mergesort").reset_index(drop=True)

    train_pool = df.iloc[:-test_rows].copy()
    test_df = df.iloc[-test_rows:].copy()
    train_sizes = get_train_sizes(len(train_pool))

    pref = f"{coder_id}__"
    train_pool.to_csv(out / f"{pref}train_pool.csv", index=False)
    test_df.to_csv(out / f"{pref}real_test.csv", index=False)

    meta = {
        "input_file": input_path,
        "coder_id": coder_id,
        "mode": mode,
        "n_total_rows": int(len(df)),
        "n_train_pool_rows": int(len(train_pool)),
        "n_test_rows": int(len(test_df)),
        "train_sizes": train_sizes,
    }
    (out / f"{pref}manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_step(
    client: OpenAI,
    coder_id: int,
    mode: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model: str,
    max_tokens: int,
) -> dict:
    r = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": system_prompt(mode)},
            {"role": "user", "content": user_prompt(coder_id, train_df, test_df, mode)},
        ],
        text_format=PredictionResponse,
        max_output_tokens=max_tokens,
    )
    return r.output_parsed.model_dump()


def run_experiment(
    outdir: str,
    model: str,
    max_output_tokens: int,
    skip_existing: bool,
    coder_id: int,
    mode: str,
) -> None:
    out = Path(outdir)
    pref = f"{coder_id}__"
    raw_dir = out / f"raw_{coder_id}_{mode}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_pool = pd.read_csv(out / f"{pref}train_pool.csv")
    test_df = pd.read_csv(out / f"{pref}real_test.csv")
    meta = json.loads((out / f"{pref}manifest.json").read_text(encoding="utf-8"))
    train_sizes = meta["train_sizes"]

    train_pool[date_col] = pd.to_datetime(train_pool[date_col], errors="coerce")
    test_df[date_col] = pd.to_datetime(test_df[date_col], errors="coerce")
    train_pool = train_pool.sort_values([date_col, country_col, "_row_id"], kind="mergesort").reset_index(drop=True)
    test_df = test_df.sort_values([date_col, country_col, "_row_id"], kind="mergesort").reset_index(drop=True)

    client = OpenAI()
    real_long = wide_to_long(test_df, "true_value")
    rows = []
    preds = []

    for i, k in enumerate(train_sizes, 1):
        learn_path = out / f"{pref}learn{i}.csv"
        gen_path = out / f"{pref}generated{i}.csv"
        raw_path = raw_dir / f"{pref}generated{i}.json"

        sub = train_pool.iloc[:k].copy()
        sub.to_csv(learn_path, index=False)

        if skip_existing and raw_path.exists() and gen_path.exists():
            data = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            print(f"[run] coder={coder_id} mode={mode} generated{i} train_size={k}")
            data = run_step(client, coder_id, mode, sub, test_df, model, max_output_tokens)
            raw_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        gen_wide = pred_to_wide(data, test_df)
        gen_wide.to_csv(gen_path, index=False)

        gen_long = wide_to_long(gen_wide, "synthetic_value")
        ev = real_long.merge(
            gen_long[["row_id", "indicator", "synthetic_value"]],
            on=["row_id", "indicator"],
            how="left",
        )

        ev["signed_error"] = ev["synthetic_value"] - ev["true_value"]
        ev["abs_error"] = ev["signed_error"].abs()
        ev["hit_exact"] = (ev["synthetic_value"] == ev["true_value"]).astype(int)

        rows.append({
            "coder_id": coder_id,
            "mode": mode,
            "learn_file": f"{pref}learn{i}.csv",
            "generated_file": f"{pref}generated{i}.csv",
            "train_size": int(k),
            "n_real_ratings": int(len(ev)),
            "n_generated_ratings": int(ev["synthetic_value"].notna().sum()),
            "coverage_rate": float(ev["synthetic_value"].notna().mean()),
            "mae": float(ev["abs_error"].mean()),
            "rmse": float(rmse(ev["signed_error"])),
            "mean_signed_error": float(ev["signed_error"].mean()),
            "exact_match_rate": float(ev["hit_exact"].mean()),
        })

        gen_long["train_size"] = k
        gen_long["generated_file"] = f"{pref}generated{i}.csv"
        preds.append(gen_long)

    metrics = pd.DataFrame(rows)
    pd.concat(preds, ignore_index=True).to_csv(out / f"{pref}all_generated_long.csv", index=False)
    metrics.to_csv(out / f"{pref}metrics.csv", index=False)

    g = metrics.sort_values("train_size")
    plt.figure(figsize=(8, 5))
    plt.plot(g["train_size"], g["rmse"], marker="o")
    plt.xlabel("Training set size")
    plt.ylabel("RMSE")
    plt.title(f"Coder {coder_id} ({mode}): RMSE vs training set size")
    plt.tight_layout()
    plt.savefig(out / f"{pref}rmse.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--input", required=True)
    p1.add_argument("--outdir", required=True)
    p1.add_argument("--coder-id", required=True, type=int)
    p1.add_argument("--mode", required=True, choices=["baseline", "context", "zero"])
    p2 = sub.add_parser("run")
    p2.add_argument("--outdir", required=True)
    p2.add_argument("--coder-id", required=True, type=int)
    p2.add_argument("--mode", required=True, choices=["baseline", "context", "zero"])
    p2.add_argument("--model", default="gpt-5.4")
    p2.add_argument("--max-output-tokens", type=int, default=25000)
    p2.add_argument("--skip-existing", action="store_true")
    a = parser.parse_args()
    if a.cmd == "prepare":
        prepare_data(a.input, a.outdir, a.coder_id, a.mode)
    else:
        run_experiment(a.outdir, a.model, a.max_output_tokens, a.skip_existing, a.coder_id, a.mode)


if __name__ == "__main__":
    main()