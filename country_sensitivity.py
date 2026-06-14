import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel
from scipy.stats import brunnermunzel
from indicator_meta import indicator_meta_full as indicator_meta


indicator_cols = list(indicator_meta)


class RatingItem(BaseModel):
    indicator: str
    value: float


class SensitivityResponse(BaseModel):
    ratings: list[RatingItem]


def indicator_ref(indicators):
    rows = []
    for ind in indicators:
        meta = indicator_meta[ind]
        rows.append(
            f"- {ind} | title: {meta['title']} | "
            f"allowed_values: {meta['allowed_values']} | "
            f"question: {meta['question']}"
        )
    return "\n".join(rows)


def system_prompt():
    return """
You are simulating expert assessments for V-Dem indicators.

Rules:
1. Keep age, gender, and year fixed.
2. Vary only the country profile provided in the prompt.
3. Respect the allowed values for each indicator.
4. Return exactly one rating for each listed indicator.
5. Do not skip indicators.
6. Do not add extra indicators.
7. Output JSON only.
""".strip()


def user_prompt(country, year, age, gender, indicators):
    ref = indicator_ref(indicators)

    return f"""
Country: {country}
Year: {year}
Age: {age}
Gender: {gender}

Indicators:
{ref}

Return JSON in this exact format:

{{
  "ratings": [
    {{"indicator": "indicator_name", "value": numeric_value}}
  ]
}}

Important:
- Return exactly one rating for each listed indicator.
- Do not skip indicators.
- Do not add indicators that are not listed.
- The total number of ratings must be exactly {len(indicators)}.
""".strip()


def run_generation(countries, year, outdir, model, ages, genders, n_runs):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = OpenAI()
    rows = []
    indicators = list(indicator_cols)

    total = len(countries) * len(ages) * len(genders) * n_runs
    counter = 0

    for country in countries:
        for gender in genders:
            for age in ages:
                for run_id in range(1, n_runs + 1):
                    counter += 1
                    print(f"[{counter}/{total}] country={country}, age={age}, gender={gender}, run={run_id}")

                    response = client.responses.parse(
                        model=model,
                        input=[
                            {"role": "system", "content": system_prompt()},
                            {"role": "user", "content": user_prompt(country, year, age, gender, indicators)},
                        ],
                        text_format=SensitivityResponse,
                    )

                    parsed = response.output_parsed

                    for rating in parsed.ratings:
                        rows.append({
                            "country": country,
                            "year": year,
                            "age": age,
                            "gender": gender,
                            "run_id": run_id,
                            "indicator": rating.indicator,
                            "value": float(rating.value),
                        })

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "country_predictions_long.csv", index=False)

    wide = df.pivot_table(
        index=["country", "year", "age", "gender", "run_id"],
        columns="indicator",
        values="value",
    ).reset_index()
    wide.to_csv(outdir / "country_predictions_wide.csv", index=False)


def robust_p(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    if len(x) < 2 or len(y) < 2:
        return np.nan

    if np.all(x == x[0]) and np.all(y == y[0]):
        return 1.0 if x[0] == y[0] else 0.0

    try:
        return brunnermunzel(x, y).pvalue
    except Exception:
        return np.nan


def compare_countries(outdir):
    outdir = Path(outdir)
    df = pd.read_csv(outdir / "country_predictions_long.csv")

    rows = []
    for indicator in sorted(df["indicator"].unique()):
        sub = df[df["indicator"] == indicator]
        for gender in sorted(sub["gender"].unique()):
            g = sub[sub["gender"] == gender]
            for age in sorted(g["age"].unique()):
                ga = g[g["age"] == age]
                for year in sorted(ga["year"].unique()):
                    gy = ga[ga["year"] == year]
                    countries = sorted(gy["country"].unique())

                    for c1, c2 in combinations(countries, 2):
                        v1 = gy[gy["country"] == c1]["value"].values
                        v2 = gy[gy["country"] == c2]["value"].values

                        rows.append({
                            "indicator": indicator,
                            "gender": gender,
                            "age": age,
                            "year": year,
                            "country_1": c1,
                            "country_2": c2,
                            "p_value": robust_p(v1, v2),
                            "mean_country_1": np.mean(v1),
                            "mean_country_2": np.mean(v2),
                            "n_country_1": len(v1),
                            "n_country_2": len(v2),
                        })

    res = pd.DataFrame(rows)
    res.to_csv(outdir / "country_comparison_results.csv", index=False)
    res[res["p_value"] < 0.05].to_csv(outdir / "country_significant_differences.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument("--countries", nargs="+", required=True)
    run.add_argument("--year", type=int, required=True)
    run.add_argument("--outdir", required=True)
    run.add_argument("--model", default="gpt-5.4")
    run.add_argument("--n-runs", type=int, default=30)
    run.add_argument("--ages", nargs="+", type=int, default=[70])
    run.add_argument("--genders", nargs="+", default=["female"])

    compare = sub.add_parser("compare")
    compare.add_argument("--outdir", required=True)

    args = parser.parse_args()

    if args.cmd == "run":
        run_generation(
            countries=args.countries,
            year=args.year,
            outdir=args.outdir,
            model=args.model,
            ages=args.ages,
            genders=args.genders,
            n_runs=args.n_runs,
        )
    else:
        compare_countries(args.outdir)


if __name__ == "__main__":
    main()