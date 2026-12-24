#!/usr/bin/env python3
"""Generate pandas 3.1.2 oracle fixtures for bml.frame."""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd

from common import arr, make_fixture, scalar, write_module_fixtures

GENERATOR = "reference/oracles/gen_frame.py"
VERSION = pd.__version__
TOL = {"rtol": 1e-12, "atol": 1e-12}
TOL_CORR = {"rtol": 1e-12, "atol": 1e-12}
EXACT_KEYS = {"schema", "names", "x_valid", "csv", "selected_csv", "dropped_cols", "columns", "asc_valid", "dropped_k", "extra_valid", "sum_keys", "mean_columns", "count_columns", "mean_valid", "take_csv", "filter_csv"}


def fdesc(cols: list[dict[str, Any]]) -> str:
    return json.dumps({"columns": cols}, separators=(",", ":"))


def col(name: str, dtype: str, data: list[Any], valid: list[bool] | None = None) -> dict[str, Any]:
    if valid is None:
        valid = [True] * len(data)
    return {"name": name, "dtype": dtype, "data": data, "valid": valid}


def df_from_desc(cols: list[dict[str, Any]]) -> pd.DataFrame:
    out: dict[str, Any] = {}
    for c in cols:
        vals = []
        for x, ok in zip(c["data"], c["valid"]):
            if not ok:
                vals.append(np.nan if c["dtype"] in ("f64", "i64") else None)
            else:
                vals.append(x)
        if c["dtype"] == "i64" and all(c["valid"]):
            out[c["name"]] = pd.Series(vals, dtype="int64")
        elif c["dtype"] == "i64":
            out[c["name"]] = pd.Series(vals, dtype="float64")
        elif c["dtype"] == "f64":
            out[c["name"]] = pd.Series(vals, dtype="float64")
        elif c["dtype"] == "bool" and all(c["valid"]):
            out[c["name"]] = pd.Series(vals, dtype="bool")
        else:
            out[c["name"]] = pd.Series(vals, dtype="object")
    return pd.DataFrame(out)


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n").rstrip("\n")


def make(
    case: str,
    fn: str,
    op: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    recipe: str,
    options: dict[str, Any] | None = None,
    tol: dict[str, float] = TOL,
    exact: set[str] | None = None,
) -> dict[str, Any]:
    exact_keys = EXACT_KEYS if exact is None else exact
    comps: dict[str, dict[str, Any]] = {}
    for k, v in outputs.items():
        if k in exact_keys:
            comps[k] = {"kind": "exact"}
        elif isinstance(v, dict) and v.get("dtype") == "i64":
            comps[k] = {"kind": "int_exact"}
        else:
            comps[k] = {"kind": "close", **tol}
    return make_fixture(
        id=f"frame/{case}",
        upstream_package="pandas",
        upstream_version=VERSION,
        upstream_function=fn,
        operation=op,
        inputs=inputs,
        options=options or {},
        outputs=outputs,
        comparators=comps,
        tolerance=tol,
        generator=GENERATOR,
        recipe=recipe,
        notes="pandas oracle for bml.frame; string outputs summarize schemas/keys/masks, numeric arrays compare values.",
    )


def build() -> list[dict[str, Any]]:
    fx: list[dict[str, Any]] = []
    # 1. CSV inference with bool/string/int/float and a missing numeric cell.
    csv_in = 'id,x,flag,name\n1,1.5,true,alice\n2,,false,bob\n3,2.25,true,"carol, jr"\n'
    df = pd.read_csv(io.StringIO(csv_in))
    fx.append(
        make(
            "csv_infer",
            "pandas.read_csv",
            "from_csv",
            {"csv": csv_in},
            {
                "schema": "DataFrame(rows=3, cols=4)[id: I64, x: F64, flag: Bool, name: Str]",
                "x_filled": arr(df["x"].fillna(df["x"].mean()).to_numpy(dtype=np.float64), "f64"),
                "names": "|".join(str(v) for v in df["name"].tolist()),
                "x_valid": "|".join("0" if pd.isna(v) else "1" for v in df["x"].tolist()),
            },
            "pandas.read_csv(io.StringIO(csv)); x filled with pandas mean; missing mask recorded.",
        )
    )

    # 2. Canonical CSV export of numeric/string columns with missing score.
    csv_rt = 'id,name,score\n1,alice,1.5\n2,bob,\n3,"carol, jr",2.25\n'
    d2 = pd.read_csv(io.StringIO(csv_rt))
    fx.append(
        make(
            "csv_roundtrip",
            "pandas.DataFrame.to_csv",
            "to_csv",
            {"csv": csv_rt},
            {"csv": csv_text(d2)},
            "pandas.read_csv then DataFrame.to_csv(index=False, lineterminator='\\n') with trailing newline stripped.",
        )
    )

    # 3. select and drop columns.
    d3 = pd.read_csv(io.StringIO("id,x,y\n1,10.0,100.0\n2,20.0,200.0\n3,30.0,300.0\n"))
    fx.append(
        make(
            "select_drop",
            "pandas.DataFrame.select",
            "select_drop",
            {"frame": fdesc([col("id", "i64", [1, 2, 3]), col("x", "f64", [10.0, 20.0, 30.0]), col("y", "f64", [100.0, 200.0, 300.0])])},
            {
                "selected_csv": csv_text(d3[["y", "id"]]),
                "dropped_cols": "|".join(str(c) for c in d3.drop(columns=["y"]).columns),
            },
            "df[['y','id']] and df.drop(columns=['y']).",
            options={"select": ["y", "id"], "drop": ["y"]},
        )
    )

    # 4. take and filter.
    d4 = pd.read_csv(io.StringIO("id,v\n10,1.0\n20,2.0\n30,3.0\n40,4.0\n"))
    take_idx = [2, 0, 2]
    mask = [True, False, True, True]
    fx.append(
        make(
            "slice_take_filter",
            "pandas.DataFrame.iloc",
            "take_filter",
            {"frame": fdesc([col("id", "i64", [10, 20, 30, 40]), col("v", "f64", [1.0, 2.0, 3.0, 4.0])])},
            {
                "take_csv": csv_text(d4.iloc[take_idx]),
                "filter_csv": csv_text(d4[mask]),
            },
            "df.iloc[[2,0,2]] and boolean-mask filtering.",
            options={"take": take_idx, "mask": [1, 0, 1, 1]},
        )
    )

    # 5. sort with nulls last in both directions.
    cols5 = [col("id", "i64", [1, 2, 3, 4]), col("score", "f64", [2.0, 0.0, 5.0, 0.0], [True, False, True, False])]
    d5 = df_from_desc(cols5)
    asc = d5.sort_values("score", ascending=True, na_position="last", kind="stable")
    desc = d5.sort_values("score", ascending=False, na_position="last", kind="stable")
    fx.append(
        make(
            "sort_null_last",
            "pandas.DataFrame.sort_values",
            "sort_null_last",
            {"frame": fdesc(cols5)},
            {
                "asc_ids": arr(asc["id"].to_numpy(dtype=np.int64), "i64"),
                "desc_ids": arr(desc["id"].to_numpy(dtype=np.int64), "i64"),
                "asc_valid": "|".join("0" if pd.isna(v) else "1" for v in asc["score"].tolist()),
            },
            "sort_values('score', ascending True/False, na_position='last', kind='stable').",
            options={"column": "score"},
        )
    )

    # 6. fill_null_mean and drop_nulls.
    cols6 = [col("k", "str", ["a", "b", "a", "b"]), col("v", "f64", [1.0, 0.0, 3.0, 6.0], [True, False, True, True])]
    d6 = df_from_desc(cols6)
    filled = d6["v"].fillna(d6["v"].mean())
    dropped = d6.dropna(subset=["v"])
    fx.append(
        make(
            "fill_drop_nulls",
            "pandas.Series.fillna / DataFrame.dropna",
            "fill_drop_nulls",
            {"frame": fdesc(cols6)},
            {
                "filled_v": arr(filled.to_numpy(dtype=np.float64), "f64"),
                "dropped_k": "|".join(str(v) for v in dropped["k"].tolist()),
                "dropped_v": arr(dropped["v"].to_numpy(dtype=np.float64), "f64"),
            },
            "fill numeric null with column mean; drop rows with null in v.",
        )
    )

    # 7 & 8. inner/left join on i64 key with colliding column suffix.
    lcols = [col("id", "i64", [1, 2, 3]), col("val", "i64", [10, 20, 30])]
    rcols = [col("id", "i64", [2, 3, 4]), col("val", "i64", [200, 300, 400]), col("extra", "str", ["r2", "r3", "r4"])]
    L = df_from_desc(lcols)
    R = df_from_desc(rcols)
    inner = pd.merge(L, R, on="id", how="inner", suffixes=("", "_right"))
    fx.append(
        make(
            "inner_join_i64",
            "pandas.merge",
            "inner_join",
            {"left": fdesc(lcols), "right": fdesc(rcols)},
            {
                "columns": "|".join(str(c) for c in inner.columns),
                "csv": csv_text(inner),
                "val_right": arr(inner["val_right"].to_numpy(dtype=np.int64), "i64"),
            },
            "pd.merge(left, right, on='id', how='inner', suffixes=('', '_right')).",
            options={"key": "id", "how": "inner"},
        )
    )
    leftj = pd.merge(L, R, on="id", how="left", suffixes=("", "_right"))
    fx.append(
        make(
            "left_join_i64",
            "pandas.merge",
            "left_join",
            {"left": fdesc(lcols), "right": fdesc(rcols)},
            {
                "columns": "|".join(str(c) for c in leftj.columns),
                "ids": arr(leftj["id"].to_numpy(dtype=np.int64), "i64"),
                "val_right": arr(leftj["val_right"].fillna(0).to_numpy(dtype=np.float64), "f64"),
                "extra_valid": "|".join("0" if pd.isna(v) else "1" for v in leftj["extra"].tolist()),
            },
            "pd.merge(left, right, on='id', how='left', suffixes=('', '_right')); missing right columns masked.",
            options={"key": "id", "how": "left"},
        )
    )

    # 9. groupby sum / mean / count excluding null key and skipping null values.
    cols9 = [
        col("k", "str", ["b", "a", "b", "a", "a"]),
        col("v", "f64", [1.0, 2.0, 0.0, 4.0, 6.0], [True, True, False, True, True]),
    ]
    d9 = df_from_desc(cols9)
    g = d9.groupby("k", sort=True, dropna=True)["v"]
    keys = [str(k) for k in g.sum().index]
    fx.append(
        make(
            "groupby_agg",
            "pandas.DataFrame.groupby",
            "groupby_agg",
            {"frame": fdesc(cols9)},
            {
                "sum_keys": "|".join(keys),
                "sum_values": arr(g.sum().to_numpy(dtype=np.float64), "f64"),
                "mean_values": arr(g.mean().to_numpy(dtype=np.float64), "f64"),
                "count_values": arr(g.count().to_numpy(dtype=np.int64), "i64"),
                "mean_columns": "k|v_mean",
                "count_columns": "k|v_count",
                "mean_valid": "|".join("1" for _ in keys),
            },
            "groupby('k', sort=True, dropna=True)['v'] sum/mean/count with null value skipped.",
            options={"key": "k", "value": "v"},
        )
    )

    # 10. describe() numeric summary and pairwise-complete correlation.
    cols10 = [
        col("x", "f64", [1.0, 2.0, 3.0, 4.0, 10.0]),
        col("y", "f64", [2.0, 4.0, 5.0, 4.0, 0.0], [True, True, True, True, False]),
    ]
    d10 = df_from_desc(cols10)
    desc = d10.describe()
    corr = d10[["x", "y"]].corr()
    fx.append(
        make(
            "describe_corr",
            "pandas.DataFrame.describe / corr",
            "describe_corr",
            {"frame": fdesc(cols10)},
            {
                "count": arr(desc.loc["count"].to_numpy(dtype=np.int64), "i64"),
                "mean": arr(desc.loc["mean"].to_numpy(dtype=np.float64), "f64"),
                "std": arr(desc.loc["std"].to_numpy(dtype=np.float64), "f64"),
                "min": arr(desc.loc["min"].to_numpy(dtype=np.float64), "f64"),
                "q1": arr(desc.loc["25%"].to_numpy(dtype=np.float64), "f64"),
                "median": arr(desc.loc["50%"].to_numpy(dtype=np.float64), "f64"),
                "q3": arr(desc.loc["75%"].to_numpy(dtype=np.float64), "f64"),
                "corr": arr(corr.to_numpy(dtype=np.float64), "f64"),
            },
            "df.describe() (sample std ddof=1, linear quantiles) and df[['x','y']].corr() pairwise-complete.",
            tol=TOL_CORR,
        )
    )

    def mask_str(s: pd.Series) -> str:
        return "|".join("0" if pd.isna(v) else "1" for v in s.tolist())

    def num_arr(s: pd.Series) -> dict[str, Any]:
        return arr(s.fillna(0.0).to_numpy(dtype=np.float64), "f64")

    # 11. Column and DataFrame numeric arithmetic with null propagation.
    cols11 = [
        col("a", "f64", [10.0, 0.0, 6.0, -4.0, 9.0], [True, False, True, True, True]),
        col("b", "f64", [2.0, 5.0, 0.0, 2.0, 3.0], [True, True, False, True, True]),
    ]
    d11 = df_from_desc(cols11)
    sa_s = d11["a"] + 2.5
    sm_s = d11["a"] * -1.5
    sab_add = d11["a"] + d11["b"]
    sab_sub = d11["a"] - d11["b"]
    sab_mul = d11["a"] * d11["b"]
    sab_div = d11["a"] / d11["b"]
    fx.append(
        make(
            "column_arithmetic_nulls",
            "pandas.Series arithmetic",
            "column_arithmetic",
            {"frame": fdesc(cols11)},
            {
                "columns": "a|b|a_plus_b|a_minus_b|a_mul_b|a_div_b",
                "add_scalar": num_arr(sa_s),
                "mul_scalar": num_arr(sm_s),
                "scalar_valid": mask_str(sa_s),
                "col_add": num_arr(sab_add),
                "col_sub": num_arr(sab_sub),
                "col_mul": num_arr(sab_mul),
                "col_div": num_arr(sab_div),
                "pair_valid": mask_str(sab_div),
            },
            "Series scalar (+2.5, *-1.5) and pairwise (+, -, *, /) arithmetic with null mask intersection.",
            options={"add_scalar": 2.5, "mul_scalar": -1.5},
            exact={"columns", "scalar_valid", "pair_valid"},
        )
    )

    # 12. Rolling window sum/mean/std/min/max with nulls (window=3, min_periods=2).
    cols12 = [
        col("v", "f64", [2.0, 0.0, 4.0, 6.0, 0.0, 0.0, 10.0, 14.0], [True, False, True, True, False, False, True, True]),
    ]
    d12 = df_from_desc(cols12)
    rw = d12["v"].rolling(window=3, min_periods=2)
    r_sum = rw.sum()
    r_mean = rw.mean()
    r_std = rw.std(ddof=1)
    r_min = rw.min()
    r_max = rw.max()
    fx.append(
        make(
            "rolling_windows_nulls",
            "pandas.Series.rolling",
            "rolling_windows",
            {"frame": fdesc(cols12)},
            {
                "rolling_sum": num_arr(r_sum),
                "rolling_mean": num_arr(r_mean),
                "rolling_std": num_arr(r_std),
                "rolling_min": num_arr(r_min),
                "rolling_max": num_arr(r_max),
                "sum_valid": mask_str(r_sum),
                "std_valid": mask_str(r_std),
            },
            "Series.rolling(window=3, min_periods=2) sum/mean/std(ddof=1)/min/max with skip-null counting.",
            options={"window": 3, "min_periods": 2},
            exact={"sum_valid", "std_valid"},
        )
    )

    # 13. Expanding sum/mean/std and EWM mean (alpha, adjust/ignore_na, halflife).
    cols13 = [
        col("v", "f64", [3.0, 0.0, 6.0, 9.0, 0.0, 15.0], [True, False, True, True, False, True]),
    ]
    d13 = df_from_desc(cols13)
    exw = d13["v"].expanding(min_periods=2)
    e_sum = exw.sum()
    e_mean = exw.mean()
    e_std = exw.std(ddof=1)
    ewm1 = d13["v"].ewm(alpha=0.4, adjust=True, ignore_na=False, min_periods=1).mean()
    ewm2 = d13["v"].ewm(alpha=0.4, adjust=False, ignore_na=True, min_periods=2).mean()
    ewm_hl = d13["v"].ewm(halflife=2.0, adjust=True, ignore_na=False, min_periods=1).mean()
    fx.append(
        make(
            "expanding_ewm_windows",
            "pandas.Series.expanding / ewm",
            "expanding_ewm",
            {"frame": fdesc(cols13)},
            {
                "expanding_sum": num_arr(e_sum),
                "expanding_mean": num_arr(e_mean),
                "expanding_std": num_arr(e_std),
                "expanding_valid": mask_str(e_sum),
                "ewm_adj": num_arr(ewm1),
                "ewm_adj_valid": mask_str(ewm1),
                "ewm_unadj_ign": num_arr(ewm2),
                "ewm_unadj_ign_valid": mask_str(ewm2),
                "ewm_halflife": num_arr(ewm_hl),
            },
            "Series.expanding(min_periods=2) and Series.ewm(alpha=0.4 / halflife=2.0) with adjust and ignore_na modes.",
            options={"min_periods": 2, "alpha": 0.4, "halflife": 2.0},
            exact={"expanding_valid", "ewm_adj_valid", "ewm_unadj_ign_valid"},
        )
    )

    # 14. pivot_table with Sum and Mean, missing (index, column) cell, and all-null group.
    cols14 = [
        col("region", "str", ["west", "east", "west", "east", "west", "north"]),
        col("q", "str", ["Q1", "Q1", "Q1", "Q2", "Q2", "Q1"]),
        col("sales", "f64", [10.0, 20.0, 5.0, 0.0, 30.0, 12.0], [True, True, True, False, True, True]),
    ]
    d14 = df_from_desc(cols14)
    pt_sum = pd.pivot_table(d14, index="region", columns="q", values="sales", aggfunc="sum").reset_index()
    pt_mean = pd.pivot_table(d14, index="region", columns="q", values="sales", aggfunc="mean").reset_index()
    fx.append(
        make(
            "pivot_table_mean_sum",
            "pandas.pivot_table",
            "pivot_table",
            {"frame": fdesc(cols14)},
            {
                "columns": "|".join(str(c) for c in pt_sum.columns),
                "regions": "|".join(str(r) for r in pt_sum["region"].tolist()),
                "sum_q1": num_arr(pt_sum["Q1"]),
                "sum_q2": num_arr(pt_sum["Q2"]),
                "sum_q2_valid": mask_str(pt_sum["Q2"]),
                "mean_q1": num_arr(pt_mean["Q1"]),
                "mean_q2": num_arr(pt_mean["Q2"]),
                "mean_q2_valid": mask_str(pt_mean["Q2"]),
            },
            "pd.pivot_table(df, index='region', columns='q', values='sales', aggfunc='sum'/'mean') with missing and all-null cells.",
            options={"index": "region", "columns": "q", "values": "sales"},
            exact={"columns", "regions", "sum_q2_valid", "mean_q2_valid"},
        )
    )

    # 15. melt wide to long with nulls.
    cols15 = [
        col("id", "i64", [10, 20, 30]),
        col("tag", "str", ["x", "y", "z"]),
        col("q1", "f64", [1.5, 2.5, 3.5]),
        col("q2", "f64", [4.0, 0.0, 6.0], [True, False, True]),
    ]
    d15 = df_from_desc(cols15)
    melted = pd.melt(d15, id_vars=["id", "tag"], value_vars=["q1", "q2"], var_name="quarter", value_name="amount")
    fx.append(
        make(
            "melt_wide_to_long",
            "pandas.melt",
            "melt",
            {"frame": fdesc(cols15)},
            {
                "columns": "|".join(str(c) for c in melted.columns),
                "ids": arr(melted["id"].to_numpy(dtype=np.int64), "i64"),
                "tags": "|".join(str(v) for v in melted["tag"].tolist()),
                "quarters": "|".join(str(v) for v in melted["quarter"].tolist()),
                "amounts": num_arr(melted["amount"]),
                "amounts_valid": mask_str(melted["amount"]),
            },
            "pd.melt(df, id_vars=['id','tag'], value_vars=['q1','q2'], var_name='quarter', value_name='amount').",
            options={"id_vars": ["id", "tag"], "value_vars": ["q1", "q2"], "var_name": "quarter", "value_name": "amount"},
            exact={"columns", "tags", "quarters", "amounts_valid"},
        )
    )

    # 16. get_dummies on Str (with null) and I64 columns, plus drop_first=True.
    cols16 = [
        col("id", "i64", [1, 2, 3, 4]),
        col("color", "str", ["red", "blue", "", "red"], [True, True, False, True]),
        col("tier", "i64", [20, 10, 20, 10]),
    ]
    d16 = df_from_desc(cols16)
    dum_full = pd.get_dummies(d16, columns=["color", "tier"], prefix_sep="_", drop_first=False, dtype="int64")
    dum_drop = pd.get_dummies(d16, columns=["color"], prefix_sep="_", drop_first=True, dtype="int64")
    fx.append(
        make(
            "get_dummies_str_i64",
            "pandas.get_dummies",
            "get_dummies",
            {"frame": fdesc(cols16)},
            {
                "full_columns": "|".join(str(c) for c in dum_full.columns),
                "full_csv": csv_text(dum_full),
                "drop_first_columns": "|".join(str(c) for c in dum_drop.columns),
                "color_red": arr(dum_drop["color_red"].to_numpy(dtype=np.int64), "i64"),
            },
            "pd.get_dummies(df, columns=['color','tier'], dtype='int64') full and drop_first=True.",
            exact={"full_columns", "full_csv", "drop_first_columns"},
        )
    )

    # 17. String ops, categorical_codes, and ISO YYYY-MM-DD date parsing (including leap day & null).
    cols17 = [
        col("text", "str", ["Alice", "BOB", "", "Al_Jr"], [True, True, False, True]),
        col("cat", "str", ["beta", "", "alpha", "beta"], [True, False, True, True]),
        col("dt", "str", ["2024-02-29", "2026-12-05", "", "1999-01-31"], [True, True, False, True]),
    ]
    d17 = df_from_desc(cols17)
    s_txt = d17["text"].astype("string")
    s_lower = s_txt.str.lower()
    s_upper = s_txt.str.upper()
    s_cont = s_txt.str.contains("Al", regex=False)
    s_len = s_txt.str.len()
    cat_codes = pd.Categorical(d17["cat"]).codes.astype(np.int64)
    parsed_dt = pd.to_datetime(d17["dt"], format="%Y-%m-%d")
    fx.append(
        make(
            "strings_categorical_dates",
            "pandas.Series.str / Categorical / to_datetime",
            "strings_categorical_dates",
            {"frame": fdesc(cols17)},
            {
                "lower": "|".join("" if pd.isna(v) else str(v) for v in s_lower.tolist()),
                "upper": "|".join("" if pd.isna(v) else str(v) for v in s_upper.tolist()),
                "contains": "|".join("" if pd.isna(v) else ("true" if bool(v) else "false") for v in s_cont.tolist()),
                "lengths": arr(s_len.fillna(0).to_numpy(dtype=np.int64), "i64"),
                "text_valid": mask_str(s_txt),
                "cat_codes": arr(cat_codes, "i64"),
                "dt_year": arr(parsed_dt.dt.year.fillna(0).to_numpy(dtype=np.int64), "i64"),
                "dt_month": arr(parsed_dt.dt.month.fillna(0).to_numpy(dtype=np.int64), "i64"),
                "dt_day": arr(parsed_dt.dt.day.fillna(0).to_numpy(dtype=np.int64), "i64"),
                "dt_valid": mask_str(parsed_dt),
            },
            "Series.str.{lower,upper,contains('Al'),len}, pd.Categorical.codes (-1 for null), and pd.to_datetime('%Y-%m-%d') year/month/day.",
            options={"pattern": "Al"},
            exact={"lower", "upper", "contains", "text_valid", "dt_valid"},
        )
    )

    # 18. TSV import/export and sealed binary codec round-trip.
    tsv_in = "id\tlabel\tval\n1\talpha\t1.25\n2\tbeta\t\n3\t\"tab\there\"\t-4.5\n"
    d18 = pd.read_csv(io.StringIO(tsv_in), sep="\t")
    tsv_expected = d18.to_csv(index=False, sep="\t", lineterminator="\n").rstrip("\n")
    fx.append(
        make(
            "tsv_and_sealed_codec",
            "pandas.read_csv(sep='\\t') / to_csv(sep='\\t')",
            "tsv_and_codec",
            {"tsv": tsv_in},
            {
                "schema": "DataFrame(rows=3, cols=3)[id: I64, label: Str, val: F64]",
                "tsv": tsv_expected,
                "val_valid": mask_str(d18["val"]),
                "val_filled": arr(d18["val"].fillna(0.0).to_numpy(dtype=np.float64), "f64"),
            },
            "TSV parse, sealed DataFrame.to_bytes/from_bytes round-trip, and TSV re-export.",
            exact={"schema", "tsv", "val_valid"},
        )
    )
    return fx


def main() -> int:
    count = write_module_fixtures("frame", build())
    print(f"[frame] wrote {count} fixtures (pandas {VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
