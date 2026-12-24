# `bml.frame` scorecard

- Upstream reference: pandas (`3.1.2`).
- Pinned oracle version: pandas `3.1.2` (`reference/.venv-frame`).
- Blood package state: built with **27 passing unit tests** and **18 passing pandas 3.1.2 cassettes** (`frame/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Column names, column order, dtypes (`F64`, `F32`, `I64`, `Bool`, `Str`), and per-cell validity masks are compared exactly. Row ordering follows deterministic rules (null-last stable sorts, sorted group keys in `groupby_agg` and `pivot_table`, left-order preservation in `inner_join`/`left_join`). Numeric columns compare under `f64.default` / `f32.default`.

## API families

| API family | Status | Implementation | Oracle evidence (18 cassettes) |
| --- | --- | --- | --- |
| `Series` and `Index` / `MultiIndex` | excluded | replaced by typed masked `Column` and 0-based row indices | intentional Blood-native tabular design |
| `DataFrame` construction, typed columns, validity masks | adapted | built (`F64`, `F32`, `I64`, `Bool`, `Str`) | `csv_infer`, `select_drop`, `slice_take_filter` pass |
| Named indexing, selection, filtering, sorting (`select`, `drop`, `slice`, `head`, `tail`, `take`, `filter`, `filter_column`, null-last sort) | adapted | built | `select_drop`, `slice_take_filter`, `sort_null_last` pass |
| Missing data handling (`fill_null` constant/mean, `drop_nulls`) | adapted | built | `fill_drop_nulls` passes |
| Column & DataFrame arithmetic with null propagation (`add`/`sub`/`mul`/`div` scalar & column-wise) | adapted | built | `column_arithmetic_nulls` passes |
| GroupBy and aggregation (`groupby_agg` `Sum`/`Mean`/`Count`) | adapted | built (sorted non-null `I64`/`Str` group keys) | `groupby_agg` passes |
| Joins and concatenation (`inner_join`, `left_join` on `I64`/`Str` key, `vstack`, `hstack`) | adapted | built | `inner_join_i64`, `left_join_i64` pass |
| Reshaping (`pivot_table`, `melt`, `get_dummies`) | adapted | built | `pivot_table_mean_sum`, `melt_wide_to_long`, `get_dummies_str_i64` pass |
| Window operations (`rolling_{sum,mean,std,min,max}`, `expanding_{sum,mean,std,min,max}`, `ewm_mean`, `ewm_mean_halflife`) | adapted | built (skip-null `min_periods`, `ddof=1` std, `ignore_na` option) | `rolling_windows_nulls`, `expanding_ewm_windows` pass |
| String, categorical, and ISO-8601 date operations (`str_lower`, `str_upper`, `str_contains`, `str_len`, `categorical_codes`, `parse_iso_date`) | adapted | built (pure-Blood ASCII case/substring, sorted category codes `-1` on null, civil ISO `YYYY-MM-DD` -> year/month/day/day_of_week/epoch_days) | `strings_categorical_dates` passes |
| Numeric summary and pairwise correlation (`describe`, `corr`) | adapted | built | `describe_corr` passes |
| CSV/TSV parser & exporter (`DataFrame.from_csv`, `to_csv` with custom ASCII delimiter, quoting, BOM handling) | adapted | built | `csv_infer`, `csv_roundtrip`, `tsv_and_sealed_codec` pass |
| Sealed binary persistence (`DataFrame.to_bytes`/`from_bytes`, `BMDF` v1 inside `BML1` CRC-32 envelope) | adapted | built (pickle-free exact schema + mask + IEEE-754 bit preservation) | `tsv_and_sealed_codec` passes + corruption unit tests |
| Parquet / Arrow external file adapters | pending | not started | none yet |

## Explicit exclusions

- Plotting, Styler, and notebook HTML display.
- Object dtype, arbitrary Python objects, and pickle serialization.
- Python `eval` and query strings (replaced by typed column predicates).
- Database/network connectors and formatted repr parity.
