# `bml.frame` scorecard

- Upstream reference: pandas (`3.1.2`).
- Pinned oracle version: pandas `3.1.2` (`reference/.venv-frame`).
- Blood package state: built on Blood `0.0.30` (`caps: []`, `test_caps: []`, zero FFI) with **46 passing unit tests** (`0` lint findings; plus 6 unit tests in opt-in `bml.sql`) and **22 passing pandas 3.1.2 (+ sqlite3) cassettes** (`frame/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Column names, column order, dtypes (`F64`, `F32`, `I64`, `Bool`, `Str`), and per-cell validity masks are compared exactly. Row ordering follows deterministic rules (null-last stable sorts, sorted group keys in `groupby_agg` and `pivot_table`, left-order preservation in `inner_join`/`left_join`). Numeric columns compare under `f64.default` / `f32.default`.

## API families

| API family | Status | Implementation | Oracle evidence (22 cassettes) |
| --- | --- | --- | --- |
| `Series` and `Index` / `MultiIndex` | excluded | replaced by typed masked `Column` and 0-based row indices | intentional Blood-native tabular design |
| `DataFrame` construction, typed columns, validity masks, and `NaN`-tolerant ML export (`to_array`, `to_array_allow_missing`, `to_vector`) | adapted | built (`F64`, `F32`, `I64`, `Bool`, `Str`; `to_array_allow_missing` emits `NaN` for missing cells) | `csv_infer`, `select_drop`, `slice_take_filter` pass + `parquet_io_tests.blood` |
| Named indexing, selection, filtering, Roaring64 sparse bitmaps, sorting (`select`, `drop`, `slice`, `head`, `tail`, `take`, `filter`, `filter_column`, `filter_bitmap`, `Column.{null_bitmap,valid_bitmap,true_bitmap}`, `DataFrame.{any_null_bitmap,complete_rows_bitmap}`, null-last sort) | adapted | built (`source: .Blood` official `bitmap@v0.0.30` `Roaring64` sparse validity/filter masks) | `select_drop`, `slice_take_filter`, `sort_null_last` pass + `parquet_io_tests.blood` |
| Missing data handling (`fill_null` constant/mean, `drop_nulls` via `Roaring64` union mask) | adapted | built | `fill_drop_nulls` passes |
| Column & DataFrame arithmetic with null propagation (`add`/`sub`/`mul`/`div` scalar & column-wise) | adapted | built | `column_arithmetic_nulls` passes |
| GroupBy and aggregation (`groupby_agg` `Sum`/`Mean`/`Count`) | adapted | built (sorted non-null `I64`/`Str` group keys) | `groupby_agg` passes |
| Joins and concatenation (`inner_join`, `left_join` on `I64`/`Str` key, `vstack`, `hstack`) | adapted | built | `inner_join_i64`, `left_join_i64` pass |
| Reshaping (`pivot_table`, `melt`, `get_dummies`) | adapted | built | `pivot_table_mean_sum`, `melt_wide_to_long`, `get_dummies_str_i64` pass |
| Window operations (`rolling_{sum,mean,std,min,max}`, `expanding_{sum,mean,std,min,max}`, `Column.expanding_{min,max}`, `ewm_mean`, `ewm_mean_halflife`) | adapted | built (`O(N)` local-anchor Welford + Neumaier expanding `sum`/`mean`/`std`/`min`/`max`, `O(N)` monotonic-deque rolling `min`/`max`, `O(N)` time / `O(min(window, n))` scratch subtraction-free chunked local-anchor Chan-Golub-LeVeque Welford + finite-guarded Neumaier rolling `sum`/`mean`/`std` with overflow-safe convex mean and scaled `M2`, skip-null `min_periods`, `ddof=1` std) | `rolling_windows_nulls`, `expanding_ewm_windows` pass + `windows_anchor_tests.blood` (large-offset, `1e308`, cancelling extremes, spike-exit, Neumaier, non-finite, scratch-bound unit tests) |
| String, categorical, and ISO-8601 date operations (`str_lower`, `str_upper`, `str_contains`, `str_len`, `categorical_codes`, `parse_iso_date`) | adapted | built (pure-Blood ASCII case/substring, sorted category codes `-1` on null, civil ISO `YYYY-MM-DD` -> year/month/day/day_of_week/epoch_days) | `strings_categorical_dates` passes |
| Numeric summary and pairwise correlation (`describe`, `corr`) | adapted | built | `describe_corr` passes |
| CSV/TSV parser & exporter (`DataFrame.from_csv`, `to_csv` with custom ASCII delimiter, quoting, BOM handling) | adapted | built | `csv_infer`, `csv_roundtrip`, `tsv_and_sealed_codec` pass |
| Sealed binary persistence (`DataFrame.to_bytes`/`from_bytes`, `BMDF` v1 inside `BML1` CRC-32 envelope) | adapted | built (pickle-free exact schema + mask + IEEE-754 bit preservation) | `tsv_and_sealed_codec` passes + corruption unit tests |
| Official `csv` adapter (`from_csv_official`, `to_csv_official`) | adapted | built (`source: .Blood` official `csv@v0.0.30` tokenizer/writer + `bml.frame` inference) | `arrow_parquet_tests.blood` round-trip/quoted/TSV/null/error tests pass |
| Apache Arrow `RecordBatch` and IPC stream (`to_arrow_batch`, `from_arrow_batch`, `to_arrow_ipc`, `from_arrow_ipc`) | adapted | built (`source: .Blood` official `arrow@v0.0.30`, all 5 dtypes + validity masks) | `arrow_parquet_tests.blood` round-trip/empty/corruption tests pass |
| Apache Parquet row-level I/O and metadata (`DataFrame.from_parquet`, `DataFrame.from_parquet_columns`, `DataFrame.to_parquet`, `DataFrame.to_parquet_row_groups`, `parquet_inspect`, `parquet_column_stats`, `parquet_sum_i64`) | adapted | built (`source: .Blood` official `parquet@v0.0.30` + `snappy@v0.0.30`; multi-row-group, `DATA_PAGE` v1/v2, `DICTIONARY_PAGE`, `UNCOMPRESSED` + `SNAPPY`, `PLAIN` + `PLAIN_DICTIONARY`/`RLE_DICTIONARY` + hybrid `RLE`/bit-packed nulls across all 5 dtypes `F64`, `F32`, `I64`, `Bool`, `Str`) | `parquet_roundtrip_and_nulls`, `parquet_to_array_allow_missing_nan`, `error_parquet_corrupt_bytes` cassettes + `parquet_io_tests.blood` + bidirectional PyArrow `27.0.0` / `pandas 3.1.2` E2E cross-language test pass |
| Opt-in `:memory:` SQL bridge (`bml.sql` over `pkg/bsqlite`) | adapted | built in opt-in `packages/sql` (`source: .Blood` official `bsqlite@v0.0.30`, `caps: [.Clock, .Fs, .Random, .Stdio]`) | `bsqlite_sql_queries` cassette + 6 `bml.sql` unit tests |

## Explicit exclusions

- Plotting, Styler, and notebook HTML display.
- Object dtype, arbitrary Python objects, and pickle serialization.
- Python `eval` and query strings (replaced by typed column predicates).
- Database/network connectors and formatted repr parity.
