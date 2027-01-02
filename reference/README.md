# Blood AI reference oracle harness (dev-only)

This directory is the development-only Python oracle for parity testing of Blood ML across all 15 conformance modules (**444 fixtures**, `bml.conformance.v1` / `bml.conformance.v2`). **Blood runtime never calls Python and never reads these files at runtime.** Pinned Python virtual environments generate deterministic expected outputs (`reference/fixtures/`) and judge JSON emitted by the pure-Blood `bml.conformance` binary (`reference/judge.py`). No model weights and no pickle files are produced or stored.

## Layout

```
reference/
  README.md                       this document (format + usage contract)
  requirements-stage1.lock        exact installed pins (direct + transitive) for the Stage 1 venv
  requirements-full.lock          earlier Stage 1 planning lock (superseded by isolated per-oracle venvs)
  versions-stage1.json            recorded Python/package versions installed in .venv
  versions-external.json          recorded pins for .venv-frame, .venv-statsmodels, .venv-torch, .venv-vision-audio
  judge.py                        compares an actual bml.conformance.v1/v2 output file to fixtures
  check_fixtures.py               validates all 444 fixtures + self-tests judge.py
  fixtures/<module>/<case>.json   one bml.conformance.v1/v2 fixture per case (444 fixtures across 15 modules)
  oracles/
    common.py                     fixture builders, array descriptors, tolerances, JSON writer
    datasets.py                   fixed datasets (hard-coded or explicit numpy RandomState seeds)
    record_versions.py            writes requirements-stage1.lock + versions-stage1.json
    emit_blood_conformance.py     emits packages/conformance/generated_cases.blood (444 cases)
    gen_all.py                    runs Stage 1 + gen_numeric_core.py generators
    gen_array.py                  array: elementwise, mixed dtype, matmul, matvec, transpose, reductions
    gen_numeric_core.py           extended array (NdArray), linalg, and sci generators
    gen_linalg_array_ext.py       additional linalg and array fixtures
    gen_sci_ext.py                additional sci fixtures
    gen_preprocessing.py          preprocessing: StandardScaler
    gen_linear.py                 linear: LinearRegression, Ridge
    gen_logistic.py               logistic: binary LogisticRegression + objective verification
    gen_metrics.py                metrics: accuracy_score, mean_squared_error, r2_score
    gen_selection.py              selection: train_test_split(shuffle=False)
    gen_pipeline.py               pipeline: StandardScaler -> LogisticRegression / Ridge
    gen_ml_wave2.py               ml wave 2 fixtures
    gen_ml_wave3.py               ml wave 3 fixtures (incl. DBSCAN, OvR, Count/Tfidf vectorizers)
    gen_frame.py                  frame fixtures (.venv-frame)
    gen_statsmodels.py            statsmodels fixtures (.venv-statsmodels)
    gen_torch.py                  torch fixtures (.venv-torch)
    gen_vision.py                 vision fixtures (.venv-vision-audio)
    gen_audio.py                  audio fixtures (.venv-vision-audio)
    gen_p0_v2.py                  Wave P0 bml.conformance.v2 fixtures (error cases, non-finite sentinels, Parquet, GGUF)
    gen_p1_v2.py                  Wave P1 bml.conformance.v2 fixtures
    gen_p2_v2.py                  Wave P2 bml.conformance.v2 fixtures
    gen_p5_v2.py                  Wave P5 bml.conformance.v2 fixtures (bml.sql, K-quants, safetensors, LLM core, .npy, IPM)
    gen_p6_llm_tok.py             Wave P6 tokenizer and LLM fixtures (10 cases in torch/, .venv-torch)
    gen_p7_wave.py                Wave P7 fixtures (10 cases: 4 torch, 3 vision, 3 audio; .venv-vision-audio)
  .venv/                          Stage 1 virtual environment (git-ignored)
  .venv-frame/                    pandas 3.1.2 venv (git-ignored)
  .venv-statsmodels/              statsmodels 0.15.0 venv (git-ignored)
  .venv-torch/                    PyTorch 2.16.0+cpu venv (git-ignored)
  .venv-vision-audio/             torchvision 0.29.2+cpu / torchaudio 2.11.1+cpu / Pillow 13.0.0 venv (git-ignored)
```

The `tests/` directory is not needed for Stage 1: all fixture and judge self-tests run from `check_fixtures.py`.

## Environment

- Python 3.12.3 (Ubuntu system interpreter `/usr/bin/python3.12` inside WSL Ubuntu).
- Stage 1 venv: `reference/.venv`.
- Installed packages in isolated dev venvs (verified in `versions-stage1.json` and `versions-external.json`):
  - `reference/.venv`: direct `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`; transitive `cloudpickle==3.1.3`, `joblib==1.6.0`, `narwhals==2.31.0`, `threadpoolctl==3.8.0`.
  - `reference/.venv-frame`: `pandas==3.1.2`, `numpy==2.5.5`.
  - `reference/.venv-statsmodels`: `statsmodels==0.15.0`, `scipy==1.18.1`, `numpy==2.5.5`.
  - `reference/.venv-torch`: `torch==2.16.0+cpu`, `numpy==2.5.5`.
  - `reference/.venv-vision-audio`: `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`, `torchaudio==2.11.1+cpu`, `pillow==13.0.0`, `numpy==2.5.5`.
- Keep `torch`, `pandas`, and `statsmodels` in their dedicated venvs (never install `torch` into `reference/.venv`). `requirements-full.lock` is retained as an earlier Stage 1 planning artifact.

### Setup commands (WSL Ubuntu)

The Ubuntu image does not ship `ensurepip`/`python3.12-venv`, so the venv was created with the installed `uv` and seeded with pip, then packages were installed with pip from the lock:

```bash
# Using uv (or python3.12 -m venv reference/.venv)
uv venv reference/.venv --python python3.12 --seed
reference/.venv/bin/python -m pip install -r reference/requirements-stage1.lock
```

If `python3.12-venv` is available, `python3.12 -m venv reference/.venv` is equivalent. Do not install `requirements-full.lock` for Stage 1 and never install `torch` into `reference/.venv`.

Record versions / lock after a deliberate environment change (must be run with the venv interpreter):

```bash
reference/.venv/bin/python reference/oracles/record_versions.py
```

## Generate, check, judge

```bash
# Regenerate Stage 1 fixtures under reference/fixtures/ (deterministic; byte-identical reruns)
reference/.venv/bin/python reference/oracles/gen_all.py

# Validate all 444 fixtures, manifest coverage, finiteness, versions, and self-test judge.py
reference/.venv/bin/python reference/check_fixtures.py

# Judge an actual output file produced by the Blood bml.conformance binary
reference/.venv/bin/python reference/judge.py \
  --fixtures reference/fixtures --actual /path/to/actual.json

# Optional judge flags
#   --module array                 only judge one module (repeatable)
#   --case logistic/logistic_c1p0  only judge a case or case prefix ending in * (repeatable)
#   --quiet                        failures + summary only
#   --list                         list selected fixture ids and exit
#   --json-report report.json      write machine-readable per-case results
```

`judge.py` uses only the Python standard library; `check_fixtures.py` also uses only the standard library. The generators require the Stage 1 venv. Exit codes: `0` all selected fixtures pass, `1` any failed/missing case, `2` malformed fixture directory or actual file (bad JSON, wrong schema, duplicate case ids).

A generator can also be run alone, e.g. `reference/.venv/bin/python reference/oracles/gen_array.py` (module generators prepend their own directory to `sys.path`, so they work from any cwd).

## Fixture format: `bml.conformance.v1` / `bml.conformance.v2`

One JSON file per case at `reference/fixtures/<module>/<case>.json`. The fixture `id` is `<module>/<case>` and must equal the file path relative to `reference/fixtures/` without `.json`.

```json
{
  "schema": "bml.conformance.v1",
  "id": "array/add_f64_bcast_row",
  "module": "array",
  "upstream": {
    "package": "numpy",
    "version": "2.5.5",
    "function": "numpy.add"
  },
  "operation": "add",
  "inputs": {
    "a": {"dtype": "f64", "shape": [2, 3], "data": [[1.0, 2.5, -3.0], [4.5, -1.5, 0.5]]},
    "b": {"dtype": "f64", "shape": [1, 3], "data": [[2.0, -0.5, 1.5]]}
  },
  "options": {},
  "expected": {
    "status": "ok",
    "outputs": {
      "out": {"dtype": "f64", "shape": [2, 3], "data": [[3.0, 2.0, -1.5], [6.5, -2.0, 2.0]]}
    }
  },
  "comparators": {
    "out": {"kind": "close", "rtol": 1e-12, "atol": 1e-12}
  },
  "tolerance": {"rtol": 1e-12, "atol": 1e-12},
  "provenance": {
    "generator": "reference/oracles/gen_array.py",
    "recipe": "Hard-coded a ... as f64; numpy.add(a, b) -> shape [2, 3].",
    "notes": "shape mode: bcast_row",
    "generated_on": "2026-12-23"
  },
  "metadata": {}
}
```

### Field rules

| Field | Meaning |
| --- | --- |
| `schema` | `bml.conformance.v1` or `bml.conformance.v2` (`v2` adds non-finite sentinel tokens `NaN`, `+Inf`, `-Inf` and error-category cassettes). |
| `id` | `<module>/<case>`, unique across the fixture tree, equals relative file path without `.json`. |
| `module` | One of the 15 conformance modules: `array`, `linalg`, `sci`, `frame`, `statsmodels`, `preprocessing`, `linear`, `logistic`, `metrics`, `selection`, `pipeline`, `ml`, `torch`, `vision`, or `audio`. |
| `upstream` | `{package, version, function}` of the pinned oracle that produced the expected values. `version` must equal `versions-stage1.json` and the installed venv. |
| `operation` | Operation name (`add`, `matmul`, `standard_scaler`, `ridge`, `logistic_regression`, `r2_score`, `train_test_split`, `pipeline_scaler_logistic`, ...). |
| `inputs` | Named inputs. Arrays are descriptors `{dtype, shape, data}`; scalars are raw JSON numbers/strings/booleans. Exact values are embedded so Blood never needs Python RNG parity. Names are the contract (`a`/`b`, `a`/`x`, `X`, `y`, `X_train`, `y_train`, `X_eval`, `y_eval`, `y_true`, `y_pred`). |
| `options` | Operation parameters (for example `axis`, `keepdims`, `with_mean`, `with_std`, `fit_intercept`, `alpha`, `C`, `solver`, `tol`, `max_iter`, `test_size`, `shuffle`, pipeline step list). |
| `expected` | `{"status": "ok", "outputs": {<name>: value-or-descriptor}}` or `{"status": "error", "error": "<VariantName>"}`. Every expected output key must be present in the actual `outputs`. |
| `comparators` | One entry per expected output key: `{"kind": "close", "rtol": r, "atol": a}`, `{"kind": "exact"}`, or `{"kind": "int_exact"}`. |
| `tolerance` | Default `{rtol, atol}` for the fixture. `close` comparators also embed their own `rtol`/`atol`; `judge.py` uses the comparator's values (falling back to `tolerance`). Non-numeric comparisons record `{"rtol": 0.0, "atol": 0.0}`. |
| `provenance` | `generator` (path relative to repo root, must exist), `recipe` (text description of data + oracle call), `notes`, `generated_on` (fixed date `2026-12-23` so reruns are byte-identical). |
| `metadata` | Optional oracle-specific notes: conditioning, seeds, zero-variance columns, logistic `objective_check`, sklearn 1.10 API notes, selection indices, pipeline save/reload requirement. |

### Array and dtype convention

- Arrays are **always nested JSON lists** in row-major order, one list per dimension, wrapped with `{dtype, shape, data}` in fixtures. Scalars are raw JSON numbers/strings/booleans. One-dimensional arrays are flat lists (`[1.0, 2.0]`); 2-D arrays are list-of-rows (`[[...], [...]]`).
- Dtypes: `f64` (float64), `f32` (float32), `i64` (int64), `bool`, `str`. `f32` is only used for numeric arrays.
- For `f32` data, JSON numbers store the exact float64 widening of the float32 value (for example `float(np.float32(0.3)) = 0.30000001192092896`). Parsing the JSON number as float64 and casting to float32 reproduces the exact 32 bits, so Blood implementations that write f32 literals such as `0.3_f32` still match. For `f32` arithmetic outputs the expected values are the widened NumPy float32 results.
- All fixture float data must be finite; `check_fixtures.py` rejects NaN/Infinity (including options/metadata).

### Comparators (judge semantics)

- `exact`: strict value equality for strings, booleans, ints (bool is not int; `1.0` is not int `1`). `judge.py` also compares floats exactly if an `exact` fixture targets a float, but `check_fixtures.py` rejects float-valued `exact` fixtures; use `close` with `rtol=0`/`atol=0` for zero-tolerance numeric comparisons.
- `close`: numeric scalars or arrays. Element passes iff `abs(actual - expected) <= atol + rtol * abs(expected)`. Actual must be a finite JSON number/array; bools and strings fail. For array descriptors, actual shape must match `shape`; actual values must be nested lists of that shape (a flat list whose length equals the product of a multi-dimensional expected shape is accepted by reshaping, with a warning).
- `int_exact`: integer scalars/arrays for labels and shapes. Values must be integer-valued (`2` or integral `2.0`; `2.5` fails) and equal expected exactly. For `i64` array descriptors the shape must match.
- Actual outputs may optionally be written in descriptor form `{"dtype": "f64", "shape": [2, 3], "data": [[...]]}`. When provided, `dtype` and `shape` are validated against the fixture metadata (aliases `float64` -> `f64`, `float32` -> `f32`, `int64` -> `i64` are accepted). Plain nested lists (the primary expected form) skip the dtype check.
- Extra output keys inside a case are ignored with a warning. Extra unknown case ids in the actual file are ignored with a warning. A missing expected output key fails the case.

### Actual output schema

The pure-Blood `bml.conformance` binary writes one JSON file (numeric values below are illustrative; see the fixture files for exact expected values):

```json
{
  "schema": "bml.conformance.v1",
  "cases": [
    {
      "id": "array/add_f64_same",
      "status": "ok",
      "outputs": {"out": [[1.5, 1.5, -1.0], [6.0, 1.5, 0.0]]}
    },
    {
      "id": "linear/ridge_alpha1_intercept_true",
      "status": "ok",
      "outputs": {
        "coef": [0.8, -1.1, 0.4],
        "intercept": 0.3,
        "predict": [1.2, 0.7, 2.1, 0.4, 1.9, 1.1],
        "score": 0.98
      }
    },
    {"id": "some/error_case", "status": "error", "error": "VariantName"}
  ]
}
```

- `schema` must be `bml.conformance.v1` or `bml.conformance.v2`; `cases` is a list with unique `id`s; `status` is `"ok"` (requires `outputs` object) or `"error"` (requires string `error` naming the Blood variant).
- Case ids in the actual file may be in any order. Cases in the actual file that do not match any fixture are warned and ignored; fixtures absent from the actual file fail as missing.
- For a fixture with `expected.status == "error"`, the actual case must have `status == "error"` with the matching variant name (`"*"` in a fixture accepts any non-empty name). All Stage 1 fixtures currently expect `status == "ok"`.

## Historical Stage 1 coverage (77 fixtures)

| Module | Count | Cases and expected output keys |
| --- | --- | --- |
| `array` | 54 | `add`, `sub`, `mul`, `div` for `f64` and `f32`, each with same-shape `(2,3)`, broadcast row `(1,3)`, broadcast column `(2,1)` -> output `out`. Mixed `f64 op f32 -> f64` for each op -> `out`. `matmul_f64/f32` `(2,3)@(3,2)` -> `out`. `matvec_f64/f32` `(2,3)@(3,)` -> `out`. `transpose_f64/f32` -> `out`. `sum`/`mean` for `f64`/`f32` with `axis=None` scalar, `axis=None, keepdims=true` `(1,1)`, `axis=0`, `axis=1`, `axis=1, keepdims=true` -> `out`. |
| `preprocessing` | 6 | `scaler_{f64,f32}_mean_{true,false}_std_{true,false}` for `(true,true)`, `(false,true)`, `(true,false)` on a 5x3 matrix with a constant column -> `mean`, `var`, `scale`, `transform`, `inverse_transform`. |
| `linear` | 6 | `linear_regression_intercept_{true,false}`, `ridge_alpha{0p1,1}_intercept_{true,false}` on deterministic 8x3 full-rank data (seed 4101, condition number ~few) -> `coef`, `intercept`, `predict`, `score`. |
| `logistic` | 2 | `logistic_c1p0`, `logistic_c10p0` on deterministic overlapping 16x2 data (not linearly separable, seed 5201) -> `classes`, `coef`, `intercept`, `decision_function`, `predict_proba`, `predict`, `score`. |
| `metrics` | 5 | `accuracy_score_basic`, `mean_squared_error_basic`, `r2_score_basic`, `r2_score_constant_y_true`, `r2_score_constant_y_true_perfect` -> `score`. |
| `selection` | 2 | `train_test_split_shuffle_false_n8`, `train_test_split_shuffle_false_n10` (`test_size=0.25`, `shuffle=false`) -> `X_train`, `X_test`, `y_train`, `y_test`. |
| `pipeline` | 2 | `scaler_logistic` (`standard_scaler -> logistic_regression`, C=1.0) -> `scaler_mean`, `scaler_scale`, `coef`, `intercept`, `decision_function`, `predict_proba`, `predict`, `score`. `scaler_ridge` (`standard_scaler -> ridge`, alpha=1.0) -> `scaler_mean`, `scaler_scale`, `coef`, `intercept`, `predict`, `score`. |

Output shapes follow the oracle: `linear` `coef` is `[n_features]`, `intercept` a scalar (`0.0` when `fit_intercept=false`), `predict` `[n_samples]`, `score` a scalar (`R^2` on training data). `logistic` `classes` is `[2]` ascending `[0, 1]`, `coef` `[1, n_features]`, `intercept` `[1]`, `decision_function` `[n]`, `predict_proba` `[n, 2]` (column order = `classes`), `predict` `[n]` int labels, `score` accuracy. Pipeline logistic `predict`/`predict_proba`/`decision_function`/`score` are evaluated on `X_eval`/`y_eval`; pipeline ridge `predict`/`score` on `X_eval`/`y_eval`; `coef`/`intercept` are the weights on standardized features and original-scale intercept respectively.

## Tolerances and oracle notes

### Numeric tolerances

| Group | `rtol` | `atol` | Rationale |
| --- | --- | --- | --- |
| `f64` elementwise, transpose, reductions | `1e-12` | `1e-12` | summation/order differences only; transpose uses `0`/`0` (pure copy) |
| `f32` elementwise, matvec, reductions | `1e-5` | `1e-6` | a few float32 ulps |
| `f32` matmul | `2e-5` | `1e-5` | **Blood accumulates matmul in f64 then rounds f32**; NumPy f32 matmul rounds inside the kernel, so a few ulp difference is expected |
| linear / ridge / pipeline ridge | `1e-8` | `1e-9` | full-rank well-conditioned problem, Cholesky/normal-equation vs SVD differences negligible |
| logistic / pipeline logistic (params, decision, proba) | `1e-6` | `1e-7` | tight ground truth (`tol=1e-10`); covers optimizer-path differences |
| logistic `score` | `1e-9` | `1e-9` | discrete accuracy; labels stay away from the decision boundary |
| metrics | `1e-12` | `1e-12` | direct formula evaluation |

### StandardScaler (scikit-learn 1.10.0)

- Fixture outputs report **effective vectors**: `mean` is the centering vector actually applied (zeros when `with_mean=false`), `scale` is the divisor actually applied (ones when `with_std=false`), and `var` is always the population variance (`ddof=0`).
- scikit-learn 1.10 computes `mean_`, `var_`, `scale_` in **float64 even for float32 input**; `transform`/`inverse_transform` preserve the input dtype (float32). Expected stats descriptors are therefore `f64` and expected transforms are `f32` for `f32` inputs, compared with the `f32` tolerance (`1e-5`/`1e-6`).
- When `with_std=false`, scikit-learn sets `var_ = None` and `scale_ = None`; the fixture's `var` is `numpy.var(X_f64, axis=0)` and `scale` is the effective all-ones vector. When `with_std=true`, expected `mean`/`var`/`scale` are the sklearn attributes (`mean_` is reported as zeros when `with_mean=false` even though sklearn still stores a `mean_` attribute for variance computation).
- Zero-variance column (index 1, constant `2.5`): sklearn `_handle_zeros_in_scale` sets `scale = 1.0`, so the column is centered when `with_mean=true` (becomes `0.0`) and left unscaled; never divide by zero.
- `f32` inputs are exactly representable in the hard-coded 5x3 data (multiples of 0.5), so input fixture values are identical widened decimals.

### LinearRegression and Ridge

- Data: `RandomState(4101)`, `X = round(normal((8,3)), 4)`, `noise = round(0.15*normal(8), 6)`, `y = round(X @ [1.5, -2.0, 0.75] + 0.6 + noise, 6)`; rank 3, condition number recorded in metadata (asserted `< 10`).
- `LinearRegression`: ordinary least squares. `Ridge`: minimizes `||y - Xw - b||^2 + alpha ||w||^2` with `b` unpenalized when `fit_intercept=true`; `intercept = 0.0` when `fit_intercept=false`. `score` is `R^2` on the training data.

### Binary logistic regression: objective and scikit-learn 1.10 API

Blood's public objective (positive class = `classes[1]` = 1, classes sorted ascending, intercept unpenalized):

```
L(w, b) = sum_i log(1 + exp(-y_i * z_i)) + (1 / (2C)) * ||w||^2
z_i = x_i . w + b,   y_i = +1 if y_i == 1 else -1
```

`scikit-learn 1.10.0` changed the API: `C` is **deprecated** (FutureWarning, removal in 1.14) and replaced by `alpha = 1/C` with `l1_ratio=0` for pure L2. Its docstring objective is:

```
(1/n) * sum_i logloss_i + alpha * l1_ratio / n * ||w||_1 + 0.5 * alpha * (1 - l1_ratio) / n * ||w||^2
```

With `l1_ratio=0` and `alpha=1/C` this equals `(1/n) * [sum loss + (1/(2C)) * ||w||^2]`, which has the **same minimizer** as Blood's summed-loss objective. The gradient in `gen_logistic.py` was checked against finite differences, and both fixtures were minimized independently with `scipy.optimize.minimize(method="BFGS", jac=True, gtol=1e-12)` from zeros. Observed results (recorded under `metadata.objective_check` and `metadata.sklearn_1_10_api` in each fixture):

| Fixture | sklearn params | max abs coef diff vs SciPy optimiser | max abs intercept diff | objective(sklearn) - objective(SciPy) | grad inf norm at sklearn solution |
| --- | --- | --- | --- | --- | --- |
| `logistic/logistic_c1p0` | `C=1.0` / `alpha=1.0` | `3.05e-09` | `2.22e-09` | `8.88e-16` | `8.35e-09` |
| `logistic/logistic_c10p0` | `C=10.0` / `alpha=0.1` | `8.52e-11` | `1.47e-11` | `8.88e-16` | `1.38e-10` |
| `pipeline/scaler_logistic` | `C=1.0` / `alpha=1.0` on scaled X | `1.26e-09` | `6.95e-10` | `8.88e-16` | `3.61e-09` |

Conclusion: sklearn 1.10 lbfgs matches Blood's objective directly with **C unchanged** (no C rescaling needed). Both the supported `alpha=1/C` path and the deprecated `C=` path were fit and agree to `0.0` (bit-identical coefficients); the generator uses the `alpha` path to avoid FutureWarnings and records the `C=` comparison. The `C` value in fixture `options` is Blood's public regularization parameter; `options.alpha = 1/C` documents the sklearn 1.10 spelling.

Other logistic details:
- Data: first `RandomState` seed in 5201..5299 with both classes at least 6 samples, `cond(X) < 8`, and no separating hyperplane (checked with `scipy.optimize.linprog`). Seed 5201 is selected: classes `[6, 10]`, `cond(X) = 1.086`. Labels are `0/1` ints; target `y_i = +1` for class 1, `-1` for class 0.
- Fitted with `fit_intercept=true`, `solver="lbfgs"`, `tol=1e-10`, `max_iter=1000`, `l1_ratio=0.0`; convergence verified (no `ConvergenceWarning`, `n_iter_` recorded).
- `decision_function = X @ coef[0] + intercept[0]`; `predict_proba[:, 1] = sigmoid(decision_function)`, column 0 = `1 - p`; `predict = classes[argmax predict_proba]`; `score` = accuracy on the training data. Training/eval decision values are asserted to stay away from 0 (`min |decision| > 0.05`) so `predict` and `score` are stable under coefficient perturbations within tolerance.

### Metrics edge cases

- `accuracy_score`: 3-class integer labels, 4/6 correct.
- `mean_squared_error`: mean of squared errors with default `squared=True` semantics (plain MSE).
- `r2_score` with constant `y_true = [3,3,3,3]` and imperfect predictions `[2.5,3.0,3.5,3.0]`: sklearn's default `force_finite=True` returns **`0.0`** (not `-inf`, not NaN).
- `r2_score` with constant `y_true` and perfect predictions `[3,3,3,3]`: returns **`1.0`** (0/0 case handled by `force_finite=True`).

### Selection (train_test_split)

- `shuffle=false`, `test_size=0.25`, `train_size=null`, `stratify=null`, `random_state=null`.
- Row order is preserved: train rows are the leading indices, test rows are the trailing indices. `sklearn` rounds float `test_size` **up** with `ceil(test_size * n_samples)`: `n=8 -> 6 train / 2 test` (indices train `[0..5]`, test `[6,7]`); `n=10 -> 7 train / 3 test` (train `[0..6]`, test `[7,8,9]`). Index lists are recorded in `metadata.train_indices` / `metadata.test_indices`; judged outputs are the four returned arrays in sklearn order `X_train, X_test, y_train, y_test`.

### Pipeline end-to-end and save/reload

- Both pipelines are `sklearn.pipeline.Pipeline` with steps `[("scaler", StandardScaler(with_mean=True, with_std=True)), ("logistic" | "ridge", ...)]`, fit on `(X_train, y_train)` only; evaluation uses the fitted scaler on `X_eval` (6x2 hard-coded points for logistic; 4x3 seed-4102 points for ridge).
- `scaler_mean`, `scaler_scale` are the fitted scaler's float64 `mean_`/`scale_`; logistic `coef`/`intercept` are the weights on standardized features (shape `[1,2]`, `[1]`); ridge `coef` is `[3]` and `intercept` is scalar on the original y scale.
- Save/reload requirement: `options.save_reload_check = true` and `metadata.save_reload = {"required": true, "expectation": "bit_identical", "fields_checked": [...]}`. The Blood conformance binary should fit the pipeline, emit outputs, save the fitted pipeline with Blood's own format (no pickle), reload it, recompute all outputs, and verify reloaded outputs are **bit-identical** to pre-save outputs and within tolerance of the fixture. The judge itself compares one output set; the bit-identical pre/post-save check is the binary's responsibility. Fixture metadata lists the fields to compare.

## Self-checks (`check_fixtures.py`)

`check_fixtures.py` verifies:

1. Every `*.json` under `reference/fixtures/` parses, has schema `bml.conformance.v1` or `bml.conformance.v2`, unique ids, id == `<module>/<file stem>`, and matches the exact **444-case manifest** (`77` base Stage 1 + `367` extended; missing or extra ids fail).
2. Required fields, upstream versions vs `versions-stage1.json` and installed venv, valid descriptors (shape/data consistency, dtype-appropriate values), finite numeric inputs/outputs/options/metadata, legal comparators per output type, `f64`/`f32` only for `close`, `i64` only for `int_exact`, output-key contracts per module, provenance generator paths exist, logistic `objective_check` passes and is `< 1e-5`, pipeline save/reload metadata present, scaler zero-variance column recorded.
3. In-process judge self-tests on a synthetic actual file built from the fixtures: clean pass; `close` tolerance accept/reject at f64 and f32 tolerances; `int_exact` label mismatch rejects, integral floats accepted, fractional rejected; missing case counted; wrong status rejects; wrong shape rejects; flat-list leniency with warning; descriptor dtype mismatch rejects; extra actual case/output tolerated with warnings; error-status fixtures; `exact` comparator type strictness.
4. Judge CLI self-test via subprocess: clean synthetic actual exits `0` with `failed=0 missing=0`; tampered actual (value drift + dropped case) exits `1` with the two expected `FAIL` lines and `failed=2 missing=1`; wrong-schema actual exits `2`.

Fixture generation is deterministic: rerunning `gen_all.py` produces byte-identical files (no timestamps or environment-dependent values beyond pinned versions).

## Historical Stage 1 planning lock (`requirements-full.lock`)

`reference/requirements-full.lock` records the original un-split pin list created before the isolated per-oracle venvs existed:

```
numpy==2.5.5
scipy==1.18.1
pandas==3.1.2
statsmodels==0.15.0
scikit-learn==1.10.0
torch==2.16.0
```

Active oracle environments now isolate these packages across `reference/.venv`, `.venv-frame`, `.venv-statsmodels`, `.venv-torch`, and `.venv-vision-audio` as recorded in `reference/versions-stage1.json` and `reference/versions-external.json`. Do not install `torch` into `reference/.venv`.

## Adding or changing fixtures

1. Edit/add a generator under `reference/oracles/` using `common.make_fixture` and deterministic data (hard-coded or explicit `RandomState` in `datasets.py`); never use Blood RNG.
2. Add the id(s) to `expected_ids()` and, if a new module or output shape, `OUTPUT_KEYS`/`PIPELINE_OUTPUT_KEYS` in `check_fixtures.py`.
3. Run `gen_all.py`, then `check_fixtures.py`. Both must pass before committing fixtures.
4. Keep array data as nested lists in descriptors and keep float data finite; let `arr()` widen `f32` values exactly.

## Extended oracle fixtures (444 total)

The base 77 Stage 1 fixtures were expanded across 15 conformance modules covering every `bml.*` library package using `bml.conformance.v1` and `bml.conformance.v2`. `reference/check_fixtures.py`, `reference/judge.py`, and `reference/versions-external.json` validate all 444 fixtures.

| Module | Count | Generators | Dev environment | Upstream |
| --- | ---: | --- | --- | --- |
| `array` | 70 | `gen_array.py`, `gen_numeric_core.py`, `gen_linalg_array_ext.py`, `gen_p0_v2.py`, `gen_p1_v2.py`, `gen_p5_v2.py` | `reference/.venv` | NumPy 2.5.5 |
| `linalg` | 32 | `gen_numeric_core.py`, `gen_linalg_array_ext.py`, `gen_p0_v2.py`, `gen_p1_v2.py`, `gen_p2_v2.py` | `reference/.venv` | NumPy 2.5.5, SciPy 1.18.1 |
| `sci` | 71 | `gen_numeric_core.py`, `gen_sci_ext.py`, `gen_p0_v2.py`, `gen_p1_v2.py`, `gen_p2_v2.py`, `gen_p5_v2.py` | `reference/.venv` | SciPy 1.18.1, NumPy 2.5.5 |
| `frame` (+ `bml.sql`) | 22 | `gen_frame.py`, `gen_p0_v2.py`, `gen_p5_v2.py` | `reference/.venv-frame` | pandas 3.1.2 (+ sqlite3), NumPy 2.5.5 |
| `statsmodels` | 38 | `gen_statsmodels.py`, `gen_p0_v2.py`, `gen_p1_v2.py` | `reference/.venv-statsmodels` | statsmodels 0.15.0, SciPy 1.18.1, NumPy 2.5.5 |
| `preprocessing` | 6 | `gen_preprocessing.py` | `reference/.venv` | scikit-learn 1.10.0 |
| `linear` | 6 | `gen_linear.py` | `reference/.venv` | scikit-learn 1.10.0 |
| `logistic` | 2 | `gen_logistic.py` | `reference/.venv` | scikit-learn 1.10.0, SciPy 1.18.1 |
| `metrics` | 5 | `gen_metrics.py` | `reference/.venv` | scikit-learn 1.10.0 |
| `selection` | 2 | `gen_selection.py` | `reference/.venv` | scikit-learn 1.10.0 |
| `pipeline` | 3 | `gen_pipeline.py`, `gen_p0_v2.py` | `reference/.venv` | scikit-learn 1.10.0 |
| `ml` | 68 | `gen_ml_wave2.py`, `gen_ml_wave3.py`, `gen_p0_v2.py`, `gen_p1_v2.py`, `gen_p2_v2.py` | `reference/.venv` | scikit-learn 1.10.0 |
| `torch` (+ `bml.tokenizer` + `bml.llm`) | 87 | `gen_torch.py`, `gen_p0_v2.py`, `gen_p1_v2.py`, `gen_p5_v2.py`, `gen_p6_llm_tok.py` (10 Wave P6 cases), `gen_p7_wave.py` (4 Wave P7 cases) | `reference/.venv-torch` / `reference/.venv-vision-audio` | torch 2.16.0+cpu, NumPy 2.5.5 |
| `vision` | 15 | `gen_vision.py`, `gen_p1_v2.py`, `gen_p7_wave.py` (3 Wave P7 cases) | `reference/.venv-vision-audio` | torchvision 0.29.2+cpu, torch 2.16.0+cpu |
| `audio` | 17 | `gen_audio.py`, `gen_p1_v2.py`, `gen_p7_wave.py` (3 Wave P7 cases) | `reference/.venv-vision-audio` | torchaudio 2.11.1+cpu, torch 2.16.0+cpu |
| **Total (15 modules)** | **444** | **All generators above** | **Pinned isolated venvs** | **Pinned oracle versions** |

Commands:

```bash
reference/.venv/bin/python reference/oracles/gen_all.py
reference/.venv/bin/python reference/oracles/gen_ml_wave2.py
reference/.venv/bin/python reference/oracles/gen_ml_wave3.py
reference/.venv-torch/bin/python reference/oracles/gen_torch.py
reference/.venv-frame/bin/python reference/oracles/gen_frame.py
reference/.venv-statsmodels/bin/python reference/oracles/gen_statsmodels.py
reference/.venv-vision-audio/bin/python reference/oracles/gen_vision.py
reference/.venv-vision-audio/bin/python reference/oracles/gen_audio.py
reference/.venv/bin/python reference/oracles/gen_p1_v2.py --stage1-only
reference/.venv/bin/python reference/oracles/gen_p2_v2.py --stage1-only
reference/.venv-torch/bin/python reference/oracles/gen_p6_llm_tok.py
reference/.venv-vision-audio/bin/python reference/oracles/gen_p7_wave.py
reference/.venv/bin/python reference/check_fixtures.py
reference/.venv/bin/python reference/oracles/emit_blood_conformance.py
```

`emit_blood_conformance.py` generates `packages/conformance/generated_cases.blood` (444 embedded-input Blood cases); the compiled pure-Blood binary writes `stage1-actual.json`, and `judge.py` compares all 444 cases. `tools/stage1-e2e.sh` runs the complete flow, including tests and the standalone example. Frame inputs encode DataFrames as JSON strings in `inputs`; `Statsmodels/GLM` predicted means use `results.predict()` (not discrete `fittedvalues`, which is the linear predictor). PCA components are sign-canonicalized on both sides so each largest-absolute loading is positive. PyTorch SGD/Adam fixtures use fixed starting parameters and two optimizer steps, not RNG initialization.
