# Parity program

This directory records how `bml.*` packages compare with upstream Python libraries. It is a coverage and comparator contract, not a claim of full upstream feature equivalence. Upstream packages are used only as black-box test oracles by the dev-only harness under `reference/`; no upstream source or runtime is part of Blood packages.

## Oracle pins

Pins were verified in isolated dev-only virtual environments under `reference/` (`reference/requirements-stage1.lock`, `reference/versions-stage1.json`, and `reference/versions-external.json`).

| Upstream reference | Pinned version | Oracle environment | Used by |
| --- | --- | --- | --- |
| NumPy | `2.5.5` | `reference/.venv` (also in external venvs) | `bml.array`, `bml.linalg`, `bml.sci` |
| SciPy | `1.18.1` | `reference/.venv` | `bml.linalg`, `bml.sci`, `bml.statsmodels`, `bml.ml` |
| pandas | `3.1.2` | `reference/.venv-frame` | `bml.frame` |
| statsmodels | `0.15.0` | `reference/.venv-statsmodels` | `bml.statsmodels` |
| scikit-learn | `1.10.0` | `reference/.venv` | `bml.ml` |
| PyTorch | `2.16.0+cpu` | `reference/.venv-torch` | `bml.torch` |
| torchvision | `0.29.2+cpu` | `reference/.venv-vision-audio` (with Pillow `13.0.0`) | `bml.vision` |
| torchaudio | `2.11.1+cpu` | `reference/.venv-vision-audio` | `bml.audio` |
| Python standard library | CPython `3.12.3` | `reference/.venv` | `bml.core` spot checks only |

## Coverage statuses

Each package scorecard uses exactly these status values:

- `parity`: target semantic parity with the upstream API family under the comparator policy. The Blood API shape may still differ.
- `adapted`: a Blood-native equivalent with a documented difference in API shape, format, random stream, or non-identifiable behavior.
- `excluded`: intentionally out of scope, with the reason recorded.
- `pending`: not yet implemented or not yet classified. A family under implementation stays `pending` until its behavior is settled and evidence is recorded.

Status is a coverage classification, not evidence. Scorecards also record implementation state (`built`, `partial`, `not started`) and oracle evidence (`passed` cassette names/counts, or `none yet`).

## Scorecards

| Package | Upstream | Unit tests | Cassettes | Current coverage summary |
| --- | --- | --- | --- | --- |
| [`bml.core`](core.md) | Project-defined; CPython 3.12.3 spot checks | 4 | indirect | Typed `Error`, SplitMix64 RNG, CRC-32, little-endian helpers, `BML1` sealed envelope |
| [`bml.array`](array.md) | NumPy 2.5.5 | 12 | 58 | Owned 1D `Vector`, 2D `Array`, strided `NdArray` views/slice/permute/transpose, N-D broadcasting and axis reductions, non-finite masks |
| [`bml.linalg`](linalg.md) | NumPy 2.5.5, SciPy 1.18.1 | 39 | 14 | Dense f64 `solve`, `solve_matrix`, `inv`, `det`, `lu`, `cholesky`, `qr`, `eigh`, `eig`, `svd`, `lstsq`, `pinv`, `matrix_rank`, `expm`, norms |
| [`bml.sci`](sci.md) | SciPy 1.18.1, NumPy 2.5.5 | 40 | 48 | Special functions, 8 probability distributions, hypothesis tests, quadrature/RK4 ODE, root finding/optimization, 1D/cubic spline interpolation, FFT, signal, spatial, CSR sparse + CG |
| [`bml.frame`](frame.md) | pandas 3.1.2 | 27 | 18 | Typed masked `Column`/`DataFrame`, arithmetic, selection/filter/sort, joins, groupby, `pivot_table`/`melt`/`get_dummies`, rolling/expanding/EWM windows, string/categorical/ISO-date ops, CSV/TSV, `BMDF` sealed codec |
| [`bml.statsmodels`](statsmodels.md) | statsmodels 0.15.0, SciPy 1.18.1 | 39 | 25 | OLS/WLS/GLS, general `Glm` (6 families, links, offset/exposure), `Logit`/`Probit`/`Poisson`/`NegativeBinomial`, `Rlm` Huber/`RidgeOls`, diagnostics + HC0..HC3, `AutoReg`/SES/`Holt`/seasonal decompose/ACF/PACF/Ljung-Box/ADF, `KaplanMeier`, `BMSM` codec |
| [`bml.ml`](ml.md) | scikit-learn 1.10.0, SciPy 1.18.1 | 116 | 52 | Linear/Ridge/Lasso/ElasticNet/SGD/Huber, Logistic, Scalers/Imputer/OneHot/Polynomial, SelectKBest/RFE/VarianceThreshold, KNN, NB, CART, Bagging/RF/AdaBoost/GBR, SMO SVM/SVR, RBF GP, KMeans, PCA, Isotonic, GMM, KFold/GridSearchCV, `BMML`/`BMS4`/`BMW3` codecs |
| [`bml.torch`](torch.md) | PyTorch 2.16.0+cpu | 44 | 58 | Explicit `Session`/`Tape` N-D autograd, elementwise/reduction/shape ops, `Linear`/`Mlp`/`Sequential`, `Conv2d`/pooling, `LayerNorm`/`BatchNorm`, `Dropout`, `Embedding`, `Rnn`/`Gru`/`Lstm`, SDPA/`MultiHeadAttention`/`TransformerEncoderLayer`, SGD/Adam/RMSprop/Adagrad, LR schedulers, `DataLoader`, grad clip, `BMTP`/`BMT2` codecs |
| [`bml.vision`](vision.md) | torchvision 0.29.2+cpu | 8 | 8 | `ImageTensor` (`CHW` f64 + PPM/PGM pure-Blood codecs), deterministic/seeded image transforms, `Box`/`box_iou`/`nms`, `ImageDataset`, `SmallConvNet` (`BMV1` sealed weights) |
| [`bml.audio`](audio.md) | torchaudio 2.11.1+cpu | 7 | 7 | `Waveform` + pure-Blood PCM16 WAV codec, `hann_window`, `stft`/`istft`, `spectrogram`, HTK/Slaney `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, ortho DCT-II `mfcc`, linear/sinc `resample`, SpecAugment masking, `AudioDataset`, `AudioClassifier` (`BMA1` sealed weights) |
| `bml.examples` | Pure-Blood synthetic + 6 real-dataset demos (`datasets/`) | 18 | - | End-to-end sealed reload workflows across every core package |
| [`bml.gpu`](../../packages/gpu) | Opt-in CUDA PTX | 8 | CPU/CUDA parity | Runtime `dlopen("libcuda.so.1")` PTX kernels with automatic CPU fallback |

## Verified 288-cassette breakdown across 15 modules

`tools/stage1-e2e.sh` regenerates all fixtures, emits `packages/conformance/generated_cases.blood`, runs `artifacts/bml-conformance`, and verifies `reference/judge.py` with **288 passed, 0 failed, 0 missing**:

| Fixture module (`reference/fixtures/<module>/`) | Target package | Oracle | Cassettes |
| --- | --- | --- | --- |
| `array` | `bml.array` | NumPy 2.5.5 | 58 |
| `linalg` | `bml.linalg` | NumPy 2.5.5, SciPy 1.18.1 | 14 |
| `sci` | `bml.sci` | SciPy 1.18.1, NumPy 2.5.5 | 48 |
| `frame` | `bml.frame` | pandas 3.1.2 | 18 |
| `statsmodels` | `bml.statsmodels` | statsmodels 0.15.0 | 25 |
| `preprocessing` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 6 |
| `linear` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 6 |
| `logistic` | `bml.ml` (Stage 1) | scikit-learn 1.10.0, SciPy 1.18.1 | 2 |
| `metrics` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 5 |
| `selection` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 2 |
| `pipeline` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 2 |
| `ml` | `bml.ml` (Stage 4 waves 2-3) | scikit-learn 1.10.0 | 29 |
| `torch` | `bml.torch` | PyTorch 2.16.0+cpu | 58 |
| `vision` | `bml.vision` | torchvision 0.29.2+cpu | 8 |
| `audio` | `bml.audio` | torchaudio 2.11.1+cpu | 7 |
| **Total (15 modules)** | **All pure-Blood packages** | **Pinned dev-only venvs** | **288** |

## Comparator policy

The comparator checks semantics, not representations. Error messages, tracebacks, repr formatting, memory layout, and iteration order of unordered containers are not compared.

### Exact comparisons

Shapes, dtypes, boolean outputs, integer counts, indices, fitted labels after allowed matching, missing-value masks, and error categories are exact. Multi-output functions compare each output under its own dtype and policy.

### Float tolerances

Finite values pass when:

```text
abs(blood - oracle) <= atol + rtol * abs(oracle)
```

Default profiles:

| Profile | atol | rtol |
| --- | --- | --- |
| `f64.default` | 1e-12 | 1e-9 |
| `f32.default` | 1e-6 | 1e-5 |

- A case may override a tolerance only with a recorded `tolerance` override and reason in the cassette and a matching note in the package scorecard (for example iterative coordinate descent, SMO dual solvers, IRLS, or windowed-sinc resampling).
- Do not loosen tolerances ad hoc to make a failing run pass. Fix the cause or record an approved family override.
- `close` numeric comparison is the default; `int_exact` and `exact` compare integer, boolean, string, mask, and label outputs.

### NaN and Inf masks

- Positions of NaN, +Inf, and -Inf must match the oracle exactly, including the sign of infinity.
- Finite positions are compared with the tolerance formula. NaN payload bits are ignored.
- Missing values in tabular data are represented by explicit validity masks and follow the exact-position rule.

### Non-identifiability

| Case | Rule |
| --- | --- |
| PCA loadings, singular vectors, eigenvectors | Compare explained variance or singular values, sorted eigenvalue pairs, or canonicalized sign rules (largest absolute component positive, lowest-index tie-break). |
| Clustering labels | Match clusters by partition equivalence / Hungarian overlap before comparing labels and centers; compare inertia directly. |
| Mixture component order | Compare permutation-invariant log-likelihood / density first, or sort components deterministically by weight/mean key. |
| Iterative optimization | Inject identical starting values or deterministic initializations and compare objective, predictions, and converged parameters where unique. |
| Random draws | Use injected draws or deterministic parameters in oracle cassettes; SplitMix64 stream tests are separate unit tests. |

### Error categories

Failed calls compare error categories (`bml.core.Error` variants such as `ShapeMismatch`, `DimensionMismatch`, `NoConvergence`, `Singular`, `InvalidLabels`, `NonFinite`, `InvalidConfig`, `InvalidFormat`, `ChecksumMismatch`), never error message text.

## Explicit exclusions across the program

- Python pickle, joblib, and zip-pickle checkpoint formats, including PyTorch `.pt` and `.pth` loading.
- Python C API, Cython extensions, `cpp_extension` builds, and runtime loading of upstream Python native extensions.
- Object dtype and arbitrary Python objects, callbacks stored in model fields, and Python subclass or dispatch hooks.
- Notebook display, HTML reprs, plotting, and plot rendering.
- Python formula evaluation, `eval`, and arbitrary code execution strings.
- Upstream RNG stream parity (parity uses SplitMix64 known-answer tests and deterministic/injected parameters).
- Network downloads during tests, bundled pretrained checkpoints, and machine-specific formatting.
