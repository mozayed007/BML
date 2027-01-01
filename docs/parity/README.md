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
| [`bml.array`](array.md) | NumPy 2.5.5 | 41 | 70 | Owned 1D `Vector` (with `stable_sum`), 2D `Array`, zero-copy strided `NdArray`/`F32NdArray`/`ComplexNdArray`/`BoolNdArray`/`I64NdArray`/`U8NdArray`, pure-Blood `.npy`/`.npz` codecs, N-D broadcasting and axis reductions, non-finite masks, BLIS `6x8` `f64` & `6x16` `f32x8` FMA GEMM, SIMD Cody-Waite `exp`, zero-alloc `SimdBlas` / `blas.Blas` service bridge (`caps: []`) |
| [`bml.linalg`](linalg.md) | NumPy 2.5.5, SciPy 1.18.1 | 53 | 32 | Dense f64 row-equilibrated `solve`, `solve_matrix`, `inv`, `slogdet`, `det`, `lu`, `cholesky`, `qr`, Householder `DSYTRD`+`DSTEQR` `eigh`, `eigh_generalized`, `DGEBAL` `balance` + `DTREVC` `eig`/`eig_vectors`, `schur`, QR-preconditioned unclamped `svd`, `lstsq`, `pinv`, `matrix_rank`, `expm`, PSD/semi-simple `sqrtm`, `O(N^2)` Al-Mohy/Higham `logm`, `solve_sylvester`, norms |
| [`bml.sci`](sci.md) | SciPy 1.18.1, NumPy 2.5.5 | 75 | 71 | Special functions, 8 probability distributions, hypothesis tests, quadrature/RK4, Dormand-Prince 5(4) `solve_ivp_rk45_rhs`/`solve_ivp_rk45_eval`/`solve_ivp_rk45_try_rhs`, and stiff implicit `solve_ivp_bdf` ODEs, root finding/optimization/`linprog` (Simplex + hardened large-scale Mehrotra `linprog_ipm`)/`linprog_mip`, centered `polyfit_centered`/`polyfit_eval` & 1D/cubic spline interpolation, radix-2 + Bluestein `O(n log n)` FFT, signal, N-D (`1D`..`4D`) separable `ndimage` (`uniform_filter_nd`, `gaussian_filter_nd`), N-D grey/binary morphology, exact `O(N)` anisotropic Felzenszwalb-Huttenlocher `distance_transform_edt`, spatial, `O(nnz)` `Csr` (`scale`/`add`/`sub`/`transpose`) + zero-alloc CG |
| [`bml.frame`](frame.md) | pandas 3.1.2 (+ sqlite3 via `bml.sql`) | 46 | 22 | Typed masked `Column`/`DataFrame`, arithmetic, selection/filter/sort, joins, groupby, `pivot_table`/`melt`/`get_dummies`, local-anchor Welford + finite-guarded Neumaier `O(min(window, n))` rolling/expanding/EWM windows, string/categorical/ISO-date ops, CSV/TSV + official `csv`/`arrow` IPC + pure-Blood Snappy/uncompressed/dictionary/multi-row-group `parquet` reader/writer (`from_parquet_bytes_projected`, `to_parquet_bytes`), `BMDF` sealed codec, `std.Tape` shrinkable property proofs (`caps: []`) |
| [`bml.statsmodels`](statsmodels.md) | statsmodels 0.15.0, SciPy 1.18.1 | 66 | 38 | OLS/WLS/GLS (whitened TSS/`R^2`/`F`), general `Glm` (6 families, links, offset/exposure), `Gee` (Independence/Exchangeable/AR(1), Liang-Zeger sandwich), `MixedLm` (profiled REML/MLE, random intercept/slopes, BLUP), `Logit`/`Probit`/`Poisson`/`NegativeBinomial`, `Rlm` Huber/`RidgeOls`, whitened diagnostics + HC0..HC3, `AutoReg`/`Var`(p)/SES/`Holt`/seasonal decompose/ACF/PACF/Ljung-Box/ADF, `KalmanFilter`/`Sarimax`, `KaplanMeier`/`CoxPH`, `BMSM` codec |
| [`bml.ml`](ml.md) | scikit-learn 1.10.0, SciPy 1.18.1 | 178 | 92 | `HistGradientBoosting{Regressor,Classifier}` (256-bin `NaN` routing), SoA trees (`@soa`) + calibrated CART/RF (`oob_score`, `permutation_importance`)/Bagging/SAMME AdaBoost/GBR, zero-alloc multi-layer `Hnsw` ANN index, `TruncatedSVD` (dense & `Csr`), `O(n^2 p)` dual `Ridge`, LRU-cached Platt `SvmClassifier` & kernelized `SvmRegressor`, open `FeaturePipeline`/`ColumnTransformer`, OOF `TargetEncoder`/`GroupImputer`/`OrdinalEncoder`/`FrequencyEncoder`/`CyclicalTransformer`/`SplineTransformer`, `CalibratedClassifierCV`, `SimplexBlender`/OOF `Stacking`, QR/SVD Linear, Lasso/ElasticNet/SGD/MAD Huber, Logistic, KNN, NB, RBF GP, KMeans, DBSCAN, SpectralClustering, TSNE, UMAP, PCA, Isotonic, GMM, OneVsRest{Logistic,Svm}, CountVectorizer/Tfidf*, `NaN`-tolerant CV/`GroupKFold`/`TimeSeriesSplit`/GridSearchCV, `BMML`/`BMS4`/`BMW3` codecs (`caps: []`) |
| [`bml.torch`](torch.md) | PyTorch 2.16.0+cpu | 83 | 83 | Explicit `Session`/`Tape` N-D (`1D`..`5D`) autograd, unified `TensorBackend` (`CpuTensorBackend`, `MixedPrecisionConfig` `Fp32`/`Bf16`/`Fp16`, dynamic `GradScaler`) and `Trainer` (`TrainMode`, `ParamGroup`, `WarmupCosineLr`, `OneCycleLr`, `EarlyStopping`, `EmaWeights`, `BatchAugment`), `gelu`/`silu`, grouped/dilated `Conv1d`/`Conv2d`, `Conv3d`/`ConvTranspose1d`/`ConvTranspose2d`/pooling, `LayerNorm`/`BatchNorm`, `Dropout`, zero-clone `Embedding`, `Rnn`/`Gru`/`Lstm`, SDPA/`MultiHeadAttention`/`TransformerEncoderLayer`, SGD/Adam/AdamW/RMSprop/Adagrad, `DataLoader`, grad clip, official `gguf` v2/v3 loader (`F32`/`F16`/`F64`/`Q8_0`/`Q4_0`/`Q4_1` + `Q4_K`/`Q5_K`/`Q6_K`/`Q8_K`), HuggingFace `safetensors` v1 reader/writer, `BMTP`/`BMT2` codecs, plus 10 Wave P6 tokenizer and LLM cassettes in `torch/` |
| [`bml.tokenizer`](../../packages/tokenizer) | HuggingFace `tokenizers` / GGUF | 13 | SmolLM2 HF parity + `torch/*` | Pure-Blood (`caps: []`) GPT-2/Llama-3/Qwen2 Byte-Level BPE, SentencePiece Unigram Viterbi DP, HF `tokenizer.json`, GGUF v2/v3 vocab loader, and `ChatTemplateKind` chat template formatting (ChatML and model-family auto-detection) |
| [`bml.llm`](../../packages/llm) | PyTorch + `gguf` + HF `transformers` | 18 | SmolLM2 + `torch/*` | Pure-Blood (`caps: []`) Llama/Qwen2 dense `LlamaModel` and quantized `QuantLlamaModel` (7.52x `Q8_0` compression), static `KvCache`, NeoX/Interleaved `RotaryEmbedding`, GQA, `SwiGluMlp`, `RmsNorm`/`BackendRmsNorm`, `TextGenerator`, `QuantTextGenerator`, `embed_tokens`, zero-PCIe `LoraAdapter` (`BMLR` CRC-32), verified end to end on `SmolLM2-135M-Instruct-Q8_0.gguf` ([llm-verification.md](../llm-verification.md)) |
| [`bml.vision`](vision.md) | torchvision 0.29.2+cpu | 23 | 12 | `ImageTensor` (`CHW` f64 + PPM/PGM + official `image` PNG/JPEG/WebP/BMP/QOI/GIF/TGA/TIFF/Lanczos codecs), deterministic/seeded image transforms, `Box`/`box_iou`/`nms`, `ImageDataset`, `SmallConvNet` (`BMV1`), `BatchNorm2d`, `ResidualBasicBlock`, `ResNet` (`resnet18`/`resnet34`), `bml.vision.Transformer` (`vit_b_16`) (`TensorBackend` + `BMT2`) |
| [`bml.audio`](audio.md) | torchaudio 2.11.1+cpu | 22 | 14 | `Waveform` + WAV PCM16 + official RFC 9639 `flac` codecs, `hann_window`, `stft`/`istft`, `spectrogram`, HTK/Slaney `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, ortho DCT-II `mfcc`, linear/sinc `resample`, SpecAugment masking, `bml.audio.Dataset`, `bml.audio.Classifier` (`BMA1`), depthwise `ConformerEncoder` (`TensorBackend`), `ctc_loss`/`ctc_greedy_decode`, 4D-broadcast `RnntModel` (`BMT2`) |
| `bml.examples` | Pure-Blood synthetic + 6 real-dataset + official `.Blood` pkg demos (`datasets/`) | 19 | - | End-to-end sealed reload workflows across every core package |
| [`bml.ptx`](../../packages/ptx) | Standalone pure-Blood PTX compiler (`caps: []`, `deps: []`, zero FFI) | 7 | pure-Blood | Typed PTX IR, verifier, emitter, `f16`/`bf16`/`fp8` codecs, `sm_70` training/CNN/SDPA/GEMM and LLM (`rmsnorm_f32`/`rope_f32`/`swiglu_f32`/`dequant_gemv_q4_0_f32`) and `sm_89` Tensor Core generators, warp-cooperative NVPTX64 kernels |
| [`bml.sql`](../../packages/sql) | Opt-in pure-Blood `:memory:` SQL (`pkg/bsqlite` vs `sqlite3`/pandas) | 6 | `frame/bsqlite_sql_queries` | Bidirectional `DataFrame` <-> `:memory:` `bsqlite` bridge (`SELECT`/`WHERE`/`GROUP BY`/`HAVING`/`JOIN`/CTEs/window functions, `caps: [.Clock, .Fs, .Random, .Stdio]`) |
| [`bml.serve`](../../packages/serve) | Opt-in pure-Blood HTTP + MCP LLM server (`pkg/http`, `pkg/mcp`) | 3 | loopback HTTP/MCP + SmolLM2 | OpenAI-compatible `/v1/completions`, `/v1/chat/completions`, and `/v1/embeddings`, Streamable HTTP `/mcp`, `--stdio` MCP (including `bml_embed`), and `--eval-gguf` CLI with `--quant` and `--chat` ChatML formatting (sole `DT_NEEDED = [libc.so.6]`) |
| [`bml.gpu`](../../packages/gpu) | Opt-in CUDA PTX | 52 | CPU/CUDA parity | Runtime `dlopen("libcuda.so.1")` PTX ISA 7.0 and 8.7 (`sm_89` Tensor Cores `f16`/`bf16`/`fp8`), `sm_70` LLM PTX kernels, VRAM-resident `bml.gpu.LlamaModel` / `bml.gpu.TextGenerator` (`Q8_0` at 251.03 tok/s on Tesla T4, 0 H2D transfers during generation), warp-cooperative Blood->NVPTX64 kernels, `pub linear struct` `bml.gpu.Session` and `bml.gpu.Autograd` (`close(move ...)`), `GpuComputeDriver`, `GpuTensorBackend` 5-architecture + LoRA/`BackendRmsNorm` zero-PCIe training (`pci_step_transfers() == 0`), topological scratch-lifetime VRAM buffer aliasing, `pkg/verify` `Model`/`Sut` proofs, CPU fallback (verified on RTX 4070 Ti SUPER `sm_89` and Colab Tesla T4 `sm_75`) |
| [`bml.openblas`](../../packages/openblas) | Opt-in OpenBLAS `blas.Blas` layer | 3 | `SimdBlas` parity | Runtime `dlopen("libopenblas.so.0")` `cblas_dgemm`/`cblas_sgemm` (`DT_NEEDED = [libc.so.6]`, excluded from default binary deps, automatic `SimdBlas` fallback under `BML_OPENBLAS_DISABLE=1`) |
| [`bml.parallel`](../../packages/parallel) | Opt-in deterministic `std.tasks` parallelism | 6 | `1T == 4T` bit-identical | Pure-Blood `caps: [.Scheduler]` multicore `matmul_par`/`matmul_nt_par` and parallel `fit_random_forest_*_par`/`fit_hist_gbdt_*_par` with `pkg/verify` seeded fiber-determinism proofs separated from `caps: []` default libraries |
| [`bml.micro`](../../benchmarks/micro) | Microbenchmarks and freestanding `wasm32` | 3 | `1T == 4T` SHA-256 | Native `blood bench` (`std.perf.Bencher`), full-element IEEE-754 SHA-256 `1T == 4T` invariance, and freestanding `wasm32-unknown-unknown` core build |

Workspace total verified on `blood 0.0.30`: **721 passing unit tests** across 22 workspace members (`bml.conformance` and `benchmarks/kaggle/blood` contain 0 unit tests) and **434 passing conformance cassettes** across 15 modules.

## Verified 434-cassette breakdown across 15 modules (`bml.conformance.v1` / `v2`)

`tools/stage1-e2e.sh` (and remote Colab GPU verification via `tools/run-llm-gpu-verify.sh` and `tools/bml_colab.ipynb`) regenerates all fixtures, emits `packages/conformance/generated_cases.blood` (`ok: 0 lint findings`), runs `artifacts/bml-conformance` on `blood 0.0.30`, and verifies `reference/judge.py` (including 6 `--plant-bug` mutant self-tests and the Wave P2-P6 mutant falsification gates) with **434 passed, 0 failed, 0 missing** (see also [upstream-anomaly-watch.md](../upstream-anomaly-watch.md) for the upstream compiler and `pkg/*` audit):

| Fixture module (`reference/fixtures/<module>/`) | Target package | Oracle | Cassettes |
| --- | --- | --- | --- |
| `array` | `bml.array` | NumPy 2.5.5 | 70 |
| `linalg` | `bml.linalg` | NumPy 2.5.5, SciPy 1.18.1 | 32 |
| `sci` | `bml.sci` | SciPy 1.18.1, NumPy 2.5.5 | 71 |
| `frame` | `bml.frame` (+ `bml.sql`) | pandas 3.1.2 (+ sqlite3) | 22 |
| `statsmodels` | `bml.statsmodels` | statsmodels 0.15.0 | 38 |
| `preprocessing` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 6 |
| `linear` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 6 |
| `logistic` | `bml.ml` (Stage 1) | scikit-learn 1.10.0, SciPy 1.18.1 | 2 |
| `metrics` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 5 |
| `selection` | `bml.ml` (Stage 1) | scikit-learn 1.10.0 | 2 |
| `pipeline` | `bml.ml` (Stage 1 + Wave P0) | scikit-learn 1.10.0 | 3 |
| `ml` | `bml.ml` (Stage 4 + Waves P0-P2) | scikit-learn 1.10.0 | 68 |
| `torch` | `bml.torch` (+ `bml.tokenizer` + `bml.llm`) | PyTorch 2.16.0+cpu | 83 |
| `vision` | `bml.vision` | torchvision 0.29.2+cpu | 12 |
| `audio` | `bml.audio` | torchaudio 2.11.1+cpu | 14 |
| **Total (15 modules)** | **All pure-Blood packages** | **Pinned dev-only venvs** | **434** |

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
