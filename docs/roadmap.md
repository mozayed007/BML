# Roadmap

Stages are ordered by dependency and verification evidence. A stage milestone is complete only when every exit gate passes on the pinned Blood 0.0.29 compiler and pinned dev-only Python oracle environments (`bash tools/stage1-e2e.sh`). Remaining long-tail upstream families stay explicitly marked `pending` in [docs/parity/](parity/README.md).

## Status markers

- `[x]` implemented and covered by passing unit tests and/or oracle conformance cassettes.
- `[~]` partially implemented or broader multi-year depth still open.
- `[ ]` pending.

## Stage 0: Bootstrap and contracts

Goal: make the compiler, workspace, oracle pins, fixture format, and core architectural contracts reproducible.

- [x] Checksummed Blood 0.0.29 bootstrap script for Linux x86_64 and arm64: `tools/bootstrap-blood.sh`.
- [x] Workspace manifest `workspace.blood` with `members: ["packages/*", "benchmarks/kaggle/blood", "benchmarks/micro"]`.
- [x] `bml.core` implemented with 4 unit tests: typed `Error`, `SplitMix64` RNG, IEEE CRC-32, little-endian helpers, `BML1` sealed envelope codec.
- [x] `bml.array` foundation implemented with unit tests.
- [x] Architecture, parity policy, benchmark policy, and ADRs 0001 to 0005 recorded.
- [x] Dev-only Python reference harness and pinned locks recorded (`reference/requirements-stage1.lock`, `reference/versions-stage1.json`, `reference/versions-external.json`).
- [x] Cassette schema `bml.conformance.v1` / `bml.conformance.v2` and self-tested judge (`reference/check_fixtures.py`, `reference/judge.py`) verified.

**Stage 0 status: complete.**

## Stage 1: Walking skeleton

Goal: end-to-end pure-Blood tabular ML workflows from input to fitted model, metrics, sealed persistence, and oracle comparison.

- [x] `bml.array` f32/f64 1D `Vector` and dense 2D `Array` arithmetic, 2D broadcasting, matmul/matvec, and reductions.
- [x] `bml.ml` Stage 1 estimators (`StandardScaler`, `LinearRegression`, `Ridge`, `LogisticRegression`), `Pipeline`, `train_test_split`, and core metrics.
- [x] Versioned CRC-32 model persistence (`BMML` v1 inside `BML1` envelope) with corruption/truncation rejection tests.
- [x] Pure-Blood `bml.conformance` replay binary and `reference/judge.py` passing all 77 Stage 1 cassettes.
- [x] Synthetic and CSV workflows in `bml.examples` plus one-command proof `tools/stage1-e2e.sh`.

**Stage 1 status: complete** (77/77 Stage 1 cassettes passing).

## Stage 2: Numeric core and linear algebra

Goal: dense/strided N-D arrays, dense linear algebra, and scientific computing routines with oracle parity.

- [x] `bml.array` arbitrary-rank strided f64 `NdArray` / `F32NdArray` / `U8NdArray` (`slice`, `slice_axis`, `permute`, `transpose`, `reshape`, `to_contiguous`, N-D broadcasting, arbitrary-axis reductions, NaN/+Inf/-Inf masks), `Vector.stable_sum` (Neumaier compensated summation), `ComplexNdArray` (N-D broadcasting arithmetic, `conj`/`abs`/`angle`, views, `matmul_2d`, reductions), `BoolNdArray`/`I64NdArray` boolean & integer fancy indexing (`mask_select`, `where_mask`, `take_flat`, `take_axis`, `argsort_f64`), pure-Blood NumPy `.npy` v1.0/v2.0 and `.npz` (ZIP/ZIP64) codecs, cache-packed BLIS `6x8` `f64x4` and `6x16` `f32x8` SIMD FMA GEMM, SIMD Cody-Waite `exp`, plus official `blas` (`blas.Blas` service bridge and zero-alloc general `SimdBlas` layer; deterministic `std.tasks` `matmul_par` in opt-in `bml.parallel`) (**41 tests, 70 cassettes pass**).
- [x] `bml.linalg` dense f64 row-equilibrated `solve`, `solve_matrix`, `inv`, `slogdet`, `det`, `lu`, `cholesky`, `qr` (`qr_r_and_qty`), Householder `DSYTRD`+`DSTEQR` `eigh`, `eigh_generalized`, general `eig` and `DGEBAL`+`DTREVC` `eig_vectors`, real `schur`, QR-preconditioned unclamped `svd`, `lstsq`, `pinv`, `matrix_rank`, `expm`, `sqrtm`, `O(N^2)` Al-Mohy/Higham `logm`, `solve_sylvester`, and matrix norms (**53 tests, 32 cassettes pass**).
- [x] `bml.sci` special & incomplete functions, 8 probability distributions (`Normal`, `StudentT`, `ChiSquare`, `Exponential`, `GammaDist`, `BetaDist`, `PoissonDist`, `BinomialDist`), hypothesis tests (`ttest_1samp`, `ttest_ind`, `chi2_contingency`, `ks_1samp`, `mannwhitneyu`), quadrature (`trapezoid`, `simpson`, adaptive `quad`), explicit `solve_ivp_rk4`, Dormand-Prince 5(4) `solve_ivp_rk45_rhs`/`solve_ivp_rk45_eval`/`solve_ivp_rk45_try_rhs`, and stiff implicit `solve_ivp_bdf`, optimization (`brentq`, `minimize_scalar_golden`, `nelder_mead`, SVD `least_squares`, two-phase Simplex `linprog`, hardened large-scale Mehrotra interior-point `linprog_ipm` with Ruiz equilibration, sparse CSR normal equations, and Farkas/Phase-I infeasibility/unboundedness certification, branch-and-bound `linprog_mip`), centered `polyfit_centered`/`polyfit_eval`, `interp1d_linear` and `CubicSpline`, radix-2 SoA `FftPlan` and modular-phase Bluestein `O(n log n)` `fft`, signal processing (`lfilter`, `periodogram`, `welch`, windows), N-D (`1D`..`4D`) separable `ndimage` (`uniform_filter_nd`, `gaussian_filter_nd`), N-D grey/binary morphology, exact `O(N)` anisotropic Felzenszwalb-Huttenlocher `distance_transform_edt`, spatial distances/KNN, and `O(nnz)` `Csr` sparse matrices (`scale`, `add`, `sub`, `transpose`, `matvec`, zero-allocation SIMD `solve_cg`) (**75 tests, 71 cassettes pass**).
- [x] Reproducible `--release --opt 3 --lto thin` CPU benchmarks, native `blood bench`, and full-element IEEE-754 SHA-256 `1T == 4T` invariance recorded in [benchmarks.md](benchmarks.md) following [benchmark-policy.md](benchmark-policy.md).

**Stage 2 status: v1 + Waves P2/P4/P5 target families complete** (173 numeric-core cassettes passing across `array`, `linalg`, and `sci`).

## Stage 3: Frame and statistical models

Goal: typed masked tabular analytics and cross-sectional, generalized linear, robust, survival, and time-series statistical models without formula eval or pickle.

- [x] `bml.frame`: typed columns (`F64`, `F32`, `I64`, `Bool`, `Str`) with validity masks, selection/filtering/null-last sort, null-propagating column & DataFrame arithmetic, `inner_join`/`left_join`, `groupby_agg`, `pivot_table`/`melt`/`get_dummies`, local-anchor Welford + finite-guarded Neumaier `O(min(window, n))` `rolling_*`/`expanding_*`/`ewm_mean`, string/categorical/ISO-date helpers, CSV & TSV parser/exporter, official `csv`/`arrow` (`RecordBatch` + IPC stream) bridges, pure-Blood Snappy/uncompressed/dictionary/multi-row-group `parquet` DataFrame reader and writer (`from_parquet_bytes_projected`, `to_parquet_bytes`), `BMDF` sealed binary codec, and `std.Tape` shrinkable property proofs (`caps: []`), plus opt-in `bml.sql` (`packages/sql`, `:memory:` `pkg/bsqlite` <-> `DataFrame` SQL bridge for `SELECT`/`WHERE`/`GROUP BY`/`HAVING`/`JOIN`/CTEs/window functions) - **46 `bml.frame` + 6 `bml.sql` tests, 22 pandas/SQL cassettes pass**.
- [x] `bml.statsmodels`: `Ols`, `Wls`, `Gls` (whitened TSS/`R^2`/`F`), 6-family `Glm` (Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial with links and offset/exposure), `Gee` (clustered Gaussian/Binomial/Poisson with `Independence`/`Exchangeable`/`Ar1` correlation and Liang-Zeger sandwich SEs), `MixedLm` (exact profiled REML/MLE random-intercept and random-slope mixed effects with BLUP random effects), `Logit`, `Probit`, `Poisson`, `Rlm` Huber-T, `RidgeOls`, whitened OLS/WLS/GLS influence & specification diagnostics (`hat_diagonals`, standardized/studentized residuals, `cooks_distance`, `durbin_watson`, `jarque_bera`, `breusch_pagan`, VIF, `Hc0`..`Hc3` sandwich SEs), time series (`AutoReg` with AIC/BIC order selection and Wold intervals, `Var` with `VarTrend`, Luetkepohl AIC/BIC/HQIC/FPE `select_order`, multi-step Gaussian forecast intervals, companion stability/roots, IRF/cumulative IRF, and FEVD, `SimpleExpSmoothing`, `Holt`, `seasonal_decompose`, `acf`, `pacf`, `ljung_box`, `adfuller`, `KalmanFilter`, `solve_discrete_lyapunov`, state-space `Sarimax`), `KaplanMeier` and `CoxPH` (Breslow) survival models, and `BMSM` sealed persistence - **66 tests, 38 statsmodels 0.15.0 cassettes pass**.
- [x] End-to-end pure-Blood frame (`BMDF`) and statsmodels (`BMSM`) workflows verified in `bml.examples`.

**Stage 3 status: v1 + Waves P1/P5 target families complete** (60 tabular & statistical cassettes passing).

## Stage 4: scikit-learn breadth

Goal: broad classical ML coverage with non-identifiability handling and pickle-free persistence for fitted estimators.

- [x] Preprocessing, imputation, and open composition: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `PolynomialFeatures`, open `FeaturePipeline`/`ColumnTransformer`, OOF `TargetEncoder`/`GroupImputer`, `OrdinalEncoder`, `FrequencyEncoder`, `CyclicalTransformer`, `SplineTransformer`.
- [x] Feature selection: `VarianceThreshold`, `SelectKBest` (ANOVA F and chi2), `RFE`.
- [x] Linear, sparse, and robust estimators: `LinearRegression`, `Ridge` (primal Cholesky + `O(n^2 p)` dual solver for `p > n`), `Lasso`, `ElasticNet`, `HuberRegressor`, `SGDClassifier`, `SGDRegressor`, `LogisticRegression`.
- [x] Neighbors, ANN, naive Bayes, SVM, and GP: `KNeighborsClassifier`/`Regressor`, zero-alloc multi-layer `Hnsw` ANN index, `GaussianNB`/`MultinomialNB`/`BernoulliNB`, LRU-cached WSS3 SMO `SvmClassifier` (with Platt `predict_proba`) & kernelized dual-CD `SvmRegressor`, RBF `GaussianProcessRegressor`.
- [x] Trees and ensembles: SoA (`@soa`) calibrated CART `DecisionTreeClassifier`/`Regressor`, `BaggingClassifier`/`Regressor`, `RandomForestClassifier`/`Regressor` (`oob_score`, `permutation_importance`), Gini SAMME `AdaBoostClassifier`, `GradientBoostingRegressor`, and 256-bin `NaN`-routing `HistGradientBoosting{Regressor,Classifier}` (deterministic `std.tasks` parallel `fit_par` helpers live in opt-in `bml.parallel`).
- [x] Unsupervised, manifold, decomposition, & calibration: `KMeans` (k-means++), `DBSCAN`, `SpectralClustering`, `TSNE`, `Umap` (with out-of-sample `transform`), sign-canonicalized `PCA`, `TruncatedSVD` (dense & sparse `Csr`), EM `GaussianMixture` (full/diag), PAVA `IsotonicRegression`, `CalibratedClassifierCV`, `SimplexBlender`, and OOF `Stacking`.
- [x] Multiclass wrappers & text extraction: `OneVsRestLogistic`, `OneVsRestSvm`, `tokenize_text`, `CountVectorizer`, `TfidfTransformer`, `TfidfVectorizer`.
- [x] Model selection & metrics: `train_test_split`, `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, `cross_val_score`, `GridSearchCV`, multiclass `confusion_matrix`, `precision`/`recall`/`f1`, `mean_absolute_error`, `log_loss`, tie-aware `roc_auc_score`.
- [x] Sealed persistence (`BMML`, `BMS4`, `BMW3`) with bit-identical reload and corruption tests across all core fitted estimators - **178 tests, 92 scikit-learn cassettes pass** (`6` parallel tree/GEMM + `pkg/verify` fiber-determinism tests in opt-in `bml.parallel`).

**Stage 4 status: v1 + Wave P2/P4 target families complete** (92 scikit-learn cassettes and 178 ML unit tests passing).

## Stage 5: PyTorch CPU & unified `TensorBackend`

Goal: pure-Blood deep learning with explicit `Session`/`Tape` autograd, backend-agnostic `TensorBackend` + mixed-precision `GradScaler`, spatial/recurrent/attention layers, optimizers, schedulers, batching, quantized GGUF loading, and pickle-free checkpoints.

- [x] N-D logical `TensorShape` (`1D`..`5D`), explicit `Session`/`Tape`, unified `TensorBackend` service (`CpuTensorBackend` + `GpuTensorBackend`), `MixedPrecisionConfig` (`Fp32`, `Bf16`, `Fp16`), dynamic `GradScaler`, and unified `Trainer` (`ParamGroup`, `WarmupCosineLr`, `OneCycleLr`, `EarlyStopping`, `EmaWeights`, `BatchAugment`).
- [x] Differentiable elementwise, broadcast, reduction, transpose, reshape, slice, and element indexing kernels.
- [x] Layers: `Linear`, `Mlp`, `Sequential`, `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose1d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Flatten`, `LayerNorm`, `BatchNorm`, `Dropout`, `Embedding`, `Rnn`/`Gru`/`Lstm`, `scaled_dot_product_attention` (`None`/`Causal`/`Additive` masks), `MultiHeadAttention`, and `TransformerEncoderLayer`, plus `BackendLinear`/`BackendMlp`/`BackendConv1d`/`BackendConv2d`/`BackendBatchNorm2d`/`BackendTransformerEncoderLayer`.
- [x] Losses, optimizers, schedulers, and data loading: `mse`, `bce_with_logits`, `cross_entropy_logits` (with label smoothing), `Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Adagrad`, `StepLr`, `MultiStepLr`, `CosineAnnealingLr`, `ExponentialLr`, `BatchSampler`, and `DataLoader`.
- [x] Sealed parameter codecs (`BMTP` positional and `BMT2` named N-D `ParamMap`), HuggingFace `safetensors` v1 binary reader/writer (`F64`/`F32`/`F16`/`BF16`/`I64`/`U8`), plus official `gguf` v2/v3 tensor loader (`F32`/`F16`/`F64`/`Q8_0`/`Q4_0`/`Q4_1` + clean-room `Q4_K`/`Q5_K`/`Q6_K`/`Q8_K` K-quants) verified with training and reload tests in `bml.torch` and `bml.examples` - **83 torch tests and 73 PyTorch 2.16.0+cpu cassettes pass**.
- [x] Pure-Blood LLM stack (`bml.tokenizer` + `bml.llm` + opt-in `bml.serve`): Byte-Level BPE, SentencePiece Unigram, HF `tokenizer.json`, GGUF vocab, Llama/Qwen2 decoder (`RmsNorm`/`BackendRmsNorm`, NeoX/Interleaved `RotaryEmbedding`, GQA, `SwiGluMlp`, static `KvCache`, `TextGenerator`, zero-PCIe `LoraAdapter` + `BMLR` CRC-32), HTTP OpenAI-compatible + Streamable HTTP/stdio MCP serving, verified end to end on real public open-weights `SmolLM2-135M-Instruct-Q8_0.gguf` ([llm-verification.md](llm-verification.md)) - **5 `bml.tokenizer` + 10 `bml.llm` + 2 `bml.serve` tests pass**.

**Stage 5 status: v1 + Waves P2/P5 target families complete** (73 PyTorch CPU cassettes, 83 torch unit tests, and 17 LLM/tokenizer/serve unit tests passing).

## Stage 6: Depth, performance, GPU, OpenBLAS, wasm32, vision, and audio

Goal: add pure-Blood vision and audio modalities with pinned oracles plus optional vendor-driver GPU and OpenBLAS acceleration without weakening the pure-Blood default build.

- [x] Default pure-Blood packages (`core`, `array`, `linalg`, `sci`, `frame`, `statsmodels`, `ml`, `torch`, `tokenizer`, `llm`, `vision`, `audio`, `ptx`, `examples`), `bml-serve`, and benchmark binaries (`bml-kaggle-bench`, `bml-micro-bench`) build and pass all tests with sole `DT_NEEDED = [libc.so.6]` (and `bml-conformance` enforces strict glibc-only `{libc.so.6, libm.so.6}` for `pkg/bsqlite` SQL `MOD()` `fmod`), external `caps: []` `blood pkg add` resolution passes for all 13 default pure-Blood libraries (with opt-in `bml.parallel` providing `caps: [.Scheduler]` multicore helpers + `pkg/verify` fiber-determinism proofs, **6 tests, 0 lint findings**), and freestanding core numeric routines compile cleanly to `wasm32-unknown-unknown` (`103,998` B valid `\0asm`).
- [x] Opt-in `bml.openblas` (`packages/openblas`) loads `libopenblas.so.0` purely via runtime `dlopen`/`dlsym` (`DT_NEEDED = [libc.so.6]`, excluded from default binary deps) with automatic `SimdBlas` CPU fallback under `BML_OPENBLAS_DISABLE=1` - **3 tests, 0 lint findings**.
- [x] Standalone pure-Blood `bml.ptx` (`packages/ptx`, `caps: []`, `deps: []`, zero FFI) provides typed PTX IR, verifier, emitter, `f16`/`bf16`/`fp8` codecs, `sm_70` training/CNN/SDPA/GEMM & LLM (`rmsnorm_f32`/`rope_f32`/`swiglu_f32`/`dequant_gemv_q4_0_f32`) & `sm_89` PTX ISA 8.7 Tensor Core generators, plus zero-fork Blood-source warp-cooperative NVPTX64 compilation (`tools/compile-blood-nvptx.py` & `packages/ptx/blood_kernels.blood`) - **7 tests, 0 lint findings**.
- [x] Optional `bml.gpu` (`packages/gpu`) dynamically loads `libcuda.so.1` via `dlopen`/`dlsym` (`cuda_shim.c`), pairs official `pkg/gpu` (`LeaseTracker`, `FrameRing`, `LruIndex`, `Gpu.Sim`) with linear `Session` & `Autograd` (`close(move ...)`), `GpuComputeDriver` (`CudaDriverAdapter` / `SimDriverAdapter`), topological scratch-lifetime VRAM buffer aliasing (flat steady-state VRAM and zero steady-state `cuMemAlloc`, verified by `pkg/verify` `Model`/`Sut` proofs), and `GpuTensorBackend` training all 5 neural architectures (`SmallConvNet`, `ResNet`, `Transformer`, `AudioClassifier`, `ConformerEncoder`) plus `LoraAdapter` + `BackendRmsNorm` with **`pci_step_transfers() == 0`** (`h2d == 0 && d2h == 0`) on live Google Colab NVIDIA Tesla T4 (`sm_75`) and automatic CPU fallback (**42 tests, 0 lint findings**, see [gpu-architecture.md](gpu-architecture.md) and [gpu-benchmarks.md](gpu-benchmarks.md)).
- [x] `bml.vision` pinned against `torchvision==0.29.2+cpu` (`ImageTensor`, PPM/PGM + official `image` codecs and Lanczos resampling, transforms, `box_iou`/`nms`, `ImageDataset`, `SmallConvNet` `BMV1`, `BatchNorm2d`, `ResidualBasicBlock`, `ResNet` `resnet18`/`resnet34`, and `bml.vision.Transformer` `vit_b_16`, migrated to unified `TensorBackend` + `BMT2` persistence) (**23 tests, 12 cassettes pass**).
- [x] `bml.audio` pinned against `torchaudio==2.11.1+cpu` (`Waveform`, PCM16 WAV + official RFC 9639 `flac` codecs, `stft`/`istft`, `spectrogram`, HTK/Slaney `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, `mfcc`, sinc `resample`, SpecAugment, `bml.audio.Dataset`, `bml.audio.Classifier` `BMA1`, depthwise `ConformerEncoder` on unified `TensorBackend`, exact log-space `ctc_loss`/`ctc_greedy_decode`, and `RnntModel`/`rnnt_loss` with `BMT2` persistence) (**22 tests, 14 cassettes pass**).
- [x] Upgraded toolchain and locked dependencies (`26` entries in `package.lock`) to Blood `v0.0.29`; verified ABBA microbenchmarks, live Tesla T4 GPU zero-PCIe benchmarks, and 6-dataset ABBA Kaggle winning-solution benchmarks (`0`-bit zero-leakage proofs + `6/6` KPI thresholds + strict ensemble dominance) in [benchmarks.md](benchmarks.md), [gpu-benchmarks.md](gpu-benchmarks.md), and [kaggle-benchmarks.md](kaggle-benchmarks.md); `.github/workflows/ci.yml` gates oracle replay (`424/424`), codegen/NVPTX hash sync, freestanding `wasm32-unknown-unknown`, `BLOOD_RT_SCRUB=1` tests, 100% workspace `blood lint` (`0 findings`), external consumer `blood pkg add` + frozen `caps: []` check/test for all 13 default libraries (plus opt-in `bml.parallel`), `1T == 4T` SHA-256 + Mutant 5 catch, and link purity (sole `DT_NEEDED = [libc.so.6]` on default binaries + `bml-serve`; strict glibc-only `{libc.so.6, libm.so.6}` on `bml-conformance`).
- [ ] MP3/Opus audio codecs and video decoding remain future Stage 6+ work.

**Stage 6 status: Waves P1-P5 milestone complete** (live remote Google Colab NVIDIA Tesla T4 GPU verification passes **694/694 unit tests** = `635` default `caps: []` pure-Blood + `42` opt-in `bml.gpu` + `6` opt-in `bml.sql` + `6` opt-in `bml.parallel` + `3` opt-in `bml.openblas` + `2` opt-in `bml.serve` in both live GPU+OpenBLAS and CPU-fallback modes, **0 lint findings** across all **22 workspace members**, and **424/424 conformance cassettes** across **15 modules**).
