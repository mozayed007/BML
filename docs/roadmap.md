# Roadmap

Stages are ordered by dependency and verification evidence. A stage milestone is complete only when every exit gate passes on the pinned Blood 0.0.19 compiler and pinned dev-only Python oracle environments (`bash tools/stage1-e2e.sh`). Remaining long-tail upstream families stay explicitly marked `pending` in [docs/parity/](parity/README.md).

## Status markers

- `[x]` implemented and covered by passing unit tests and/or oracle conformance cassettes.
- `[~]` partially implemented or broader multi-year depth still open.
- `[ ]` pending.

## Stage 0: Bootstrap and contracts

Goal: make the compiler, workspace, oracle pins, fixture format, and core architectural contracts reproducible.

- [x] Checksummed Blood 0.0.19 bootstrap script for Linux x86_64 and arm64: `tools/bootstrap-blood.sh`.
- [x] Workspace manifest `workspace.blood` with `members: ["packages/*"]`.
- [x] `bml.core` implemented with 4 unit tests: typed `Error`, `SplitMix64` RNG, IEEE CRC-32, little-endian helpers, `BML1` sealed envelope codec.
- [x] `bml.array` foundation implemented with unit tests.
- [x] Architecture, parity policy, benchmark policy, and ADRs 0001 to 0005 recorded.
- [x] Dev-only Python reference harness and pinned locks recorded (`reference/requirements-stage1.lock`, `reference/versions-stage1.json`, `reference/versions-external.json`).
- [x] Cassette schema `bml.conformance.v1` and self-tested judge (`reference/check_fixtures.py`, `reference/judge.py`) verified.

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

- [x] `bml.array` arbitrary-rank strided f64 `NdArray` (`slice`, `slice_axis`, `permute`, `transpose`, `reshape`, `to_contiguous`, N-D broadcasting, arbitrary-axis reductions, NaN/+Inf/-Inf masks) - **12 tests, 58 cassettes pass**.
- [x] `bml.linalg` dense f64 `solve`, `solve_matrix`, `inv`, `det`, `lu`, `cholesky`, `qr`, `eigh`, general `eig` (Hessenberg + Francis double-shift QR), `svd`, `lstsq`, `pinv`, `matrix_rank`, `expm`, and matrix norms - **39 tests, 14 cassettes pass**.
- [x] `bml.sci` special & incomplete functions, 8 probability distributions (`Normal`, `StudentT`, `ChiSquare`, `Exponential`, `GammaDist`, `BetaDist`, `PoissonDist`, `BinomialDist`), hypothesis tests (`ttest_1samp`, `ttest_ind`, `chi2_contingency`, `ks_1samp`, `mannwhitneyu`), quadrature (`trapezoid`, `simpson`, adaptive `quad`) and `solve_ivp_rk4`, optimization (`brentq`, `minimize_scalar_golden`, `nelder_mead`, SVD `least_squares`), `interp1d_linear` and `CubicSpline`, radix-2/Bluestein `fft`, signal processing (`lfilter`, `periodogram`, `welch`, windows), spatial distances/KNN, and `Csr` sparse matrices + `solve_cg` - **40 tests, 48 cassettes pass**.
- [x] Reproducible `--release --opt 3` CPU benchmarks and thread-count invariance recorded in [benchmarks.md](benchmarks.md) following [benchmark-policy.md](benchmark-policy.md).
- [ ] Long-tail extensions (`ndimage`, `linprog`, stiff BDF ODEs, generalized `eig(A, B)`, integer/boolean `NdArray` fancy indexing) remain `pending` in scorecards.

**Stage 2 status: v1 target families complete** (120 numeric-core cassettes passing across `array`, `linalg`, and `sci`).

## Stage 3: Frame and statistical models

Goal: typed masked tabular analytics and cross-sectional, generalized linear, robust, survival, and time-series statistical models without formula eval or pickle.

- [x] `bml.frame`: typed columns (`F64`, `F32`, `I64`, `Bool`, `Str`) with validity masks, selection/filtering/null-last sort, null-propagating column & DataFrame arithmetic, `inner_join`/`left_join`, `groupby_agg`, `pivot_table`/`melt`/`get_dummies`, `rolling_*`/`expanding_*`/`ewm_mean`, string/categorical/ISO-date helpers, CSV & TSV parser/exporter, and `BMDF` sealed binary codec - **27 tests, 18 pandas 3.1.2 cassettes pass**.
- [x] `bml.statsmodels`: `Ols`, `Wls`, `Gls`, 6-family `Glm` (Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial with links and offset/exposure), `Logit`, `Probit`, `Poisson`, `Rlm` Huber-T, `RidgeOls`, OLS influence & specification diagnostics (`hat_diagonals`, standardized/studentized residuals, `cooks_distance`, `durbin_watson`, `jarque_bera`, `breusch_pagan`, VIF, `Hc0`..`Hc3` sandwich SEs), time series (`AutoReg` with AIC/BIC order selection and Wold intervals, `SimpleExpSmoothing`, `Holt`, `seasonal_decompose`, `acf`, `pacf`, `ljung_box`, `adfuller`), `KaplanMeier` survival curves, and `BMSM` sealed persistence - **39 tests, 25 statsmodels 0.15.0 cassettes pass**.
- [x] End-to-end pure-Blood frame (`BMDF`) and statsmodels (`BMSM`) workflows verified in `bml.examples`.
- [ ] External Parquet/Arrow file adapters and state-space SARIMAX/VAR/mixed-effects/Cox PH models remain `pending`.

**Stage 3 status: v1 target families complete** (43 tabular & statistical cassettes passing).

## Stage 4: scikit-learn breadth

Goal: broad classical ML coverage with non-identifiability handling and pickle-free persistence for fitted estimators.

- [x] Preprocessing, imputation, and feature engineering: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `PolynomialFeatures`.
- [x] Feature selection: `VarianceThreshold`, `SelectKBest` (ANOVA F and chi2), `RFE`.
- [x] Linear, sparse, and robust estimators: `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `HuberRegressor`, `SGDClassifier`, `SGDRegressor`, `LogisticRegression`.
- [x] Neighbors, naive Bayes, SVM, and GP: `KNeighborsClassifier`/`Regressor`, `GaussianNB`/`MultinomialNB`/`BernoulliNB`, SMO `SvmClassifier` (`Linear`/`Rbf`/`Polynomial`/`Sigmoid`) & `SvmRegressor`, RBF `GaussianProcessRegressor`.
- [x] Trees and ensembles: CART `DecisionTreeClassifier`/`Regressor`, `BaggingClassifier`/`Regressor`, `RandomForestClassifier`/`Regressor`, SAMME `AdaBoostClassifier`, `GradientBoostingRegressor`.
- [x] Unsupervised & calibration: `KMeans` (k-means++), sign-canonicalized `PCA`, EM `GaussianMixture` (full/diag), PAVA `IsotonicRegression`.
- [x] Model selection & metrics: `train_test_split`, `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`, multiclass `confusion_matrix`, `precision`/`recall`/`f1`, `mean_absolute_error`, `log_loss`, tie-aware `roc_auc_score`.
- [x] Sealed persistence (`BMML`, `BMS4`, `BMW3`) with bit-identical reload and corruption tests across all core fitted estimators - **116 tests, 52 cassettes pass**.
- [ ] Manifold methods (`TSNE`), DBSCAN/spectral clustering, and text tokenizers/TF-IDF remain `pending`.

**Stage 4 status: v1 target families complete** (52 ML cassettes and 116 ML unit tests passing).

## Stage 5: PyTorch CPU v1

Goal: pure-Blood CPU deep learning with explicit `Session`/`Tape` autograd, spatial/recurrent/attention layers, optimizers, schedulers, batching, and pickle-free checkpoints.

- [x] N-D logical `TensorShape` (`1D`..`4D`), explicit `Session`/`Tape`, `enter_no_grad`, `detach`, `compact_tape`, `clear_tape`, and `clip_grad_norm`.
- [x] Differentiable elementwise, broadcast, reduction, transpose, reshape, slice, and element indexing kernels.
- [x] Layers: `Linear`, `Mlp`, `Sequential`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Flatten`, `LayerNorm`, `BatchNorm`, `Dropout`, `Embedding`, `Rnn`/`Gru`/`Lstm`, `scaled_dot_product_attention` (`None`/`Causal`/`Additive` masks), `MultiHeadAttention`, and `TransformerEncoderLayer`.
- [x] Losses, optimizers, schedulers, and data loading: `mse`, `bce_with_logits`, `cross_entropy_logits`, `Sgd`, `Adam`, `Rmsprop`, `Adagrad`, `StepLr`, `MultiStepLr`, `CosineAnnealingLr`, `ExponentialLr`, `BatchSampler`, and `DataLoader`.
- [x] Sealed parameter codecs (`BMTP` positional and `BMT2` named N-D `ParamMap`) verified with training and reload tests in `bml.torch` and `bml.examples` - **44 tests, 58 PyTorch 2.16.0+cpu cassettes pass**.

**Stage 5 status: v1 target families complete** (58 PyTorch CPU cassettes and 44 unit tests passing).

## Stage 6: Depth, performance, GPU, vision, and audio

Goal: add pure-Blood vision and audio modalities with pinned oracles plus optional vendor-driver GPU acceleration without weakening the pure-Blood default build.

- [x] Default pure-Blood packages (`core`, `array`, `linalg`, `sci`, `frame`, `statsmodels`, `ml`, `torch`, `vision`, `audio`, `conformance`, `examples`) build and pass all tests with zero C/CUDA link dependencies.
- [x] Optional `bml.gpu` (`packages/gpu`) dynamically loads `libcuda.so.1` via `dlopen`/`dlsym` (`cuda_shim.c`), executes PTX ISA 7.0 kernels (`vec_add`, `vec_mul`, `vec_relu`, 16x16 tiled `matmul_f64` and f64-accumulating `matmul_f32`) on the local NVIDIA GeForce RTX 4070 Ti SUPER within `f64.default`/`f32.default` tolerances, and falls back cleanly to pure-Blood CPU when unavailable - **8 tests, 0 lint findings**.
- [x] `bml.vision` pinned against `torchvision==0.29.2+cpu` (`ImageTensor`, pure-Blood PPM/PGM codecs, spatial/color transforms, `box_iou`/`nms`, `ImageDataset`, `SmallConvNet` `BMV1`) - **8 tests, 8 cassettes pass**.
- [x] `bml.audio` pinned against `torchaudio==2.11.1+cpu` (`Waveform`, pure-Blood PCM16 WAV codec, `stft`/`istft`, `spectrogram`, HTK/Slaney `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, `mfcc`, sinc `resample`, SpecAugment, `AudioDataset`, `AudioClassifier` `BMA1`) - **7 tests, 7 cassettes pass**.
- [x] Policy-compliant `--release --opt 3` CPU and optional CUDA PTX benchmarks recorded in [benchmarks.md](benchmarks.md) via `tools/run-benchmarks.sh`.
- [ ] Optional OpenBLAS CPU FFI backend, resident GPU tensor autograd sessions (amortizing H2D/D2H transfers across multi-op graphs), compressed PNG/JPEG/FLAC codecs, and CI regression gates remain future Stage 6+ work.

**Stage 6 status: v1 milestone complete** (`bash tools/stage1-e2e.sh` passes **362/362 unit tests** and **288/288 conformance cassettes** across **15 modules**).
