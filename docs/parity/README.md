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
| [`bml.torch`](torch.md) | PyTorch 2.16.0+cpu | 84 | 87 | Explicit `Session`/`Tape` N-D (`1D`..`5D`) autograd, unified `TensorBackend` (`CpuTensorBackend`, `MixedPrecisionConfig` `Fp32`/`Bf16`/`Fp16`, dynamic `GradScaler`) and `Trainer` (`TrainMode`, `ParamGroup`, `WarmupCosineLr`, `OneCycleLr`, `EarlyStopping`, `EmaWeights`, `BatchAugment`), `gelu`/`silu`, grouped/dilated `Conv1d`/`Conv2d`, `Conv3d`/`ConvTranspose1d`/`ConvTranspose2d`/pooling, `LayerNorm`/`BatchNorm`, `Dropout`, zero-clone `Embedding`, `Rnn`/`Gru`/`Lstm`, SDPA/`MultiHeadAttention`/`TransformerEncoderLayer`, SGD/Adam/AdamW/RMSprop/Adagrad, `DataLoader`, grad clip, official `gguf` v2/v3 loader (`F32`/`F16`/`F64`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K`), HuggingFace `safetensors` v1 reader/writer, `BMTP`/`BMT2` codecs, plus 13 dedicated tokenizer and LLM cassettes and 1 `flash_sdpa` cassette in `torch/` |
| [`bml.tokenizer`](../../packages/tokenizer) | HuggingFace `tokenizers` / GGUF | 13 | SmolLM2 HF parity + `torch/*` | Pure-Blood (`caps: []`) GPT-2/Llama-3/Qwen2 Byte-Level BPE, SentencePiece Unigram Viterbi DP, HF `tokenizer.json`, GGUF v2/v3 vocab loader, and `ChatTemplateKind` chat template formatting (ChatML and model-family auto-detection) |
| [`bml.llm`](../../packages/llm) | PyTorch + `gguf` + HF `transformers` | 25 | SmolLM2 + `torch/*` | Pure-Blood (`caps: []`) Llama/Qwen2 dense `LlamaModel` and quantized `QuantLlamaModel` across all 11 GGUF formats (including `Q5_0`/`Q5_1`), 4-row `f32x8` + `load_u64_le` `quant_matvec_rows_f32_into` and `QuantScratch` (8.31 tok/s `Q8_0` 1T CPU, 2.56x faster than Wave P6; 10.38x `Q4_K_M` compression at 8.20 tok/s), static `KvCache`, NeoX/Interleaved `RotaryEmbedding`, GQA, `SwiGluMlp`, `RmsNorm`/`BackendRmsNorm`, `TextGenerator`, `QuantTextGenerator`, UTF-8/stop-holdback `StreamedGeneration`/`generate_streamed`, `embed_tokens`, capability-free `BMLR` `LoraWeightEntry` codec + `LlamaModel`/`QuantLlamaModel.apply_lora_bytes`, verified on `SmolLM2-135M-Instruct-Q8_0.gguf` and `SmolLM2-135M-Instruct-Q4_K_M.gguf` ([llm-verification.md](../llm-verification.md)) |
| [`bml.vision`](vision.md) | torchvision 0.29.2+cpu | 28 | 15 | `ImageTensor` (`CHW` f64 + PPM/PGM + official `image` PNG/JPEG/WebP/BMP/QOI/GIF/TGA/TIFF/Lanczos codecs), deterministic/seeded image transforms, `Box`/`box_iou`/`nms`, `ImageDataset`, `SmallConvNet` (`BMV1`), `BatchNorm2d`, `ResidualBasicBlock`, `ResNet` (`resnet18`/`resnet34`), `bml.vision.Transformer` (`vit_b_16`) (`TensorBackend` + `BMT2`), `VideoClip` + FFV1 v3 (`BMFV`) + `.y4m`, and pure-Blood multi-stream RIFF `AVI ` (`Mjpeg`/`RawRgb24`, PCM16 audio, `idx1`, OpenDML `AVIX`) |
| [`bml.audio`](audio.md) | torchaudio 2.11.1+cpu | 28 | 17 | `Waveform` + WAV PCM/f32 + ITU-T G.711 A-law/mu-law WAV (`0x0006`/`0x0007`) + 4-bit IMA-ADPCM WAV (`0x0011`) + `torchaudio`-parity `mu_law_encode`/`mu_law_decode` + official RFC 9639 `flac` + RFC 3533 Ogg CRC-32/lacing + RFC 9639 Ogg-FLAC + RFC 7845 Ogg-Opus inspector, `hann_window`, `stft`/`istft`, `spectrogram`, HTK/Slaney `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, ortho DCT-II `mfcc`, linear/sinc `resample`, SpecAugment masking, `bml.audio.Dataset`, `bml.audio.Classifier` (`BMA1`), depthwise `ConformerEncoder` (`TensorBackend`), `ctc_loss`/`ctc_greedy_decode`, 4D-broadcast `RnntModel` (`BMT2`) |
| `bml.examples` | Pure-Blood synthetic + 6 real-dataset + official `.Blood` pkg demos (`datasets/`) | 19 | - | End-to-end sealed reload workflows across every core package |
| [`bml.ptx`](../../packages/ptx) | Standalone pure-Blood PTX compiler (`caps: []`, `deps: []`, zero FFI) | 11 | pure-Blood | Typed PTX IR, verifier, emitter, `f16`/`bf16`/`fp8` codecs, `sm_70` training/CNN/SDPA/GEMM, 25 `sm_70` PTX ISA 7.0 LLM kernels covering all 11 GGUF formats (0 B spills under `ptxas --gpu-name=sm_75 -v`), 2 `sm_80`/`sm_89` Tensor Core FlashAttention-2 kernels (`flash_sdpa_f16_tc_fwd_f32`, `flash_sdpa_bf16_tc_fwd_f32` using `mma.sync.aligned.m16n8k16` + `ldmatrix`, 0 B spills, 56 regs, 3840 B smem), `sm_89` Tensor Core GEMM generators, and warp-cooperative NVPTX64 kernels |
| [`bml.sql`](../../packages/sql) | Opt-in pure-Blood `:memory:` SQL (`pkg/bsqlite` vs `sqlite3`/pandas) | 6 | `frame/bsqlite_sql_queries` | Bidirectional `DataFrame` <-> `:memory:` `bsqlite` bridge (`SELECT`/`WHERE`/`GROUP BY`/`HAVING`/`JOIN`/CTEs/window functions, `caps: [.Clock, .Fs, .Random, .Stdio]`) |
| [`bml.serve`](../../packages/serve) | Opt-in pure-Blood HTTP + MCP LLM server (`pkg/http`, `pkg/mcp`) | 6 | loopback HTTP/MCP + SmolLM2 | OpenAI-compatible `/v1/completions` and `/v1/chat/completions` with SSE streaming (`"stream": true`), `/v1/embeddings`, `POST /v1/tokenize`, `--lora <adapter.bmlr>` across HTTP/stdio/`--eval-gguf` (`State.apply_lora_bytes`), Streamable HTTP `/mcp`, `--stdio` MCP (`bml_embed`), and `--eval-gguf` CLI with `--quant` and `--chat` ChatML formatting (sole `DT_NEEDED = [libc.so.6]`) |
| [`bml.gpu`](../../packages/gpu) | Opt-in CUDA PTX | 57 | CPU/CUDA parity | Runtime `dlopen("libcuda.so.1")` PTX ISA 7.0 and 8.7 (`sm_89` Tensor Cores `f16`/`bf16`/`fp8`), 25 `sm_70` LLM PTX kernels, all 11 GGUF formats (`F32`/`F16`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K`) natively quantized-resident in VRAM with 0 `f32` host expansion (`Q8_0` at 256.31 tok/s and `Q4_K_M` at 271.10 tok/s on Tesla T4, 0 H2D weight transfers and 0 CUDA allocs during generation), `LlamaModel.embed_tokens`, `TextGenerator.embed_text`, `TextGenerator.generate_with_options`, `sm_80+` TC FlashAttention-2 dispatch via `bml_cuda_launch_sdpa_fwd_tiled` with automatic `sm_70` fallback on `sm_70`/`sm_75`, warp-cooperative Blood->NVPTX64 kernels, `pub linear struct` `bml.gpu.Session` and `bml.gpu.Autograd` (`close(move ...)`), `GpuComputeDriver`, `GpuTensorBackend` 5-architecture + LoRA/`BackendRmsNorm` zero-PCIe training (`pci_step_transfers() == 0`), topological scratch-lifetime VRAM buffer aliasing, `pkg/verify` `Model`/`Sut` proofs, CPU fallback (verified on RTX 4070 Ti SUPER `sm_89` and Colab Tesla T4 `sm_75`) |
| [`bml.openblas`](../../packages/openblas) | Opt-in OpenBLAS `blas.Blas` layer | 3 | `SimdBlas` parity | Runtime `dlopen("libopenblas.so.0")` `cblas_dgemm`/`cblas_sgemm` (`DT_NEEDED = [libc.so.6]`, excluded from default binary deps, automatic `SimdBlas` fallback under `BML_OPENBLAS_DISABLE=1`) |
| [`bml.parallel`](../../packages/parallel) | Opt-in deterministic `std.tasks` parallelism | 10 | `1T == 4T` bit-identical | Pure-Blood `caps: [.Scheduler]` multicore `quant_matvec_par_into`/`quant_matmul_nt_par_into`/`quant_forward_prefill_par`/`quant_forward_step_par`/`quant_generate_tokens_par` across all 11 GGUF formats (8.97 tok/s `Q8_0` and 8.50 tok/s `Q4_K_M` on 2 vCPU, bit-exact vs 1T), `matmul_par`/`matmul_nt_par`, and parallel `fit_random_forest_*_par`/`fit_hist_gbdt_*_par` with `pkg/verify` seeded fiber-determinism proofs separated from `caps: []` default libraries |
| [`bml.micro`](../../benchmarks/micro) | Microbenchmarks and freestanding `wasm32` | 3 | `1T == 4T` SHA-256 | Native `blood bench` (`std.perf.Bencher`), full-element IEEE-754 SHA-256 `1T == 4T` invariance, and freestanding `wasm32-unknown-unknown` core build |

Workspace total verified on `blood 0.0.30`: **756 passing unit tests** across 22 workspace members (674 default `caps: []` pure-Blood + 82 opt-in, 0 lint findings across all 22 members; `bml.conformance` and `benchmarks/kaggle/blood` contain 0 unit tests) and **444 passing conformance cassettes** across 15 modules.

## Wave P7 highlights (2027-01-02)

- **11-format native quantized LLM inference across CPU, multicore, and CUDA VRAM.** `bml.torch`, `bml.llm`, `bml.ptx`, `bml.gpu`, and `bml.parallel` cover all 11 GGUF formats (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`). On Colab Tesla T4 (`sm_75`, Intel Xeon 2.00 GHz 2 vCPU), `bml.gpu.LlamaModel` keeps quantized weights resident in VRAM with 0 `f32` host expansion, 0 H2D weight transfers, and 0 CUDA allocations during generation: `SmolLM2-135M-Instruct-Q8_0.gguf` reaches 256.31 tok/s (136.40 MiB VRAM, cosine 0.9999999999998304 vs dense `f64`) and `SmolLM2-135M-Instruct-Q4_K_M.gguf` reaches 271.10 tok/s (98.87 MiB VRAM, cosine 0.9999999999998209 vs dense `f64`). On CPU, 4-row `f32x8` + `load_u64_le` quantization and `QuantScratch` lift `Q8_0` 1T decode to 8.31 tok/s (2.56x faster than Wave P6), and `bml.parallel` reaches 8.97 tok/s (`Q8_0`) and 8.50 tok/s (`Q4_K_M`) with `std.f64.to_bits` exactness against 1T.
- **LoRA GGUF merge, streaming, and OpenAI SSE serving.** `bml.llm` adds capability-free `BMLR` `LoraWeightEntry` merging (`LlamaModel`/`QuantLlamaModel.apply_lora_bytes`) and UTF-8/stop-holdback `StreamedGeneration`/`generate_streamed`. `bml.serve` adds OpenAI SSE `"stream": true` on `/v1/completions` and `/v1/chat/completions`, `--lora <adapter.bmlr>` across HTTP, stdio, and `--eval-gguf`, and `POST /v1/tokenize`, keeping sole `DT_NEEDED = [libc.so.6]`.
- **Tensor Core FlashAttention-2 (`sm_80`/`sm_89`).** `bml.ptx` emits `flash_sdpa_f16_tc_fwd_f32` and `flash_sdpa_bf16_tc_fwd_f32` (`mma.sync.aligned.m16n8k16` + `ldmatrix`, 0 B spills, 56 regs, 3840 B smem under `ptxas --gpu-name=sm_80/sm_89 -v`), and `bml.gpu` dispatches them via `bml_cuda_launch_sdpa_fwd_tiled` with automatic `sm_70` fallback on `sm_70`/`sm_75`.
- **Pure-Blood media containers and codecs.** `bml.vision` adds multi-stream RIFF `AVI ` (`Mjpeg`/`RawRgb24`, PCM16 audio, `idx1`, OpenDML `AVIX`). `bml.audio` adds `torchaudio`-parity `mu_law_encode`/`mu_law_decode`, G.711 A-law/mu-law WAV (`0x0006`/`0x0007`), 4-bit IMA-ADPCM WAV (`0x0011`), RFC 3533 Ogg CRC-32 and lacing, RFC 9639 Ogg-FLAC, and RFC 7845 Ogg-Opus header inspection. Ten new Wave P7 cassettes (`reference/oracles/gen_p7_wave.py`) raise conformance coverage from 434 to 444.

## Verified 444-cassette breakdown across 15 modules (`bml.conformance.v1` / `v2`)

`tools/stage1-e2e.sh` (and remote Colab GPU verification via `tools/run-llm-gpu-verify.sh` and `tools/bml_colab.ipynb`) regenerates all fixtures, emits `packages/conformance/generated_cases.blood` (`ok: 0 lint findings`), runs `artifacts/bml-conformance` on `blood 0.0.30`, and verifies `reference/judge.py` (including 6 `--plant-bug` mutant self-tests and the Wave P2-P6 mutant falsification gates) with **444 passed, 0 failed, 0 missing** (see also [upstream-anomaly-watch.md](../upstream-anomaly-watch.md) for the upstream compiler and `pkg/*` audit):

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
| `torch` | `bml.torch` (+ `bml.tokenizer` + `bml.llm`) | PyTorch 2.16.0+cpu | 87 |
| `vision` | `bml.vision` | torchvision 0.29.2+cpu | 15 |
| `audio` | `bml.audio` | torchaudio 2.11.1+cpu | 17 |
| **Total (15 modules)** | **All pure-Blood packages** | **Pinned dev-only venvs** | **444** |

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
