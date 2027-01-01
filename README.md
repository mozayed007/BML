# Blood AI (BML)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/mozayed007/BML/actions/workflows/ci.yml/badge.svg)](https://github.com/mozayed007/BML/actions/workflows/ci.yml)

Blood AI (`BML`) is a pure-Blood machine learning, scientific computing, tabular analytics, statistical modeling, deep learning, LLM inference and LoRA, computer vision, and audio stack built on the pinned Blood `0.0.30` compiler (`blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)`). The workspace also ships opt-in pure-Blood packages for SQL (`bml.sql`), HTTP and MCP LLM serving (`bml.serve`), deterministic multicore parallelism (`bml.parallel` with `caps: [.Scheduler]`), and runtime-`dlopen` acceleration backends for CUDA PTX (`bml.gpu`) and OpenBLAS (`bml.openblas`).

Default production packages (`bml.core`, `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame`, `bml.statsmodels`, `bml.ml`, `bml.torch`, `bml.tokenizer`, `bml.llm`, `bml.vision`, `bml.audio`, `bml.ptx`), `bml.examples`, `bml.kaggle_bench`, `bml.micro`, and `bml.serve` link solely against `libc.so.6` (`DT_NEEDED = [libc.so.6]`) with zero Python, C extension, BLAS, or vendor ML library link dependencies. Binaries opting into `bml.openblas` load `libopenblas.so.0` via runtime `dlopen` while keeping `DT_NEEDED = [libc.so.6]`. `bml-conformance` links strictly against glibc `{libc.so.6, libm.so.6}` because its `bml.sql` cassettes exercise pure-Blood `pkg/bsqlite` SQL `MOD()`, which LLVM lowers from `frem double` to glibc `fmod`. All 13 default pure-Blood libraries declare `caps: []` and named sibling dependencies so external projects can add them directly via `blood pkg add` under `caps: []`. Compiled Blood libraries and binaries have zero Python runtime or link dependencies. Python appears only in dev-only black-box oracle testing under `reference/` and in offline build, plot, and receipt scripts under `tools/` (`compile-blood-nvptx.py`, `generate-benchmark-plots.py`, `validate-benchmarks.py`).

Blood AI is an independent project. It is not affiliated with or endorsed by the Blood language authors, Anomaly, or the upstream libraries named in the parity scorecards.

## Highlights

- **721/721 unit tests passing.** The suite runs `651` default `caps: []` pure-Blood tests (`178` `bml.ml`, `83` `bml.torch`, `75` `bml.sci`, `66` `bml.statsmodels`, `53` `bml.linalg`, `46` `bml.frame`, `41` `bml.array`, `23` `bml.vision`, `22` `bml.audio`, `19` `bml.examples`, `18` `bml.llm`, `13` `bml.tokenizer`, `7` `bml.ptx`, `4` `bml.core`, `3` `bml.micro`), plus `52` opt-in `bml.gpu`, `6` opt-in `bml.sql`, `6` opt-in `bml.parallel`, `3` opt-in `bml.openblas`, and `3` opt-in `bml.serve` tests. All `721` tests pass under `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)` on live Google Colab Tesla T4 (`sm_75`, driver `580.82.07`, `15,360 MiB` VRAM) + live `libopenblas0` Run A and `BML_CUDA_DISABLE=1 BML_OPENBLAS_DISABLE=1` CPU-fallback Run B with `BLOOD_NO_VERDICT_CACHE=1 BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 BLOOD_THREADS=4`. `blood lint` reports **0 lint findings** across all 22 workspace members under `blood-lint.json` (`lexicon: true`), and `bml.micro` compiles freestanding `wasm32-unknown-unknown` core code to a valid `\0asm` cdylib.
- **Official `anomalyco/blood@v0.0.30` `.Blood` dependencies and external `blood pkg add` support.** `package.lock` locks 26 verified entries via Blood's native package manager (`source: .Blood`): 11 zero-FFI `caps: []` default packages (`blas`, `arrow`, `parquet`, `csv`, `gguf`, `image`, `flac`, `audio`, `bitmap`, `sketch`, `ffv1`) plus `lz4` and `snappy`, opt-in pure-Blood `bsqlite` (`bml.sql`), `http`/`mcp`/`mcp.http`/`mcp.stdio`/`mcp.client`/`jsonrpc`/`html`/`schedule`/`tls`/`tls.io` (`bml.serve`), opt-in `gpu` (`bml.gpu`), and test-only `verify` (`test_deps`). All 13 default `bml.*` libraries use named sibling dependencies and `caps: []` / `test_caps: []` (with `std.tasks` multicore helpers separated into opt-in `bml.parallel` under `caps: [.Scheduler]`), gated in CI via external `blood pkg add` + `blood pkg fetch --offline --frozen` + `blood check --frozen` + `blood test`. (`blas.cblas` and `kmeans` remain excluded from default deps; `bml.openblas` provides an opt-in runtime-`dlopen` `blas.Blas` layer with zero link-time `libopenblas` dependency.)
- **434/434 oracle parity cassettes passing.** All `434` cassettes (`bml.conformance.v1` / `v2`, `0 failed, 0 missing, 0 unknown_actual`, `6` judge CLI `--plant-bug` mutants plus Wave P2-P6 mutant falsification checks caught) pass across **15 modules**, including `83` `torch` cassettes (`10` dedicated `bml.tokenizer` and `bml.llm` cassettes covering BPE UTF-8/specials, Unigram Viterbi DP, HF `tokenizer.json`/GGUF vocab, interleaved vs NeoX RoPE, GQA KV-cache prefill/step parity, untied head/RMSNorm, GGUF `Q8_0`/`Q4_0` model parity, LoRA forward/backward/merge, and error checks), `array/npy_roundtrip`, `torch/gguf_kquants`, `torch/safetensors_roundtrip`, `torch/rmsnorm_rope_swiglu_gqa`, `sci/linprog_ipm_large`, `sci/linprog_ipm_eq_bounds`, and `frame/bsqlite_sql_queries`. Oracles are pinned NumPy `2.5.5`, SciPy `1.18.1`, pandas `3.1.2`, statsmodels `0.15.0`, scikit-learn `1.10.0`, PyTorch `2.16.0+cpu`, torchvision `0.29.2+cpu`, and torchaudio `2.11.1+cpu`.
- **Pure-Blood end-to-end LLM inference, VRAM-resident CUDA decode, LoRA, and HTTP/MCP serving.** `bml.tokenizer` supports GPT-2/Llama-3/Qwen2 Byte-Level BPE, SentencePiece Unigram, HF `tokenizer.json`, GGUF vocab, and chat prompt templating (`ChatMl`, `Llama3`, `Llama2`, `Gemma`, `RawRole` with GGUF auto-detection and stop-token resolution). `bml.llm` provides dense `f64` `LlamaModel` and compact quantized-resident `QuantLlamaModel` (keeping `F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K` weight blocks in raw GGUF bytes with `f32x8` FMA streaming), static `KvCache`, RoPE/GQA/SwiGLU, mean-pooled embeddings, `TextGenerator` / `QuantTextGenerator`, and zero-PCIe `LoraAdapter` + `BackendRmsNorm` (`BMLR` CRC-32). Optional `bml.gpu.LlamaModel` / `bml.gpu.TextGenerator` runs VRAM-resident CUDA PTX inference with automatic `QuantLlamaModel` CPU fallback. `bml.serve` exposes `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, Streamable HTTP `/mcp` and `--stdio` MCP with 4 tools (`bml_tokenize`, `bml_inspect_gguf`, `bml_llm_generate`, `bml_embed`), and `--eval-gguf [--quant] [--chat]`, keeping sole `DT_NEEDED = [libc.so.6]`. Verified end to end on `SmolLM2-135M-Instruct-Q8_0.gguf` (30 layers, 49,152 vocab, SHA-256 `5a1395716f79...`) on Colab Tesla T4 under `blood 0.0.30`: dense `f64` CPU uses `1,026.27 MiB` weights (`382.47 ms` prefill, `10.12 tok/s` decode, `cosine = 1.000000000000` vs PyTorch+`gguf`); `QuantLlamaModel` CPU compresses weights `7.52x` to `136.40 MiB` (`1,068.78 ms` prefill, `3.25 tok/s` decode, cosine `0.9999999999999613`, `max_abs_err = 6.473e-6`); `bml.gpu.LlamaModel` holds `136.40 MiB` VRAM weights with `weight_h2d_transfers_during_gen = 0`, `cuda_allocs_during_gen = 0`, `346` VRAM buffers freed to `0` on `close`, `20.46 ms` warm prefill, `54.76 ms` prefill+8, and `251.03 tok/s` 32-step decode (`3.98 ms/tok`, `24.80x` vs dense CPU, `77.23x` vs `Q8_0` CPU, cosine `0.9999999999998304`, `max_abs_err = 1.349e-5`), matching 8/8 greedy tokens on both prompts against dense CPU and HF FP32. `bml-serve --eval-gguf --quant --chat` formats ChatML (`<|im_start|>=1`, `<|im_end|>=2`) and stops cleanly on `<|im_end|>` after 7 tokens (`"The capital of France is Paris."`); full receipts live in [docs/llm-verification.md](docs/llm-verification.md).
- **Real classic datasets bundled offline** under [datasets/](datasets/README.md) (`<100 KB`): Fisher's Iris, Diabetes progression, UCI Wine, Box-Jenkins Air Passengers, UCI Digits (8x8 PGM), and 3-class PCM16 WAV clips.
- **Pickle-free sealed persistence**: CRC-32 checksummed binary formats (`BML1` envelope with `BMML`, `BMS4`, `BMW3`, `BMDF`, `BMSM`, `BMTP`, `BMT2`, `BMLR`, `BMV1`, `BMA1`) plus pure-Blood NumPy `.npy`/`.npz` and HuggingFace `safetensors` v1 codecs with strict validation and corruption tests.
- **Standalone pure-Blood PTX compiler, zero-fork `sm_70` NVPTX64, and multi-arch CUDA Tensor Cores.** `bml.ptx` (`caps: []`, `deps: []`, zero FFI) runs an exhaustive ISA verifier (`verify_module`, 19 negative checks) and emits PTX ISA 7.0 (`sm_70`: `f16` casts, `f32`/`f64` GEMM, training/CNN/SDPA, fused `row_rmsnorm_{fwd,bwd}_f32`, and 9 LLM kernels: `rmsnorm_f32`, `rope_f32`, `rope_interleaved_f32`, `swiglu_f32`, `dequant_gemv_q4_0_f32`, `dequant_gemv_q8_0_f32`, `dequant_q4_0_to_f32`, `dequant_q8_0_to_f32`, `gqa_decode_attn_f32`), PTX ISA 7.1 (`sm_80`: `bf16` casts plus 32 `f16`/`bf16` `mma.sync.m16n8k16` Tensor Core GEMMs including 12 `.f32`-output NN/NT/TN kernels), and PTX ISA 8.7 (`sm_89`: `fp8 e4m3`/`e5m2` Tensor Cores). Offline script `tools/compile-blood-nvptx.py` compiles six freestanding safe-slice Blood kernels in `packages/ptx/blood_kernels.blood` (`blood_nv_{saxpy,gelu,silu,row_softmax,row_layernorm,row_rmsnorm}_f32`) via stock unforked `blood 0.0.30 --emit ir` and LLVM 18 to portable `sm_70` PTX with `0B` register spills. Optional `bml.gpu` dynamically loads `libcuda.so.1` via `dlopen`/`dlsym` with zero `-lcuda` link dependency, runs VRAM-resident `bml.gpu.LlamaModel` inference, wires `sm_80+` Tensor Core mixed precision into `Autograd` and `GpuTensorBackend`, dispatches native single-node `TensorBackend.rms_norm`, and falls back transparently to pure-Blood CPU when CUDA is absent or disabled. Local WSL2 CUDA is disabled by default so remote Google Colab via `tools/bml_colab.ipynb` is the default execution target; set `BML_ALLOW_LOCAL_CUDA=1` to opt into local WSL2 GPU execution.

## Package architecture

```mermaid
flowchart TD
    core["bml.core (errors, RNG, CRC-32, BML1)"]
    array["bml.array (Vector, Array, NdArray)"]
    linalg["bml.linalg (LU, QR, SVD, eig, expm)"]
    sci["bml.sci (special, dists, FFT, signal, sparse)"]
    frame["bml.frame (DataFrame, joins, windows, CSV/TSV)"]
    sm["bml.statsmodels (OLS, GLM, RLM, TSA, KM)"]
    ml["bml.ml (linear, RF, SVM, GP, GMM, CV)"]
    torch["bml.torch (Session/Tape, Conv2d, RNN, Transformer, GGUF/safetensors)"]
    tok["bml.tokenizer (BPE, Unigram, HF JSON, GGUF vocab, chat templates)"]
    llm["bml.llm (Llama/Qwen2, QuantLlamaModel, KV-cache, RoPE/GQA/SwiGLU, LoRA)"]
    vision["bml.vision (ImageTensor, PPM/PGM, NMS, CNN)"]
    audio["bml.audio (Waveform, WAV, STFT, Mel, MFCC)"]
    ptx["bml.ptx (pure-Blood PTX IR, sm_70/sm_80/sm_89, LLM PTX, NVPTX64)"]
    gpu["bml.gpu (optional dlopen CUDA PTX, GpuTensorBackend, LlamaModel)"]

    blas["blas (v0.0.30 .Blood, SimdBlas / blas.Ref)"]
    arrow["arrow / parquet / csv (v0.0.30 .Blood)"]
    bsql["bml.sql (opt-in bsqlite DataFrame SQL)"]
    serve["bml.serve (opt-in HTTP/MCP LLM server + /v1/embeddings)"]
    gguf["gguf (v0.0.30 .Blood)"]
    img["image (v0.0.30 .Blood)"]
    flac["flac (v0.0.30 .Blood)"]
    par["bml.parallel (opt-in .Scheduler: matmul_par, fit_par)"]

    core --> array
    blas -.-> array
    array --> linalg
    linalg --> sci
    array --> frame
    arrow -.-> frame
    frame --> bsql
    sci --> sm
    sci --> ml
    sci --> torch
    gguf -.-> torch
    gguf -.-> tok
    torch --> llm
    tok --> llm
    llm --> serve
    torch --> vision
    img -.-> vision
    torch --> audio
    flac -.-> audio
    sci --> audio
    ptx --> gpu
    array --> gpu
    array --> par
    ml --> par
```

## Using BML in external Blood projects (`blood pkg add`)

All 13 default pure-Blood libraries (`bml.core`, `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame`, `bml.statsmodels`, `bml.ml`, `bml.torch`, `bml.tokenizer`, `bml.llm`, `bml.vision`, `bml.audio`, `bml.ptx`) use named sibling dependencies and `caps: []` / `test_caps: []`, so external projects can depend on them directly without granting scheduler or FFI capabilities:

```sh
# In an external project with `Package { name: "my_app", caps: [] }`
blood pkg add github:mozayed007/BML@main --path packages/array --name bml.array
blood pkg add github:mozayed007/BML@main --path packages/ml --name bml.ml
blood pkg add github:mozayed007/BML@main --path packages/llm --name bml.llm
blood pkg fetch --offline --frozen
blood check --frozen --all-errors
blood test
```

For deterministic multicore GEMM (`matmul_par`, `matmul_nt_par`) and parallel tree/ensemble training (`fit_random_forest_*_par`, `fit_hist_gbdt_*_par`), opt in to `bml.parallel` with `.Scheduler`:

```sh
# In a project with `Package { name: "my_par_app", caps: [.Scheduler], test_caps: [.Scheduler] }`
blood pkg add github:mozayed007/BML@main --path packages/parallel --name bml.parallel --caps Scheduler
```

## Quickstart

Prerequisites: Linux `x86_64` or `arm64` (remote Google Colab via [tools/bml_colab.ipynb](tools/bml_colab.ipynb) recommended, or native Linux/WSL2 Ubuntu) with `bash`, `curl`, `tar`, `sha256sum`, `clang` 16+, `lld`, and `gcc`/`libc`. Python 3.12 is only required for regenerating or judging dev-only oracle fixtures under `reference/`. Local WSL2 CUDA is disabled by default (`BML_ALLOW_LOCAL_CUDA=1` opts in; `BML_CUDA_DISABLE=1` forces CPU fallback anywhere).

```sh
git clone https://github.com/mozayed007/BML.git
cd BML

# Install pinned Blood 0.0.30 (SHA-256 verified)
bash tools/bootstrap-blood.sh
mkdir -p "$HOME/.local/bin"
ln -sfn "$HOME/.local/blood-0.0.30/blood" "$HOME/.local/bin/blood"
export PATH="$HOME/.local/bin:$PATH"
blood --version

# Fetch verified official .Blood dependencies (run on native ext4; on WSL /mnt/*, tools/stage1-e2e.sh stages to /tmp)
blood pkg fetch

# Typecheck and run all 721 unit tests (651 default caps:[] pure-Blood + 52 bml.gpu + 6 bml.sql + 6 bml.parallel + 3 bml.openblas + 3 bml.serve)
BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-dev-db check --all-errors
BLOOD_NO_VERDICT_CACHE=1 BLOOD_RT_SCRUB=1 blood --db /tmp/bml-dev-db test

# Build and run all pure-Blood synthetic + real-dataset examples
blood --db /tmp/bml-dev-db build bml.examples.main -o artifacts/bml-examples
./artifacts/bml-examples
```

Full end-to-end oracle proof (regenerates all 434 fixtures across dev venvs, emits `packages/conformance/generated_cases.blood`, runs fresh `check`/`test`, judges `bml-conformance`, and runs `bml-examples`):

```sh
bash tools/stage1-e2e.sh
```

Reproducible `--release --opt 3` CPU + optional CUDA PTX benchmark suite:

```sh
bash tools/run-benchmarks.sh
```

## Real-dataset examples

All six compact datasets are tracked directly in [datasets/](datasets/README.md) with licensing and attribution. Full code snippets and captured stdout live in [docs/examples.md](docs/examples.md).

| Dataset | Workflow | Verified output |
| --- | --- | --- |
| `datasets/iris.csv` (150 rows) | `bml.frame` `groupby_agg` + `BMDF` reload, `RandomForestClassifier`, RBF `SvmClassifier`, `BMW3` reload | RF `0.9667`, SVM `1.0`, reload bit-identical |
| `datasets/diabetes.csv` (442 rows) | `Ridge`, `Lasso`, 5-fold `GridSearchCV`, `Ols`, `durbin_watson`, Huber `Rlm`, `BMSM` reload | Ridge R2 `0.5413`, Lasso R2 `0.5371`, DW `1.9978`, reload bit-identical |
| `datasets/wine.csv` (178 rows) | `bml.torch` `13 -> 16 -> 3` MLP + `DataLoader` + `cross_entropy_logits` + `Adam` + `BMT2` reload | Loss `1.1929 -> 0.000406`, test acc `1.0`, reload bit-identical |
| `datasets/air_passengers.csv` (144 rows) | `parse_iso_date_column`, 12-month `rolling_mean`, `ewm_mean`, `seasonal_decompose`, `AutoReg`, `adfuller`, `ljung_box` | `ar_lag=12`, `fc6=583.57`, `roll12=476.17`, `adf=-1.5094` |
| `datasets/digits/` (60 8x8 PGM) | Pure-Blood `decode_pgm`, `resize_bilinear`, `SmallConvNet`, `BMV1` reload | Loss `1.0743 -> 0.000401`, test acc `1.0`, reload bit-identical |
| `datasets/audio/` (12 PCM16 WAV) | Pure-Blood `decode_wav_pcm16`, `periodogram`, `mfcc`, `bml.audio.Classifier`, `BMA1` reload | Peak `440.0 Hz`, loss `44.2723 -> 2.13e-5`, train acc `1.0`, reload bit-identical |

## Benchmark highlights (`--release --opt 3 --lto thin`)

Benchmark numbers come from two distinct environments, both run at `BLOOD_THREADS=1` for single-thread CPU baselines. For deterministic multicore CPU execution, opt into `bml.parallel`.

1. **Live GPU receipt (`artifacts/gpu-benchmarks-raw.json`, [docs/gpu-benchmarks.md](docs/gpu-benchmarks.md)):** measured under Blood `0.0.29` (`#60aab0c7`) on remote Google Colab with an `Intel Xeon @ 2.20 GHz` CPU and an `NVIDIA L4` GPU (`sm_89`, `58` SMs, `23,034 MiB` VRAM, driver `580.82.07`, `29.9 W` during the run, `full_matrix_verified: true`, `pci_step_transfers: 0`).
2. **CPU microbenchmark receipt ([docs/benchmarks.md](docs/benchmarks.md)) and Kaggle 6-dataset scorecard ([docs/kaggle-benchmarks.md](docs/kaggle-benchmarks.md)):** measured on `AMD Ryzen 7 9800X3D` (WSL2 Linux) with thread-count bit-equality verified across `BLOOD_THREADS=1` and `BLOOD_THREADS=4`.

### Live GPU and `sm_70` NVPTX64 benchmarks (`NVIDIA L4`, Blood `0.0.29`)

| Workload | Shape / dtype | CPU 1T median | GPU resident median | GPU E2E / per-call median | `max_abs_err` | `rel_l2_err` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `array.matmul` | `512x512` `f32` | `10.163 ms` | `0.056 ms` (`4.84 TF/s`) | `1.087 ms` per-call | `3.62e-5` | `3.87e-7` |
| `array.matmul` | `512x512` `f64` | `20.166 ms` | `0.666 ms` (`403.2 GF/s`) | `2.523 ms` per-call | `6.04e-14` | `7.20e-16` |
| `array.matmul` | `2048x2048` `f32` | `680.024 ms` | `1.249 ms` (`13.75 TF/s`) | `17.725 ms` per-call | `1.49e-4` | `8.46e-7` |
| `array.matmul` | `2048x2048` `f64` | `1,327.259 ms` | `36.775 ms` (`467.2 GF/s`) | `80.124 ms` per-call | `4.05e-13` | `1.58e-15` |
| `bml.ptx` TC GEMM (`sm_80` `f16 f32acc`) | `4096x4096` `f16` | - | `2.588 ms` (`53.11 TF/s`) | - | `5.12e-2` | `3.33e-4` |
| `bml.ptx` TC GEMM (`sm_80` `f16 f16acc`) | `4096x4096` `f16` | - | `2.324 ms` (`59.13 TF/s`) | - | `1.02` | `3.33e-3` |
| `bml.ptx` TC GEMM (`sm_80` `bf16 f32acc`) | `4096x4096` `bf16` | - | `2.431 ms` (`56.54 TF/s`) | - | `4.23e-1` | `2.67e-3` |
| `bml.ptx` TC GEMM (`sm_89` `fp8 e4m3 NT f32acc`) | `4096x4096` `fp8` | - | `1.140 ms` (`120.59 TF/s`) | - | `4.11` | `3.61e-2` |
| `bml.ptx` TC GEMM (`sm_89` `fp8 e4m3 NT f16acc`) | `4096x4096` `fp8` | - | `1.329 ms` (`103.42 TF/s`) | - | `3.90` | `3.35e-2` |
| `blood_nv_saxpy_f32` (`sm_70` NVPTX64, L2) | `4,194,304` `f32` | `3.361 ms` | `0.059 ms` (`853.5 GB/s`) | `17.814 ms` E2E | `0.0` | `0.0` |
| `blood_nv_saxpy_16m_f32` (`sm_70` NVPTX64, DRAM) | `16,777,216` `f32` | `16.231 ms` | `0.815 ms` (`246.9 GB/s`) | `96.340 ms` E2E | `0.0` | `0.0` |
| `blood_nv_gelu_f32` (`sm_70` NVPTX64) | `4,194,304` `f32` | `74.372 ms` | `0.032 ms` (`1,060.2 GB/s`) | `11.913 ms` E2E | `2.38e-7` | `2.33e-8` |
| `blood_nv_silu_f32` (`sm_70` NVPTX64) | `4,194,304` `f32` | `49.950 ms` | `0.032 ms` (`1,042.3 GB/s`) | `11.802 ms` E2E | `2.38e-7` | `3.30e-8` |
| `blood_nv_row_softmax_f32` (32-lane warp NVPTX64) | `4096x1024` `f32` | `48.646 ms` | `0.055 ms` (`615.2 GB/s` ideal) | `12.031 ms` E2E | `6.98e-9` | `4.41e-7` |
| `blood_nv_row_layernorm_f32` (32-lane warp NVPTX64) | `4096x1024` `f32` | `14.260 ms` | `0.045 ms` (`744.9 GB/s` ideal) | `11.969 ms` E2E | `1.67e-6` | `2.52e-7` |
| `blood_nv_row_rmsnorm_f32` (32-lane warp NVPTX64) | `4096x1024` `f32` | `7.856 ms` | `0.036 ms` (`932.9 GB/s` ideal) | `11.835 ms` E2E | `1.67e-6` | `2.58e-7` |

Per-call and E2E timings include host slice copies, H2D and D2H PCIe transfers, kernel execution, and stream sync. Single-kernel elementwise workloads are PCIe-bound when invoked standalone; GPU speedups apply to resident multi-step chains and `GpuTensorBackend` training loops where `pci_step_transfers() == 0`. For `4096x4096` low-precision Tensor Core GEMMs, `max_abs_err` scales with inner-dimension dot-product magnitude while `rel_l2_err` measures normalized matrix error against exact `f64`.

### Pure-Blood CPU highlights (`BLOOD_THREADS=1`)

- **`SimdBlas` vs Blood `0.0.29` cache-tiled `blas.Ref` (`Intel Xeon @ 2.20 GHz`, `512x512` `dgemm`):** upstream Blood `0.0.29` (`#13051`) replaced the naive scalar `blas.Ref` loop with `64x64x64` cache tiling. Against Blood `0.0.29` `blas.Ref`, BML's `6x8` `f64x4` FMA `SimdBlas` measures `20.509 ms` vs `53.404 ms` (`2.60x`, `13.09` vs `5.03 GF/s`, `max_abs_err = 5.68e-14`) on NN `alpha=1.0`, and `20.692 ms` vs `145.158 ms` (`7.02x`, `12.97` vs `1.85 GF/s`, `max_abs_err = 4.62e-14`) on TT `alpha=-0.75`. Earlier `40.0x / 21.5x` ratios reported under Blood `0.0.25` measured against the pre-`#13051` scalar `blas.Ref`.
- **Native `f32x8` `matmul` (`512x512`, `Intel Xeon @ 2.20 GHz`):** after Wave P2 added the `6x16` `f32x8` FMA microkernel, `bml.array.Array.matmul` runs `f32` in `10.130 ms` vs `20.417 ms` for `f64` (`2.02x` faster in `f32`).
- **Desktop CPU microbenchmarks (`AMD Ryzen 7 9800X3D`, [docs/benchmarks.md](docs/benchmarks.md)):** `linalg.solve` / `qr` / `svd` `64x64` `f64` in `0.025 / 0.093 / 2.947 ms`, `ml.Ridge` `512x16` in `0.054 ms`, `ml.RandomForestClassifier` `128x8` 25 trees in `0.633 ms`, `torch.Mlp` / `Conv2d` step in `0.023 / 0.130 ms`, and `audio.stft` / `mfcc` 1 s at 16 kHz in `0.315 / 0.420 ms`.

## Scope and limitations

- **Out-of-tree NVPTX64 script vs pure-Blood `bml.ptx` emitter.** `tools/compile-blood-nvptx.py` compiles six freestanding `sm_70` kernels in `packages/ptx/blood_kernels.blood` by extracting LLVM IR from `blood 0.0.30 --emit ir`, rewriting `nv_*` stubs to NVVM intrinsics, and invoking `opt-18` and `llc-18`. Upstream native compiler NVPTX support (`anomalyco/blood#267`, PR `#11844`) is not yet merged, so all main GEMM, CNN, SDPA, Tensor Core, and LLM kernels are emitted directly by pure-Blood `bml.ptx` and `packages/gpu/ptx.blood`.
- **Single-GPU CUDA runtime scope.** `bml.gpu` targets single-GPU CUDA via runtime `dlopen("libcuda.so.1")` without multi-GPU or NCCL collectives and without a FlashAttention-2/3 Tensor Core SDPA kernel yet. `bml.gpu.LlamaModel` runs quantized-resident `Q8_0` and `Q4_0` GPU GEMV kernels (`dequant_gemv_q8_0_f32` and `dequant_gemv_q4_0_f32`), while `F16`, `Q4_1`, and K-quants (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K`) dequantize to `F32` on upload for GPU execution (`QuantLlamaModel` keeps all 9 formats quantized-resident on CPU). `SimDriverAdapter` validates handle lifecycles and CPU fallback behavior on the host rather than emulating PTX instructions.
- **Oracle coverage and artifact scope.** All `434` conformance cassettes cover 15 modules across `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame`, `bml.statsmodels`, `bml.ml`, `bml.torch`, `bml.tokenizer`, `bml.llm`, `bml.vision`, and `bml.audio`, including `10` dedicated `bml.tokenizer` and `bml.llm` cassettes under `torch/` (`83` total in `torch/`). End-to-end LLM parity and VRAM-resident CUDA inference (`bml.gpu.LlamaModel`) are verified on real `SmolLM2-135M-Instruct-Q8_0.gguf` rather than multi-billion-parameter pretraining throughput. Raw JSON receipts under `artifacts/` are gitignored local or Colab outputs validated into tracked Markdown tables under `docs/`.

## Repository layout and verified counts

| Path | Package / Role | Tests | Parity cassettes |
| --- | --- | ---: | ---: |
| `packages/core` | `bml.core`: typed `Error`, `SplitMix64`, CRC-32, `BML1` sealed envelope | 4 | indirect |
| `packages/array` | `bml.array`: 1D `Vector` (with `stable_sum`), 2D `Array`, zero-copy strided `NdArray`/`F32NdArray`/`ComplexNdArray`/`BoolNdArray`/`I64NdArray`/`U8NdArray`, pure-Blood NumPy `.npy`/`.npz` codecs, BLIS `6x8` `f64` & `6x16` `f32x8` FMA GEMM, SIMD `exp`, `SimdBlas` / `blas.Blas` bridge (`caps: []`) | 41 | 70 (NumPy 2.5.5) |
| `packages/linalg` | `bml.linalg`: row-equilibrated `solve`, `inv`, `slogdet`, `det`, `lu`, `cholesky`, `qr`, Householder `DSYTRD`+`DSTEQR` `eigh`, `eigh_generalized`, `DGEBAL`+`DTREVC` `eig`/`eig_vectors`, `schur`, QR-preconditioned unclamped `svd`, `lstsq`, `pinv`, `expm`, PSD `sqrtm`, `O(N^2)` Al-Mohy/Higham `logm`, `solve_sylvester` | 53 | 32 (NumPy / SciPy) |
| `packages/sci` | `bml.sci`: special, 8 distributions, 5 tests, `quad`/`solve_ivp_rk4`/Dormand-Prince `solve_ivp_rk45_rhs`/`solve_ivp_bdf`, `brentq`/opt/`linprog` (Simplex + hardened large-scale Mehrotra `linprog_ipm`)/`linprog_mip`, centered `polyfit_eval` & spline, radix-2 + Bluestein `O(n log n)` FFT, signal, N-D `ndimage` filters + morphology + anisotropic `O(N)` `distance_transform_edt`, spatial, `O(nnz)` `Csr` (`scale`/`add`/`sub`/`transpose`) + CG | 75 | 71 (SciPy 1.18.1) |
| `packages/frame` | `bml.frame`: masked typed `DataFrame`, arithmetic, joins, groupby, local-anchor Welford + finite-guarded Neumaier `O(min(window, n))` windows, reshape, strings/dates, CSV/TSV + official `csv`/`arrow` IPC + pure-Blood Snappy/dictionary/multi-row-group `parquet` reader/writer, `BMDF`, `std.Tape` shrinkable property proofs (`caps: []`) | 46 | 22 (pandas 3.1.2 + SQL) |
| `packages/statsmodels` | `bml.statsmodels`: OLS/WLS/GLS, 6-family GLM, GEE, MixedLM (REML/MLE), Huber RLM, whitened diagnostics/HC0-3, AutoReg/VAR(p)/ETS/decompose/ADF/KalmanFilter/Sarimax, KM/CoxPH, `BMSM` | 66 | 38 (statsmodels 0.15.0) |
| `packages/ml` | `bml.ml`: `HistGradientBoosting{Regressor,Classifier}` (256-bin `NaN` routing), SoA trees (`@soa`) + RF (`oob_score`, `permutation_importance`), `Hnsw` ANN index, `TruncatedSVD` (dense & `Csr`), dual `O(n^2 p)` `Ridge`, LRU-cached Platt `SvmClassifier` & kernelized `SvmRegressor`, open `FeaturePipeline`/`ColumnTransformer`, OOF `TargetEncoder`/`GroupImputer`, `CalibratedClassifierCV`, `SimplexBlender`/OOF `Stacking`, GP, cluster/TSNE/UMAP/PCA/GMM, `BMML`/`BMS4`/`BMW3` (`caps: []`) | 178 | 92 (scikit-learn 1.10.0) |
| `packages/torch` | `bml.torch`: N-D (`1D`..`5D`) `Session`/`Tape`, unified `TensorBackend` (`CpuTensorBackend`, `MixedPrecisionConfig` `Fp32`/`Bf16`/`Fp16`, dynamic `GradScaler`) + `Trainer` (`TrainMode`, `ParamGroup`, `WarmupCosineLr`, `OneCycleLr`, `EarlyStopping`, `EmaWeights`, `BatchAugment`), Conv/Pool/Norm/Dropout/Embedding/RNN/GRU/LSTM/MHA/Transformer, `gguf` v2/v3 loader (`F32`/`F16`/`F64`/`Q8_0`/`Q4_0`/`Q4_1` + `Q4_K`/`Q5_K`/`Q6_K`/`Q8_K`), HuggingFace `safetensors` v1 reader/writer, `BMTP`/`BMT2` | 83 | 83 (PyTorch 2.16.0+cpu, incl. 10 tokenizer & llm) |
| `packages/tokenizer` | `bml.tokenizer`: pure-Blood (`caps: []`) GPT-2/Llama-3/Qwen2 Byte-Level BPE, SentencePiece Unigram Viterbi DP, HuggingFace `tokenizer.json`, GGUF v2/v3 vocab loader, and chat prompt templates (`ChatMl`, `Llama3`, `Llama2`, `Gemma`, `RawRole`) with GGUF auto-detection and stop-token resolution | 13 | 4 in `torch/` + SmolLM2 HF parity |
| `packages/llm` | `bml.llm`: pure-Blood (`caps: []`) Llama/Qwen2 decoder (`LlamaModel` dense `f64` and `QuantLlamaModel` compact quantized-resident `F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K` with `f32x8` FMA streaming), static `KvCache`, NeoX/Interleaved `RotaryEmbedding`, GQA, `SwiGluMlp`, `RmsNorm`/`BackendRmsNorm`, mean-pooled embeddings, `TextGenerator` / `QuantTextGenerator`, `LoraAdapter` (`BMLR` CRC-32), and temperature sampling | 18 | 6 in `torch/` + SmolLM2 parity |
| `packages/vision` | `bml.vision`: `ImageTensor`, PPM/PGM + official `image` PNG/JPEG/WebP/BMP/QOI/GIF/TGA/TIFF/Lanczos codecs, transforms, `box_iou`/`nms`, `ImageDataset`, `SmallConvNet` (`BMV1`), `ResNet` (`resnet18`/`resnet34`), `bml.vision.Transformer` (`vit_b_16`) (`TensorBackend` + `BMT2`) | 23 | 12 (torchvision 0.29.2+cpu) |
| `packages/audio` | `bml.audio`: `Waveform`, WAV PCM16 + official `flac` RFC 9639 codec, STFT/ISTFT, Mel/MFCC, sinc `resample`, SpecAugment, `bml.audio.Classifier` (`BMA1`), depthwise `ConformerEncoder` (`TensorBackend`), `ctc_loss`/`ctc_greedy_decode`, 4D-broadcast `RnntModel` (`BMT2`) | 22 | 14 (torchaudio 2.11.1+cpu) |
| `packages/ptx` | `bml.ptx`: standalone pure-Blood (`caps: []`, `deps: []`, zero FFI) typed PTX IR, exhaustive ISA verifier (19 negative checks), emitter, `f16`/`bf16`/`fp8` codecs, `sm_70` training/CNN/SDPA/RMSNorm/GEMM and 9 LLM kernels (`rmsnorm_f32`, `rope_f32`, `rope_interleaved_f32`, `swiglu_f32`, `dequant_gemv_{q4_0,q8_0}_f32`, `dequant_{q4_0,q8_0}_to_f32`, `gqa_decode_attn_f32`), `sm_80` `f16`/`bf16` TC GEMM (incl. `.f32`-output NN/NT/TN), `sm_89` FP8 TC generators, and 6 freestanding `sm_70` NVPTX64 kernels (`blood_kernels.blood`) | 7 | pure-Blood |
| `packages/sql` | `bml.sql`: opt-in pure-Blood `:memory:` `pkg/bsqlite` <-> `bml.frame.DataFrame` SQL bridge (`WHERE`/`GROUP BY`/`JOIN`/CTEs/window functions, `caps: [.Clock, .Fs, .Random, .Stdio]`) | 6 | sqlite3 / pandas parity |
| `packages/serve` | `bml.serve`: opt-in pure-Blood HTTP + MCP LLM serving binary (`pkg/http`, `pkg/mcp`, `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/mcp` + `--stdio` with 4 tools `bml_tokenize`/`bml_inspect_gguf`/`bml_llm_generate`/`bml_embed`, `--eval-gguf [--quant] [--chat]`, sole `DT_NEEDED = [libc.so.6]`) | 3 | loopback HTTP/MCP + SmolLM2 |
| `packages/gpu` | `bml.gpu`: opt-in runtime `dlopen("libcuda.so.1")` backend with `pub linear struct` `Session`, `Autograd`, `LlamaModel`, and `TextGenerator` (`close(move ...)`), VRAM-resident CUDA `Q8_0`/`Q4_0`/`F32` LLM inference (`251.03 tok/s` on Tesla T4 SmolLM2-135M `Q8_0`, `0` H2D transfers / `0` allocs during gen), `GpuComputeDriver`, `sm_80+` TC mixed precision, single-node `rms_norm`, 3D `[B, T, D]` ops, `bh > 65535` SDPA chunking, `GpuTensorBackend` 5-architecture + LoRA zero-PCIe training (`pci_step_transfers() == 0`), VRAM scratch aliasing, `pkg/verify` proofs, and CPU fallback | 52 | CPU/CUDA hardware parity |
| `packages/openblas` | `bml.openblas`: opt-in runtime `dlopen("libopenblas.so.0")` `blas.Blas` service layer (`DT_NEEDED = [libc.so.6]`, excluded from default binary deps, transparent `SimdBlas` CPU fallback) | 3 | `SimdBlas` parity |
| `packages/parallel` | `bml.parallel`: opt-in pure-Blood deterministic `std.tasks.Tasks` multicore GEMM (`matmul_par`, `matmul_nt_par`) and parallel tree/ensemble training (`fit_random_forest_*_par`, `fit_hist_gbdt_*_par`) with `pkg/verify` seeded fiber-determinism proofs (`caps: [.Scheduler]`) | 6 | `1T == 4T` bit-identical |
| `packages/conformance` | `bml.conformance`: pure-Blood replay binary for all 434 `bml.conformance.v1`/`v2` fixtures (0 lint findings, glibc-only `{libc.so.6, libm.so.6}`) | replay | **434/434 passing** |
| `packages/examples` | `bml.examples`: pure-Blood synthetic + 6 real-dataset + official `.Blood` pkg demos (0 lint findings) | 19 | - |
| `benchmarks/kaggle/blood` | `bml.kaggle_bench`: 6-dataset ABBA Kaggle competition runner + `--verify-zero-leakage` perturbation proof (0 lint findings) | harness | 6/6 KPIs + 0-bit leak |
| `benchmarks/micro` | `bml.micro`: native `blood bench` (`std.perf.Bencher`) + full-element `1T == 4T` SHA-256 runner + freestanding `wasm32-unknown-unknown` core entry (0 lint findings) | 3 | `1T == 4T` SHA-256 |
| `datasets/` | Compact offline classic datasets + attribution | - | `<100 KB` |
| `reference/` | Dev-only Python oracle generators, 434 JSON fixtures (`v1`/`v2`), `check_fixtures.py`, `judge.py` (`--plant-bug`) | - | pinned oracle venvs |
| `tools/` | `bootstrap-blood.sh`, `bml_colab.ipynb`, `stage1-e2e.sh`, `compile-blood-nvptx.py`, `run-benchmarks.sh`, `run-gpu-benchmarks.sh`, `run-llm-gpu-verify.sh`, `run-kaggle-benchmarks.sh`, `validate-benchmarks.py`, `generate-benchmark-plots.py` | - | - |
| **Total** | **22 workspace members (`packages/*`, `benchmarks/kaggle/blood`, `benchmarks/micro`), 26 locked `.Blood` deps (`v0.0.30`), 0 lint findings** | **721/721** | **434/434** |

## Documentation

- [Examples guide](docs/examples.md) and [Bundled datasets](datasets/README.md)
- [Real open-weights GGUF LLM verification](docs/llm-verification.md) (`SmolLM2-135M-Instruct-Q8_0.gguf` pure-Blood parity)
- [Architecture](docs/architecture.md), [GPU architecture](docs/gpu-architecture.md), and ADRs: [pure Blood runtime](docs/adr/0001-pure-blood-runtime.md), [Blood-native API](docs/adr/0002-blood-native-api.md), [Session/Tape autograd](docs/adr/0003-explicit-session-and-tape-for-autograd.md), [owned contiguous arrays](docs/adr/0004-owned-contiguous-arrays-first.md), [dev-only Python reference](docs/adr/0005-python-reference-is-dev-only.md)
- [Roadmap](docs/roadmap.md) (Stages 0 to 6 exit gates)
- [Parity program](docs/parity/README.md) and per-package scorecards under `docs/parity/`
- [Benchmarks](docs/benchmarks.md), [GPU benchmarks](docs/gpu-benchmarks.md), [Kaggle benchmarks](docs/kaggle-benchmarks.md), and [Benchmark policy](docs/benchmark-policy.md)
- [Upstream Anomaly watch](docs/upstream-anomaly-watch.md) (`anomalyco/blood` `v0.0.19`..`v0.0.30`/`dev` upgrade & upstream-contribution audit)
- [Contributing](CONTRIBUTING.md)

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for the clean-room policy, isolated `--db` workflow, oracle fixture updates, and commit conventions.

Licensed under the [MIT License](LICENSE). Upstream reference libraries are not vendored and remain under their respective licenses; bundled datasets retain their original licenses noted in [datasets/README.md](datasets/README.md).
