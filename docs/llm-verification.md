# Real open-weights GGUF end-to-end LLM verification

This document records live end-to-end verification of BML's pure-Blood LLM inference stack (`bml.tokenizer`, `bml.llm`, `bml.torch` GGUF loader, `bml.parallel`, `bml.gpu`, and `bml.serve`, with sole `DT_NEEDED = [libc.so.6]` and zero Python, PyTorch, or C++ runtime calls) against public HuggingFace open-weights GGUF checkpoints on Google Colab (`Tesla T4` `sm_75`, Ubuntu 24.04.5 LTS x86_64). Initial single-engine parity ran under `blood 0.0.29`; Wave P6 and Wave P7 multi-engine and CUDA benchmarks ran under `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)`.

## Model provenance

- **HuggingFace GGUF repo.** `bartowski/SmolLM2-135M-Instruct-GGUF`
- **Verified checkpoints.**
  - `SmolLM2-135M-Instruct-Q8_0.gguf`: `145,274,368` bytes (`139 MiB`), SHA-256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`, `272` tensors (`211` `Q8_0` + `61` `F32`), stored outside git at `/tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf`.
  - `SmolLM2-135M-Instruct-Q4_K_M.gguf`: SHA-256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`, `272` mixed-quant tensors (`16` `Q4_K`, `14` `Q6_K`, `166` `Q5_0`, `15` `Q8_0`, `61` `F32`), stored outside git at `/tmp/gguf-e2e/SmolLM2-135M-Instruct-Q4_K_M.gguf`.
- **Architecture metadata (parsed directly from GGUF v3 by `bml.llm.LlamaConfig.from_gguf`).**
  - `general.architecture`: `llama` (GGML interleaved RoPE layout selected automatically via `default_gguf_rope_mode("llama") -> RopeMode.Interleaved`)
  - `llama.block_count`: `30`
  - `llama.embedding_length`: `576`
  - `llama.attention.head_count`: `9`, `llama.attention.head_count_kv`: `3` (3:1 Grouped-Query Attention, `head_dim = 64`)
  - `llama.feed_forward_length`: `1536` (SwiGLU MLP)
  - `llama.attention.layer_norm_rms_epsilon`: `1.0e-5`
  - `llama.rope.freq_base`: `100000.0`
  - `llama.context_length`: `8192`
  - `vocab_size`: `49152` (tied `lm_head` / `token_embd.weight`)
  - `tokenizer.ggml.model`: `gpt2` (Byte-Level BPE, `bos_token_id = 1`, `eos_token_id = 2`)
- **Reference implementations (dev-only verification on `bml-gpu`).**
  - PyTorch `2.14.1+cu130` (`float64` exact reference over `gguf.dequantize` of the identical `SmolLM2-135M-Instruct-Q8_0.gguf` file)
  - HuggingFace `transformers 5.24.1` (`HuggingFaceTB/SmolLM2-135M-Instruct` unquantized `FP32` weights + `AutoTokenizer`)

## Verified End-to-End Parity Results

All runs used `./artifacts/bml-serve --eval-gguf /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf` (compiled with `blood build --release bml.serve.main`, verified sole `DT_NEEDED = [libc.so.6]`).

### Prompt 1: `"The capital of France is"`

- **Pure-Blood `bml.tokenizer` prompt token IDs**: `[504, 3575, 282, 4649, 314]`
- **HuggingFace `AutoTokenizer` prompt token IDs**: `[504, 3575, 282, 4649, 314]` (exact 5/5 match)
- **Pure-Blood KV-cached greedy generation (8 tokens)**:
  - Token IDs: `[7042, 30, 7042, 314, 260, 3995, 2240, 281]`
  - Decoded text: `" Paris. Paris is the largest city in"`
  - End-to-end wall time (load 139 MiB GGUF + dequantize 272 tensors + prefill + 8 decode steps): `4.20s`
- **Greedy token match**:
  - vs PyTorch + `gguf` Q8_0 reference: **8/8 exact match** (`[7042, 30, 7042, 314, 260, 3995, 2240, 281]`)
  - vs HuggingFace `SmolLM2-135M-Instruct` FP32 reference: **8/8 exact match** (`[7042, 30, 7042, 314, 260, 3995, 2240, 281]`)
- **Last-position prefill logit parity (`49,152` vocab logits)**:
  - vs PyTorch + `gguf` Q8_0 reference: **`cosine_similarity = 1.000000000000`**, **`max_abs_err = 4.006e-10`**
  - vs HuggingFace FP32 weights (quantization delta only): **`cosine_similarity = 0.999640457848`**, `max_abs_err = 6.039e-01`
- **Top-5 prefill logits (pure-Blood)**:
  1. `token_id = 7042` (`" Paris"`): `16.1079190020`
  2. `token_id = 260`: `15.5347220889`
  3. `token_id = 3807`: `14.4546865328`
  4. `token_id = 1217`: `12.6801123905`
  5. `token_id = 2250`: `12.5932620888`

### Prompt 2: `"def fibonacci(n):"`

- **Pure-Blood `bml.tokenizer` prompt token IDs**: `[1604, 3987, 46477, 24, 94, 727]`
- **HuggingFace `AutoTokenizer` prompt token IDs**: `[1604, 3987, 46477, 24, 94, 727]` (exact 6/6 match)
- **Pure-Blood KV-cached greedy generation (8 tokens)**:
  - Token IDs: `[472, 585, 304, 1758, 216, 32, 42, 448]`
  - Decoded text: `"\n    if n == 0:\n       "`
  - End-to-end wall time (load 139 MiB GGUF + dequantize 272 tensors + prefill + 8 decode steps): `3.01s`
- **Greedy token match**:
  - vs PyTorch + `gguf` Q8_0 reference: **8/8 exact match** (`[472, 585, 304, 1758, 216, 32, 42, 448]`)
  - vs HuggingFace `SmolLM2-135M-Instruct` FP32 reference: **8/8 exact match** (`[472, 585, 304, 1758, 216, 32, 42, 448]`)
- **Last-position prefill logit parity (`49,152` vocab logits)**:
  - vs PyTorch + `gguf` Q8_0 reference: **`cosine_similarity = 1.000000000000`**, **`max_abs_err = 4.070e-10`**
  - vs HuggingFace FP32 weights (quantization delta only): **`cosine_similarity = 0.999957224706`**, `max_abs_err = 5.318e-01`
- **Top-5 prefill logits (pure-Blood)**:
  1. `token_id = 472` (`"\n   "`): `33.1390217982`
  2. `token_id = 3136`: `28.9330727977`
  3. `token_id = 16390`: `28.6946827613`
  4. `token_id = 198`: `28.3008734272`
  5. `token_id = 1004`: `27.9541849779`

## Reproduction Commands

```bash
# 1. Download public un-gated GGUF checkpoint outside the git repository
mkdir -p /tmp/gguf-e2e
curl -sSL -o /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
sha256sum /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf

# 2. Build pure-Blood bml-serve binary and verify sole DT_NEEDED = [libc.so.6]
blood pkg fetch
blood build --release bml.serve.main -o artifacts/bml-serve
readelf -d artifacts/bml-serve | grep NEEDED

# 3. Run pure-Blood prefill + KV-cached greedy generation and dump raw f64 logits
./artifacts/bml-serve \
  --eval-gguf /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "The capital of France is" \
  --max-tokens 8 \
  --dump-logits /tmp/gguf-e2e/blood-logits-p1.bin

./artifacts/bml-serve \
  --eval-gguf /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "def fibonacci(n):" \
  --max-tokens 8 \
  --dump-logits /tmp/gguf-e2e/blood-logits-p2.bin
```

## GPU LoRA + `BackendRmsNorm` Verification (`packages/gpu/lora_gpu_tests.blood`)

- Verified on live Colab `Tesla T4` (`LiveCuda` + `GpuTensorBackend`) and deterministic CPU fallback (`BML_CUDA_DISABLE=1` / `CudaDriver.Disabled`):
  - `bml.llm.LoraAdapter` + `bml.llm.BackendRmsNorm` trains strictly monotonically (`last_loss < 0.35 * first_loss`)
  - `TensorBackend.pci_step_transfers() == 0` (`h2d_transfers() == 0`, `d2h_transfers() == 0`)
  - Base linear weights remain bit-identical (`max_abs_diff == 0.0`)
  - `merge_into_base` matches unmerged forward (`< 1e-4` in `f32` GPU mode) and CRC-32 sealed `BMLR` save/load round-trips cleanly.

## Wave P6 three-way engine benchmark and VRAM-resident CUDA parity

Verified on Google Colab (`Tesla T4`, NVIDIA driver `580.82.07`, `15360 MiB` VRAM, CUDA `13.0`, `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)`) via `COLAB_GPU=1 bash tools/run-llm-gpu-verify.sh` against the identical `SmolLM2-135M-Instruct-Q8_0.gguf` checkpoint (`SHA-256: 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`). All three engines ran in one compiled binary (`--release --opt 3 --lto thin`) with Prompt 1 (`"The capital of France is"`, 5 tokens) and Prompt 2 (`"def fibonacci(n):"`, 6 tokens). Prompt 1 last-position dense `f64` logits (`49,152` values) were saved to `/tmp/gguf-e2e/dense-p1.bin`.

| Metric | `bml.llm.LlamaModel` (dense `f64` CPU) | `bml.llm.QuantLlamaModel` (`Q8_0` CPU) | `bml.gpu.LlamaModel` (CUDA `Q8_0`, Tesla T4) |
| --- | ---: | ---: | ---: |
| Weight memory | `1,026.27 MiB` (`1,076,120,064` B) | `136.40 MiB` (`143,025,408` B) | `136.40 MiB` (`143,025,408` B) |
| Compression vs dense `f64` | `1.00x` | `7.52x` (`7.523978x`) | `7.52x` (`7.523978x`) |
| Prompt 1 prefill latency | `382.47 ms` | `1,068.78 ms` | `20.46 ms` (warm) |
| Prompt 1 prefill + 8-token greedy | `1,073.98 ms` | `3,222.43 ms` | `54.76 ms` |
| Autoregressive decode throughput | `10.12 tok/s` (`98.79 ms/tok`, 7 steps) | `3.25 tok/s` (`307.66 ms/tok`, 7 steps) | `251.03 tok/s` (`3.98 ms/tok`, 32 steps) |
| Decode speedup vs CPU | `1.00x` (baseline) | `0.32x` vs dense CPU | `24.80x` vs dense CPU (`77.23x` vs `Q8_0` CPU) |
| `weight_h2d_transfers_during_gen` | n/a | n/a | `0` (`cuda_allocs_during_gen = 0`) |
| Prompt 1 greedy match (8 tokens) | `8/8` (`[7042, 30, 7042, 314, 260, 3995, 2240, 281]`) | `8/8` exact match | `8/8` exact match (vs dense CPU and HF FP32) |
| Prompt 2 greedy match (8 tokens) | `8/8` (`[472, 585, 304, 1758, 216, 32, 42, 448]`) | `8/8` exact match | `8/8` exact match (vs dense CPU and HF FP32) |
| Prompt 1 prefill logit cosine vs dense `f64` | `1.000000000000` (reference) | `0.9999999999999613` | `0.9999999999998304` |
| Prompt 1 prefill logit `max_abs_err` | `0.0` (reference) | `6.473e-6` | `1.349e-5` |

Key runtime checks verified during the CUDA run:

- `bml.gpu.TextGenerator.is_cuda()` returned `true` on `Tesla T4` with `vram_weight_bytes = 143,025,408` bytes (`136.40 MiB`).
- `weight_h2d_transfers_during_gen` stayed `0` and `cuda_allocs_during_gen` stayed `0` across warmup, prefill, 8-token parity generation on both prompts, and the 32-token decode loop (`127.47 ms` total for 32 steps).
- All `346` managed VRAM buffers were released when `bml.gpu.TextGenerator.close(move gen)` ran (`live_buffer_count() == 0`).

## Real ChatML CLI verification (`bml-serve --eval-gguf --quant --chat`)

The release `artifacts/bml-serve` binary (`blood build --release bml.serve.main -o artifacts/bml-serve`) was verified via `readelf -d` to keep sole `DT_NEEDED = [libc.so.6]` with zero C/C++/Python runtime dependencies.

### Raw completion parity (`--quant`)

Command:

```bash
./artifacts/bml-serve \
  --eval-gguf /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf \
  --quant \
  --prompt "The capital of France is" \
  --max-tokens 8
```

Verified output:

- `prompt_tokens`: `[504, 3575, 282, 4649, 314]`
- `generated_tokens`: `[7042, 30, 7042, 314, 260, 3995, 2240, 281]` (`8/8` exact match vs dense CPU, CUDA GPU, and HF FP32)
- `generated_text`: `" Paris. Paris is the largest city in"`
- Top prefill logit: `token_id = 7042` (`16.107921600341797`)

### ChatML formatting and answer (`--quant --chat`)

Command:

```bash
./artifacts/bml-serve \
  --eval-gguf /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf \
  --quant \
  --chat \
  --prompt "What is the capital of France?" \
  --max-tokens 24
```

Verified output:

- Auto-detected GGUF chat template formatted `prompt` as:
  `"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"`
- `prompt_tokens` (`16` tokens): `[1, 4093, 198, 1780, 314, 260, 3575, 282, 4649, 47, 2, 198, 1, 520, 9531, 198]` (special control tokens `<|im_start|>` encoded to `1` and `<|im_end|>` encoded to `2`)
- `generated_tokens` (`24` tokens): `[504, 3575, 282, 4649, 314, 7042, 30, 7042, 314, 253, 2240, 3807, 281, 260, 5761, 599, 282, 260, 1798, 28, 284, 357, 314, 1343]`
- `generated_text`: `"The capital of France is Paris. Paris is a city located in the northern part of the country, and it is known"`

### ChatML `<|im_end|>` stop-token verification

Command:

```bash
./artifacts/bml-serve \
  --eval-gguf /tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf \
  --quant \
  --chat \
  --prompt "What is the capital of France? Answer in one word." \
  --max-tokens 32
```

Verified output:

- `prompt`: `"<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n"` (`21` tokens)
- `generated_tokens` (`7` tokens, stopped cleanly on `<|im_end|>` token ID `2` before `--max-tokens 32`): `[504, 3575, 282, 4649, 314, 7042, 30]`
- `generated_text`: `"The capital of France is Paris."` (no trailing `<|im_end|>` marker in decoded text)

### One-command Wave P6 reproduction

```bash
COLAB_GPU=1 bash tools/run-llm-gpu-verify.sh
```

## Wave P7 four-engine benchmarks (`Q8_0` and `Q4_K_M`)

Verified on `2027-01-02 UTC` on Google Colab (`Tesla T4` `sm_75`, NVIDIA driver `580.82.07`, `15360 MiB` VRAM, CUDA `13.0` `ptxas V13.0.88`, Intel Xeon @ `2.00 GHz` 2 vCPU, `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)`, `--release --opt 3 --lto thin`) via `COLAB_GPU=1 BLOOD_THREADS=4 bash tools/run-llm-gpu-verify.sh`.

Wave P7 optimizes 1T CPU quantized matvec with 4-row `f32x8` + `load_u64_le` (`quant_matvec_rows_f32_into`, `QuantScratch`), adds deterministic multicore `bml.parallel` `PoolTasks` execution (`bit_exact_vs_1t = true`), and expands native VRAM-resident CUDA execution to all 11 GGUF formats (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`) with zero `F32` host expansion.

### Checkpoint A: `SmolLM2-135M-Instruct-Q8_0.gguf`

- **SHA-256.** `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` (`30` layers, `49,152` vocab, hidden `576`, GQA `9/3`).

| Metric | `bml.llm.LlamaModel` (dense `f64` CPU) | `bml.llm.QuantLlamaModel` (`Q8_0` 1T CPU) | `bml.parallel` (`PoolTasks`, 2 vCPU) | `bml.gpu.LlamaModel` (CUDA `Q8_0`, Tesla T4) |
| --- | ---: | ---: | ---: | ---: |
| Weight memory / VRAM | `1,026.27 MiB` (`1,076,120,064` B) | `136.40 MiB` (`143,025,408` B) | `136.40 MiB` (`143,025,408` B) | `136.40 MiB` (`143,025,408` B, `vram_matches_quant_bytes = true`) |
| Compression vs dense `f64` | `1.00x` | `7.52x` | `7.52x` | `7.52x` |
| Prefill latency | `364.03 ms` | `535.00 ms` | `505.80 ms` | `19.98 ms` (warm) |
| Prefill + 8-token greedy | `1,082.78 ms` | `1,377.71 ms` | - (`8/8` verified) | `53.64 ms` |
| Autoregressive decode throughput | `9.74 tok/s` (`102.68 ms/tok`) | `8.31 tok/s` (`120.39 ms/tok`, `2.56x` vs Wave P6 `3.25 tok/s`) | `8.97 tok/s` (`111.50 ms/tok`, `1.08x` vs 1T) | `256.31 tok/s` (`3.90 ms/tok`, 32 steps in `124.85 ms`) |
| Decode speedup | `1.00x` (baseline) | `2.56x` vs Wave P6 1T | `1.08x` vs Quant 1T CPU | `26.32x` vs dense CPU (`30.86x` vs Quant 1T, `28.58x` vs multicore) |
| Determinism / VRAM checks | Reference | `8/8` greedy match (both prompts) | `bit_exact_vs_1t = true` (all `49,152` `std.f64.to_bits` identical) | `weight_h2d_transfers_during_gen = 0`, `cuda_allocs_during_gen = 0`, `346 -> 0` buffers |
| Greedy match (8 tokens, both prompts) | `8/8` | `8/8` exact match | `8/8` exact match | `8/8` vs dense CPU and `8/8` vs HF FP32 |
| Prefill logit cosine vs dense `f64` | `1.000000000000` | `0.9999999999999097` | `0.9999999999999097` | `0.9999999999998304` |
| Prefill logit `max_abs_err` | `0.0` | `1.225e-5` | `1.225e-5` | `1.349e-5` |

### Checkpoint B: `SmolLM2-135M-Instruct-Q4_K_M.gguf`

- **SHA-256.** `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` (mixed `Q4_K`: `16`, `Q6_K`: `14`, `Q5_0`: `166`, `Q8_0`: `15`, `F32`: `61`).
- **Greedy 8-token outputs.** Prompt 1 produces `" Paris. Paris is a city known for"` and Prompt 2 produces `"\n    fib_sequence = [0]"` across all four engines.

| Metric | `bml.llm.LlamaModel` (dense `f64` CPU) | `bml.llm.QuantLlamaModel` (`Q4_K_M` 1T CPU) | `bml.parallel` (`PoolTasks`, 2 vCPU) | `bml.gpu.LlamaModel` (CUDA `Q4_K_M`, Tesla T4) |
| --- | ---: | ---: | ---: | ---: |
| Weight memory / VRAM | `1,026.27 MiB` (`1,076,120,064` B) | `98.87 MiB` (`103,668,480` B) | `98.87 MiB` (`103,668,480` B) | `98.87 MiB` (`103,668,480` B, `vram_matches_quant_bytes = true`, `0` `F32` expansion) |
| Compression vs dense `f64` | `1.00x` | `10.38x` | `10.38x` | `10.38x` |
| Prefill latency | `360.96 ms` | `568.12 ms` | `545.89 ms` | `17.93 ms` (warm) |
| Prefill + 8-token greedy | `1,078.96 ms` | `1,421.88 ms` | - (`8/8` verified) | `47.92 ms` |
| Autoregressive decode throughput | `9.75 tok/s` (`102.57 ms/tok`) | `8.20 tok/s` (`121.97 ms/tok`) | `8.50 tok/s` (`117.68 ms/tok`, `1.04x` vs 1T) | `271.10 tok/s` (`3.69 ms/tok`, 32 steps in `118.04 ms`) |
| Decode speedup | `1.00x` (baseline) | `0.84x` vs dense CPU | `1.04x` vs Quant 1T CPU | `27.81x` vs dense CPU (`33.07x` vs Quant 1T, `31.90x` vs multicore) |
| Determinism / VRAM checks | Reference | `8/8` greedy match (both prompts) | `bit_exact_vs_1t = true` | `weight_h2d_transfers_during_gen = 0`, `cuda_allocs_during_gen = 0`, `346 -> 0` buffers |
| Greedy match (8 tokens, both prompts) | `8/8` | `8/8` exact match | `8/8` exact match | `8/8` vs dense CPU on both prompts |
| Prefill logit cosine vs dense `f64` | `1.000000000000` | `0.999999999999217` | `0.999999999999217` | `0.9999999999998209` |
| Prefill logit `max_abs_err` | `0.0` | `1.696e-5` | `1.696e-5` | `1.435e-5` |

### Wave P7 `bml-serve` verification (`SSE`, `--lora`, `/v1/tokenize`, `Q8_0` + `Q4_K_M`)

The release `artifacts/bml-serve` binary keeps sole `DT_NEEDED = [libc.so.6]` and passed `6/6` `bml.serve` unit tests plus live CLI checks on both `SmolLM2-135M-Instruct-Q8_0.gguf` and `SmolLM2-135M-Instruct-Q4_K_M.gguf`:

- **Quantized CLI evaluation.** `--eval-gguf --quant` and `--eval-gguf --quant --chat` (ChatML) ran cleanly on both `Q8_0` and mixed `Q4_K_M` checkpoints.
- **OpenAI SSE streaming (`"stream": true`).** `/v1/completions` and `/v1/chat/completions` emit Server-Sent Events via `pkg/http` `write_sse_event`, backed by UTF-8 and stop-string holdback streaming (`StreamedGeneration` / `generate_streamed` in `bml.llm`) and verified by `SseParser` tests in `bml.serve` plus conformance cassette `llm_stream_utf8_stop_chunks`.
- **Capability-free LoRA mounting (`--lora <adapter.bmlr>`).** `--lora <adapter.bmlr>` mounts `BMLR` adapters across HTTP, stdio MCP, and `--eval-gguf` via `State.apply_lora_bytes`, `LoraWeightEntry`, and `LlamaModel`/`QuantLlamaModel.apply_lora_bytes`, verified by conformance cassette `llm_lora_bmlr_merge_parity`.
- **Tokenization endpoint.** `POST /v1/tokenize` exposes pure-Blood GGUF tokenization over HTTP alongside the existing OpenAI and MCP routes.

### One-command Wave P7 reproduction

```bash
COLAB_GPU=1 BLOOD_THREADS=4 bash tools/run-llm-gpu-verify.sh
```
