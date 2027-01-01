# Real Open-Weights GGUF End-to-End LLM Verification

This document records the live end-to-end verification of BML's pure-Blood LLM inference stack (`bml.tokenizer` + `bml.llm` + `bml.torch` GGUF loader + `bml.serve`, sole `DT_NEEDED = [libc.so.6]`, zero Python/PyTorch/C++ runtime calls) against real public HuggingFace open-weights GGUF checkpoints on Google Colab (`Tesla T4`, Ubuntu 24.04.5 LTS x86_64, `blood 0.0.29`).

## Model Provenance

- **HuggingFace GGUF repo**: `bartowski/SmolLM2-135M-Instruct-GGUF`
- **Filename**: `SmolLM2-135M-Instruct-Q8_0.gguf`
- **File size**: `145,274,368` bytes (`139 MiB`, stored outside git at `/tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf`)
- **SHA-256**: `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`
- **Architecture metadata (parsed directly from GGUF v3 by `bml.llm.LlamaConfig.from_gguf`)**:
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
  - Tensors: `272` total (`211` `Q8_0` + `61` `F32`)
- **Reference implementations (dev-only verification on `bml-gpu`)**:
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
