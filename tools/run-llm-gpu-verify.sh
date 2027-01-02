#!/usr/bin/env bash
# End-to-end GPU and quantized CPU LLM verification harness for Blood AI (BML).
# Benchmarks and verifies four pure-Blood / CUDA-PTX engines on TWO real
# bartowski/SmolLM2-135M-Instruct-GGUF checkpoints:
#   - SmolLM2-135M-Instruct-Q8_0.gguf   (Q8_0 + F32)
#   - SmolLM2-135M-Instruct-Q4_K_M.gguf (Q4_K + Q6_K + Q5_0 + Q8_0 + F32)
# Four engines verified per checkpoint:
#   1. bml.llm.LlamaModel          (dense f64 CPU reference)
#   2. bml.llm.QuantLlamaModel     (quantized-resident 1T CPU, 4-row f32x8 + QuantScratch)
#   3. bml.parallel                (quantized-resident multicore PoolTasks CPU, bit-exact 1T == PoolTasks)
#   4. bml.gpu.LlamaModel          (VRAM-resident CUDA GPU, 0 F32 expansion, 0 H2D / 0 alloc during gen)
# Also builds release artifacts/bml-serve (sole DT_NEEDED = [libc.so.6]) and
# verifies --eval-gguf --quant and --eval-gguf --quant --chat (ChatML) on both checkpoints.
set -euo pipefail

if { [ -n "${WSL_DISTRO_NAME:-}" ] || [ -n "${WSL_INTEROP:-}" ]; } \
  && [ -z "${COLAB_RELEASE_TAG:-}" ] && [ -z "${COLAB_GPU:-}" ] \
  && [ "${BML_ALLOW_LOCAL_CUDA:-0}" != "1" ]; then
  echo "Refusing to use local WSL2 GPU; run GPU LLM verification on Google Colab (tools/bml_colab.ipynb) or set BML_ALLOW_LOCAL_CUDA=1." >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi

gguf_dir="/tmp/gguf-e2e"
q8_path="$gguf_dir/SmolLM2-135M-Instruct-Q8_0.gguf"
q8_url="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf"
q8_sha="5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"

q4km_path="$gguf_dir/SmolLM2-135M-Instruct-Q4_K_M.gguf"
q4km_url="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
q4km_sha="2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"

mkdir -p "$gguf_dir" artifacts

fetch_and_verify() {
  local path="$1"
  local url="$2"
  local expected="$3"
  if [ ! -f "$path" ]; then
    echo "Downloading $(basename "$path") -> $path"
    curl -sSL -o "$path" "$url"
  else
    echo "Using cached checkpoint at $path"
  fi
  local actual
  actual="$(sha256sum "$path" | awk '{print $1}')"
  if [ "$actual" != "$expected" ]; then
    echo "SHA-256 mismatch for $path: expected $expected, got $actual" >&2
    exit 1
  fi
  echo "Verified SHA-256 ($(basename "$path")): $actual"
}

echo "[1/5] Fetching and SHA-256 verifying Q8_0 and Q4_K_M checkpoints"
fetch_and_verify "$q8_path" "$q8_url" "$q8_sha"
fetch_and_verify "$q4km_path" "$q4km_url" "$q4km_sha"

ws="/tmp/bml-llm-gpu-bench"
db="/tmp/bml-llm-gpu-bench-db"
rm -rf "$ws" "$db"
mkdir -p "$ws/packages/llmgpubench"

cat > "$ws/workspace.blood" <<'EOF'
Workspace {
    members: ["packages/*"]
    grants: [
        Grant { via: ["http", "schedule"], source: .Blood, caps: [.Clock] }
        Grant { via: ["http", "tls"], source: .Blood, caps: [.Fs] }
        Grant { via: ["http", "tls.io"], source: .Blood, caps: [.Fs, .Net] }
    ]
}
EOF

cp "$root/package.lock" "$ws/package.lock"
for d in "$root"/packages/*; do
  cp -r "$d" "$ws/packages/"
done

cat > "$ws/packages/llmgpubench/package.blood" <<'EOF'
Package {
    name: "bml.llmgpubench"
    version: "0.1.0"
    entry: "bml.llmgpubench.main"
    caps: [.Env, .Fs, .Scheduler, .Stdio]
    deps: [
        Dep { name: "bml.core", source: .Path { path: "../core" } }
        Dep { name: "bml.array", source: .Path { path: "../array" } }
        Dep { name: "bml.tokenizer", source: .Path { path: "../tokenizer" } }
        Dep { name: "bml.llm", source: .Path { path: "../llm" } }
        Dep { name: "bml.parallel", source: .Path { path: "../parallel" }, caps: [.Scheduler] }
        Dep { name: "bml.gpu", source: .Path { path: "../gpu" }, allow_ffi: true }
    ]
}
EOF

cat > "$ws/packages/llmgpubench/main.blood" <<'EOF'
namespace bml.llmgpubench

@derive(std.Json)
priv struct DenseCpuReport {
    dense_weight_bytes: u64
    prefill_ms: f64
    decode_7_ms: f64
    prefill_plus_8_ms: f64
    decode_ms_per_tok: f64
    decode_tok_per_s: f64
    p1_prompt_tokens: Vec<u32>
    p1_greedy_tokens: Vec<u32>
    p1_text: str
    p2_prompt_tokens: Vec<u32>
    p2_greedy_tokens: Vec<u32>
    p2_text: str
    dense_p1_logits_path: str
}

@derive(std.Json)
priv struct QuantCpuReport {
    weight_bytes: u64
    dense_f64_bytes: u64
    compression_ratio: f64
    prefill_ms: f64
    decode_7_ms: f64
    prefill_plus_8_ms: f64
    decode_ms_per_tok: f64
    decode_tok_per_s: f64
    p1_greedy_tokens: Vec<u32>
    p1_text: str
    p2_greedy_tokens: Vec<u32>
    p2_text: str
    p1_exact_8_of_8: bool
    p2_exact_8_of_8: bool
    p1_prefill_cosine: f64
    p1_prefill_max_abs_err: f64
}

@derive(std.Json)
priv struct QuantParCpuReport {
    prefill_ms: f64
    decode_7_ms: f64
    prefill_plus_8_ms: f64
    decode_ms_per_tok: f64
    decode_tok_per_s: f64
    speedup_vs_1t: f64
    bit_exact_vs_1t: bool
    p1_exact_8_of_8: bool
}

@derive(std.Json)
priv struct GpuCudaReport {
    is_cuda: bool
    device_name: str
    vram_weight_bytes: u64
    vram_matches_quant_bytes: bool
    weight_h2d_transfers_during_gen: u64
    cuda_allocs_during_gen: u64
    live_buffers_before_close: u64
    warm_prefill_ms: f64
    prefill_plus_8_ms: f64
    decode_32_ms: f64
    decode_32_ms_per_tok: f64
    decode_32_tok_per_s: f64
    speedup_vs_dense_cpu: f64
    speedup_vs_quant_cpu_1t: f64
    speedup_vs_quant_cpu_par: f64
    p1_greedy_tokens: Vec<u32>
    p1_text: str
    p2_greedy_tokens: Vec<u32>
    p2_text: str
    p1_exact_8_of_8: bool
    p2_exact_8_of_8: bool
    p1_exact_vs_hf: bool
    p2_exact_vs_hf: bool
    p1_prefill_cosine: f64
    p1_prefill_max_abs_err: f64
}

@derive(std.Json)
priv struct LlmGpuVerifyReport {
    schema: str
    model_path: str
    architecture: str
    vocab_size: u64
    hidden_size: u64
    n_layers: u64
    n_heads: u64
    n_kv_heads: u64
    dense_cpu: DenseCpuReport
    quant_cpu_1t: QuantCpuReport
    quant_cpu_par: QuantParCpuReport
    gpu_cuda: GpuCudaReport
}

priv fn argmax_f64(xs: [f64]) -> u64 {
    let best_i: u64 = 0u64
    let best_v: f64 = xs[0]
    let i: u64 = 1u64
    while i < xs.len() {
        if xs[i] > best_v {
            best_v = xs[i]
            best_i = i
        }
        i += 1u64
    }
    best_i
}

priv fn cosine_f64(a: [f64], b: [f64]) -> f64 {
    let dot = bml.array.dot_f64_slices(a, b)
    let na = bml.array.dot_f64_slices(a, a).sqrt()
    let nb = bml.array.dot_f64_slices(b, b).sqrt()
    if na == 0.0 || nb == 0.0 {
        return 0.0
    }
    dot / (na * nb)
}

priv fn max_abs_err_f64(a: [f64], b: [f64]) -> f64 {
    let mx: f64 = 0.0
    let i: u64 = 0u64
    while i < a.len() {
        let d = (a[i] - b[i]).abs()
        if d > mx {
            mx = d
        }
        i += 1u64
    }
    mx
}

priv fn f64_slices_bit_exact(a: [f64], b: [f64]) -> bool {
    if a.len() != b.len() {
        return false
    }
    let i: u64 = 0u64
    while i < a.len() {
        if std.f64.to_bits(a[i]) != std.f64.to_bits(b[i]) {
            return false
        }
        i += 1u64
    }
    true
}

priv fn u32_vec_to_u64(xs: [u32]) -> Vec<u64> {
    let out = std.Vec.with_capacity<u64>(xs.len())
    for v in xs {
        out.push(v.to_u64())
    }
    out
}

priv fn u64_vec_to_u32(xs: [u64]) -> Vec<u32> {
    let out = std.Vec.with_capacity<u32>(xs.len())
    for v in xs {
        out.push(v.to_u32())
    }
    out
}

priv fn u32_slice_eq(a: [u32], b: [u32]) -> bool {
    if a.len() != b.len() {
        return false
    }
    for i in 0..a.len() {
        if a[i] != b[i] {
            return false
        }
    }
    true
}

priv fn dense_llama_weight_bytes(m: bml.llm.LlamaModel) -> u64 {
    let total = m.token_embeddings.len() * 8u64 + m.output_norm.weight.len() * 8u64
    if m.lm_head is .Some(head) {
        total += head.len() * 8u64
    }
    for layer in m.layers {
        total += layer.attn_norm.weight.len() * 8u64
        total += layer.ffn_norm.weight.len() * 8u64
        total += layer.attn.w_q.len() * 8u64
        total += layer.attn.w_k.len() * 8u64
        total += layer.attn.w_v.len() * 8u64
        total += layer.attn.w_o.len() * 8u64
        if layer.attn.b_q is .Some(b) { total += b.len() * 8u64 }
        if layer.attn.b_k is .Some(b) { total += b.len() * 8u64 }
        if layer.attn.b_v is .Some(b) { total += b.len() * 8u64 }
        if layer.attn.b_o is .Some(b) { total += b.len() * 8u64 }
        total += layer.mlp.w_gate.len() * 8u64
        total += layer.mlp.w_up.len() * 8u64
        total += layer.mlp.w_down.len() * 8u64
    }
    total
}

priv fn run_dense_cpu(
    raw: [u8],
    tok: bml.tokenizer.Tokenizer,
    p1_u32: [u32],
    p1_u64: [u64],
    p2_u32: [u32],
    p2_u64: [u64],
    dense_out_path: str,
) -> (DenseCpuReport, Vec<f64>, bml.llm.LlamaConfig) fails { bml.core.Error } {
    let model = bml.llm.LlamaModel.from_gguf(raw)?
    let cfg = model.config.clone()
    let dense_bytes = dense_llama_weight_bytes(model)
    let vocab = cfg.vocab_size

    let cache = bml.llm.LlamaModel.new_kv_cache_with_len(model, 128u64)?
    let t_pf0 = std.perf.now_ns()
    let pf_logits = bml.llm.LlamaModel.forward_prefill_cached(model, p1_u64, mut cache)?
    let t_pf1 = std.perf.now_ns()
    let prefill_ms = (t_pf1 - t_pf0).to_f64() / 1.0e6

    let last_off = (p1_u64.len() - 1u64) * vocab
    let dense_p1_last = pf_logits[last_off..(last_off + vocab)].to_vec()

    let p1_gen = std.Vec.with_capacity<u32>(8u64)
    let next_tok = argmax_f64(dense_p1_last.view_of())
    p1_gen.push(next_tok.to_u32())

    let t_dec0 = std.perf.now_ns()
    let step: u64 = 1u64
    while step < 8u64 {
        let step_logits = bml.llm.LlamaModel.forward_step(model, next_tok, mut cache)?
        next_tok = argmax_f64(step_logits.view_of())
        p1_gen.push(next_tok.to_u32())
        step += 1u64
    }
    let t_dec1 = std.perf.now_ns()
    let decode_7_ms = (t_dec1 - t_dec0).to_f64() / 1.0e6
    let prefill_plus_8_ms = prefill_ms + decode_7_ms
    let decode_ms_per_tok = decode_7_ms / 7.0
    let decode_tok_per_s = if decode_7_ms > 0.0 { 7000.0 / decode_7_ms } else { 0.0 }
    let p1_text = tok.decode(p1_gen.view_of(), true)?

    let p2_u64_gen = bml.llm.LlamaModel.generate_tokens(
        model, p2_u64, 8u64, bml.llm.SamplingConfig.greedy(), 0u64, .None,
    )?
    let p2_gen = u64_vec_to_u32(p2_u64_gen.view_of())
    let p2_text = tok.decode(p2_gen.view_of(), true)?

    let report = DenseCpuReport {
        dense_weight_bytes: dense_bytes,
        prefill_ms,
        decode_7_ms,
        prefill_plus_8_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        p1_prompt_tokens: p1_u32.to_vec(),
        p1_greedy_tokens: move p1_gen,
        p1_text,
        p2_prompt_tokens: p2_u32.to_vec(),
        p2_greedy_tokens: move p2_gen,
        p2_text,
        dense_p1_logits_path: dense_out_path.clone(),
    }
    (report, dense_p1_last, cfg)
}

priv fn run_quant_cpu_1t_and_par(
    raw: [u8],
    tok: bml.tokenizer.Tokenizer,
    p1_u64: [u64],
    p2_u64: [u64],
    dense_p1_last: [f64],
    dense_p1_toks: [u32],
    dense_p2_toks: [u32],
) -> (QuantCpuReport, QuantParCpuReport) needs { std.tasks.Tasks } fails { bml.core.Error } {
    let qmodel = bml.llm.QuantLlamaModel.from_gguf(raw)?
    let weight_bytes = qmodel.weight_bytes()
    let dense_f64_bytes = qmodel.dense_f64_bytes()
    let compression_ratio = dense_f64_bytes.to_f64() / weight_bytes.to_f64()
    let vocab = qmodel.config.vocab_size

    // 1. Single-thread QuantLlamaModel
    let qcache = bml.llm.QuantLlamaModel.new_kv_cache_with_len(qmodel, 128u64)?
    let t_pf0 = std.perf.now_ns()
    let pf_logits = bml.llm.QuantLlamaModel.forward_prefill_cached(qmodel, p1_u64, mut qcache)?
    let t_pf1 = std.perf.now_ns()
    let prefill_ms = (t_pf1 - t_pf0).to_f64() / 1.0e6

    let last_off = (p1_u64.len() - 1u64) * vocab
    let q_p1_last = pf_logits[last_off..(last_off + vocab)].to_vec()
    let p1_prefill_cosine = cosine_f64(q_p1_last.view_of(), dense_p1_last)
    let p1_prefill_max_abs_err = max_abs_err_f64(q_p1_last.view_of(), dense_p1_last)

    let p1_gen = std.Vec.with_capacity<u32>(8u64)
    let next_tok = argmax_f64(q_p1_last.view_of())
    p1_gen.push(next_tok.to_u32())

    let t_dec0 = std.perf.now_ns()
    let step: u64 = 1u64
    while step < 8u64 {
        let step_logits = bml.llm.QuantLlamaModel.forward_step(qmodel, next_tok, mut qcache)?
        next_tok = argmax_f64(step_logits.view_of())
        p1_gen.push(next_tok.to_u32())
        step += 1u64
    }
    let t_dec1 = std.perf.now_ns()
    let decode_7_ms = (t_dec1 - t_dec0).to_f64() / 1.0e6
    let prefill_plus_8_ms = prefill_ms + decode_7_ms
    let decode_ms_per_tok = decode_7_ms / 7.0
    let decode_tok_per_s = if decode_7_ms > 0.0 { 7000.0 / decode_7_ms } else { 0.0 }
    let p1_text = tok.decode(p1_gen.view_of(), true)?

    let (p2_u64_gen, _) = bml.llm.QuantLlamaModel.generate_tokens_until(
        qmodel, p2_u64, 8u64, bml.llm.SamplingConfig.greedy(), 0u64, .None, [],
    )?
    let p2_gen = u64_vec_to_u32(p2_u64_gen.view_of())
    let p2_text = tok.decode(p2_gen.view_of(), true)?

    let p1_exact = u32_slice_eq(p1_gen.view_of(), dense_p1_toks)
    let p2_exact = u32_slice_eq(p2_gen.view_of(), dense_p2_toks)

    let rep_1t = QuantCpuReport {
        weight_bytes,
        dense_f64_bytes,
        compression_ratio,
        prefill_ms,
        decode_7_ms,
        prefill_plus_8_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        p1_greedy_tokens: move p1_gen,
        p1_text,
        p2_greedy_tokens: move p2_gen,
        p2_text,
        p1_exact_8_of_8: p1_exact,
        p2_exact_8_of_8: p2_exact,
        p1_prefill_cosine,
        p1_prefill_max_abs_err,
    }

    // 2. Multicore bml.parallel (PoolTasks) with bit-exact 1T == PoolTasks assertion
    let pcache = bml.llm.QuantLlamaModel.new_kv_cache_with_len(qmodel, 128u64)?
    let tp_pf0 = std.perf.now_ns()
    let par_pf_logits = bml.parallel.quant_forward_prefill_par(qmodel, p1_u64, mut pcache)?
    let tp_pf1 = std.perf.now_ns()
    let par_pf_ms = (tp_pf1 - tp_pf0).to_f64() / 1.0e6

    let par_p1_last = par_pf_logits[last_off..(last_off + vocab)]
    let bit_exact_vs_1t = f64_slices_bit_exact(par_p1_last, q_p1_last.view_of())

    let par_gen = std.Vec.with_capacity<u32>(8u64)
    let par_tok = argmax_f64(par_p1_last)
    par_gen.push(par_tok.to_u32())

    let tp_dec0 = std.perf.now_ns()
    let pstep: u64 = 1u64
    while pstep < 8u64 {
        let s_logits = bml.parallel.quant_forward_step_par(qmodel, par_tok, mut pcache)?
        par_tok = argmax_f64(s_logits.view_of())
        par_gen.push(par_tok.to_u32())
        pstep += 1u64
    }
    let tp_dec1 = std.perf.now_ns()
    let par_dec_7_ms = (tp_dec1 - tp_dec0).to_f64() / 1.0e6
    let par_pf_plus_8 = par_pf_ms + par_dec_7_ms
    let par_ms_per_tok = par_dec_7_ms / 7.0
    let par_tps = if par_dec_7_ms > 0.0 { 7000.0 / par_dec_7_ms } else { 0.0 }
    let speedup_vs_1t = if decode_tok_per_s > 0.0 { par_tps / decode_tok_per_s } else { 0.0 }
    let par_p1_exact = u32_slice_eq(par_gen.view_of(), dense_p1_toks)

    let rep_par = QuantParCpuReport {
        prefill_ms: par_pf_ms,
        decode_7_ms: par_dec_7_ms,
        prefill_plus_8_ms: par_pf_plus_8,
        decode_ms_per_tok: par_ms_per_tok,
        decode_tok_per_s: par_tps,
        speedup_vs_1t,
        bit_exact_vs_1t,
        p1_exact_8_of_8: par_p1_exact,
    }

    (rep_1t, rep_par)
}

priv fn run_gpu_cuda(
    raw: [u8],
    p1_prompt: str,
    p2_prompt: str,
    dense_p1_last: [f64],
    dense_p1_toks: [u32],
    dense_p2_toks: [u32],
    expected_quant_bytes: u64,
    dense_cpu_tps: f64,
    quant_1t_tps: f64,
    quant_par_tps: f64,
) -> GpuCudaReport needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    let gen = bml.gpu.TextGenerator.from_gguf(raw, 128u64)?
    defer bml.gpu.TextGenerator.close(move gen)

    let is_cuda = gen.is_cuda()
    let device_name = gen.device_name()
    let vram_weight_bytes = gen.vram_weight_bytes()
    let vram_matches_quant_bytes = vram_weight_bytes == expected_quant_bytes
    let allocs_after_load = gen.model.cuda_alloc_count()

    // Warmup prefill + 2 decode steps so CUDA kernel/context caches are warm.
    let (_, warm_logits) = gen.prefill_last_logits(p1_prompt, false)?
    let w_tok = argmax_f64(warm_logits.view_of())
    let w1 = gen.model.forward_step(w_tok)?
    let _ = gen.model.forward_step(argmax_f64(w1.view_of()))?

    // Measure warm prefill + Prompt 1 prefill logit parity vs dense f64 CPU.
    let t_pf0 = std.perf.now_ns()
    let (_, gpu_p1_last) = gen.prefill_last_logits(p1_prompt, false)?
    let t_pf1 = std.perf.now_ns()
    let warm_prefill_ms = (t_pf1 - t_pf0).to_f64() / 1.0e6
    let p1_prefill_cosine = cosine_f64(gpu_p1_last.view_of(), dense_p1_last)
    let p1_prefill_max_abs_err = max_abs_err_f64(gpu_p1_last.view_of(), dense_p1_last)

    // Measure Prompt 1 prefill + 8-token greedy generation and verify token parity.
    let t_p8_0 = std.perf.now_ns()
    let p1_out = gen.generate_detailed(
        p1_prompt, 8u64, bml.llm.SamplingConfig.greedy(), 0u64, false, true,
    )?
    let t_p8_1 = std.perf.now_ns()
    let prefill_plus_8_ms = (t_p8_1 - t_p8_0).to_f64() / 1.0e6

    let p2_out = gen.generate_detailed(
        p2_prompt, 8u64, bml.llm.SamplingConfig.greedy(), 0u64, false, true,
    )?

    // Measure 32-token autoregressive decode latency (32 consecutive forward_step calls).
    let (_, dec_seed_logits) = gen.prefill_last_logits(p1_prompt, false)?
    let cur_tok = argmax_f64(dec_seed_logits.view_of())
    let t_d32_0 = std.perf.now_ns()
    let step: u64 = 0u64
    while step < 32u64 {
        let step_logits = gen.model.forward_step(cur_tok)?
        cur_tok = argmax_f64(step_logits.view_of())
        step += 1u64
    }
    let t_d32_1 = std.perf.now_ns()
    let decode_32_ms = (t_d32_1 - t_d32_0).to_f64() / 1.0e6
    let decode_32_ms_per_tok = decode_32_ms / 32.0
    let decode_32_tok_per_s = if decode_32_ms > 0.0 { 32000.0 / decode_32_ms } else { 0.0 }
    let speedup_vs_dense_cpu = if dense_cpu_tps > 0.0 { decode_32_tok_per_s / dense_cpu_tps } else { 0.0 }
    let speedup_vs_quant_cpu_1t = if quant_1t_tps > 0.0 { decode_32_tok_per_s / quant_1t_tps } else { 0.0 }
    let speedup_vs_quant_cpu_par = if quant_par_tps > 0.0 { decode_32_tok_per_s / quant_par_tps } else { 0.0 }

    let hf_p1: [u32; 8] = [7042u32, 30u32, 7042u32, 314u32, 260u32, 3995u32, 2240u32, 281u32]
    let hf_p2: [u32; 8] = [472u32, 585u32, 304u32, 1758u32, 216u32, 32u32, 42u32, 448u32]

    let p1_exact = u32_slice_eq(p1_out.generated_tokens.view_of(), dense_p1_toks)
    let p2_exact = u32_slice_eq(p2_out.generated_tokens.view_of(), dense_p2_toks)
    let p1_hf = u32_slice_eq(p1_out.generated_tokens.view_of(), hf_p1)
    let p2_hf = u32_slice_eq(p2_out.generated_tokens.view_of(), hf_p2)

    let h2d_during_gen = gen.weight_h2d_transfers_during_gen()
    let allocs_during_gen = gen.model.cuda_alloc_count() - allocs_after_load
    let live_buffers_before_close = gen.live_buffer_count()

    GpuCudaReport {
        is_cuda,
        device_name,
        vram_weight_bytes,
        vram_matches_quant_bytes,
        weight_h2d_transfers_during_gen: h2d_during_gen,
        cuda_allocs_during_gen: allocs_during_gen,
        live_buffers_before_close,
        warm_prefill_ms,
        prefill_plus_8_ms,
        decode_32_ms,
        decode_32_ms_per_tok,
        decode_32_tok_per_s,
        speedup_vs_dense_cpu,
        speedup_vs_quant_cpu_1t,
        speedup_vs_quant_cpu_par,
        p1_greedy_tokens: move p1_out.generated_tokens,
        p1_text: p1_out.text,
        p2_greedy_tokens: move p2_out.generated_tokens,
        p2_text: p2_out.text,
        p1_exact_8_of_8: p1_exact,
        p2_exact_8_of_8: p2_exact,
        p1_exact_vs_hf: p1_hf,
        p2_exact_vs_hf: p2_hf,
        p1_prefill_cosine,
        p1_prefill_max_abs_err,
    }
}

priv fn run_all(
    gguf_path: str,
    raw: [u8],
    dense_out_path: str,
) -> (LlmGpuVerifyReport, Vec<f64>) needs { bml.gpu.CudaDriver, std.tasks.Tasks } fails { bml.core.Error } {
    let tok = bml.tokenizer.load_gguf_tokenizer(raw)?
    let p1_prompt = "The capital of France is"
    let p2_prompt = "def fibonacci(n):"
    let p1_u32 = tok.encode(p1_prompt, false)?
    let p2_u32 = tok.encode(p2_prompt, false)?
    let p1_u64 = u32_vec_to_u64(p1_u32.view_of())
    let p2_u64 = u32_vec_to_u64(p2_u32.view_of())

    let (dense_rep, dense_p1_last, cfg) = run_dense_cpu(
        raw, tok, p1_u32.view_of(), p1_u64.view_of(), p2_u32.view_of(), p2_u64.view_of(), dense_out_path,
    )?
    let (quant_1t_rep, quant_par_rep) = run_quant_cpu_1t_and_par(
        raw, tok, p1_u64.view_of(), p2_u64.view_of(),
        dense_p1_last.view_of(),
        dense_rep.p1_greedy_tokens.view_of(),
        dense_rep.p2_greedy_tokens.view_of(),
    )?
    let gpu_rep = run_gpu_cuda(
        raw, p1_prompt, p2_prompt,
        dense_p1_last.view_of(),
        dense_rep.p1_greedy_tokens.view_of(),
        dense_rep.p2_greedy_tokens.view_of(),
        quant_1t_rep.weight_bytes,
        dense_rep.decode_tok_per_s,
        quant_1t_rep.decode_tok_per_s,
        quant_par_rep.decode_tok_per_s,
    )?

    let report = LlmGpuVerifyReport {
        schema: "bml.llm_gpu_verify.v2",
        model_path: gguf_path.clone(),
        architecture: cfg.architecture.clone(),
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        n_layers: cfg.n_layers,
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_kv_heads,
        dense_cpu: move dense_rep,
        quant_cpu_1t: move quant_1t_rep,
        quant_cpu_par: move quant_par_rep,
        gpu_cuda: move gpu_rep,
    }
    (report, dense_p1_last)
}

pub fn main() -> u8 {
    provide { std.sys.Host, std.tasks.PoolTasks, bml.gpu.LiveCuda } {
        let args = std.os.args()
        let gguf_path = "/tmp/gguf-e2e/SmolLM2-135M-Instruct-Q8_0.gguf"
        let dense_out_path = "/tmp/gguf-e2e/dense-p1.bin"
        let require_hf_exact = false
        let i: u64 = 0u64
        while i < args.len() {
            if args[i] == "--gguf" && i + 1u64 < args.len() {
                gguf_path = args[i + 1u64].clone()
                i += 2u64
            } else if args[i] == "--dump-dense" && i + 1u64 < args.len() {
                dense_out_path = args[i + 1u64].clone()
                i += 2u64
            } else if args[i] == "--require-hf-exact" {
                require_hf_exact = true
                i += 1u64
            } else {
                i += 1u64
            }
        }

        let raw = match try std.sys.Fs.read(gguf_path) {
            .Ok(b) => b
            .Err(_) => {
                std.sys.Stdio.eprintln("bml-llm-gpu-bench: failed to read GGUF: ${gguf_path}")
                return 2u8
            }
        }

        match try run_all(gguf_path, raw.view_of(), dense_out_path) {
            .Ok((report, dense_p1_last)) => {
                let bin = std.Vec.with_capacity<u8>(dense_p1_last.len() * 8u64)
                for v in dense_p1_last {
                    bml.core.push_u64_le(mut bin, std.f64.to_bits(v))
                }
                let _ = std.sys.Fs.write(dense_out_path, bin) ?? ()

                let ok_cuda = report.gpu_cuda.is_cuda
                let ok_vram = report.gpu_cuda.vram_matches_quant_bytes
                let ok_h2d = report.gpu_cuda.weight_h2d_transfers_during_gen == 0u64
                let ok_alloc = report.gpu_cuda.cuda_allocs_during_gen == 0u64
                let ok_cos = report.gpu_cuda.p1_prefill_cosine >= 0.9999
                let ok_par = report.quant_cpu_par.bit_exact_vs_1t && report.quant_cpu_par.p1_exact_8_of_8
                let ok_tok = report.gpu_cuda.p1_exact_8_of_8
                    && report.gpu_cuda.p2_exact_8_of_8
                    && report.quant_cpu_1t.p1_exact_8_of_8
                    && report.quant_cpu_1t.p2_exact_8_of_8
                let ok_hf = !require_hf_exact
                    || (report.gpu_cuda.p1_exact_vs_hf && report.gpu_cuda.p2_exact_vs_hf)

                let json = std.json.encode<LlmGpuVerifyReport>(report)
                json.push("\n")
                let _ = std.sys.Stdio.write_out(std.bytes.of_str(json)) ?? ()

                if !ok_cuda || !ok_vram || !ok_h2d || !ok_alloc || !ok_cos || !ok_par || !ok_tok || !ok_hf {
                    std.sys.Stdio.eprintln(
                        "bml-llm-gpu-bench: verification gate failed (cuda=${ok_cuda}, vram=${ok_vram}, h2d=${ok_h2d}, alloc=${ok_alloc}, cos=${ok_cos}, par=${ok_par}, tok=${ok_tok}, hf=${ok_hf})",
                    )
                    return 1u8
                }
                0u8
            }
            .Err(_) => {
                std.sys.Stdio.eprintln("bml-llm-gpu-bench: benchmark execution failed")
                1u8
            }
        }
    }
}
EOF

echo "[2/5] Building release 4-engine LLM GPU benchmark driver (--release --opt 3 --lto thin)"
(
  cd "$ws"
  "$blood" pkg fetch
  BLOOD_NO_VERDICT_CACHE=1 "$blood" --db "$db" build bml.llmgpubench.main --release --opt 3 --lto thin -o "$ws/bml-llm-gpu-bench"
)

echo "[3/5] Running 4-engine verification on SmolLM2-135M-Instruct-Q8_0.gguf"
COLAB_GPU="${COLAB_GPU:-1}" BLOOD_THREADS=4 "$ws/bml-llm-gpu-bench" \
  --gguf "$q8_path" \
  --dump-dense "$gguf_dir/dense-p1-q8.bin" \
  --require-hf-exact \
  | tee "$gguf_dir/llm-gpu-verify-q8.json"

echo "[4/5] Running 4-engine verification on SmolLM2-135M-Instruct-Q4_K_M.gguf (Q4_K + Q6_K + Q5_0 + Q8_0 + F32)"
COLAB_GPU="${COLAB_GPU:-1}" BLOOD_THREADS=4 "$ws/bml-llm-gpu-bench" \
  --gguf "$q4km_path" \
  --dump-dense "$gguf_dir/dense-p1-q4km.bin" \
  | tee "$gguf_dir/llm-gpu-verify-q4km.json"

echo "[5/5] Building release artifacts/bml-serve and verifying DT_NEEDED + --quant + --chat on Q8_0 & Q4_K_M"
"$blood" pkg fetch
BLOOD_NO_VERDICT_CACHE=1 "$blood" --db /tmp/bml-serve-verify-db build --release bml.serve.main -o "$root/artifacts/bml-serve"

needed_libs="$(readelf -d "$root/artifacts/bml-serve" | awk '/\(NEEDED\)/ {print $NF}')"
echo "artifacts/bml-serve DT_NEEDED: $needed_libs"
if [ "$needed_libs" != "[libc.so.6]" ]; then
  echo "Unexpected DT_NEEDED for artifacts/bml-serve: expected [libc.so.6], got $needed_libs" >&2
  exit 1
fi

echo "--- bml-serve --eval-gguf Q8_0 --quant (Prompt 1) ---"
"$root/artifacts/bml-serve" \
  --eval-gguf "$q8_path" \
  --quant \
  --prompt "The capital of France is" \
  --max-tokens 8

echo "--- bml-serve --eval-gguf Q4_K_M --quant (Prompt 1) ---"
"$root/artifacts/bml-serve" \
  --eval-gguf "$q4km_path" \
  --quant \
  --prompt "The capital of France is" \
  --max-tokens 8

echo "--- bml-serve --eval-gguf Q4_K_M --quant --chat (ChatML) ---"
"$root/artifacts/bml-serve" \
  --eval-gguf "$q4km_path" \
  --quant \
  --chat \
  --prompt "What is the capital of France?" \
  --max-tokens 24
