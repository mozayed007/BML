#!/usr/bin/env bash
# Reproducible GPU scaling & Tensor Core benchmark harness for Blood AI (BML).
# Compares Pure-Blood CPU (BLOOD_THREADS=1) vs per-call bml.gpu CUDA PTX
# vs resident linear bml.gpu.Session (fused kernels + stream sync) across:
#   - 256..2048 GEMM (f32, f32_exact f64-accum, f64)
#   - 512..4096 Tensor Core GEMM (f32_simt 4096 baseline + sm_89 f16/bf16/fp8 NN & NT)
#   - 3-layer MLP inference chain 256x512->512->256->10 (f64, f32, f16, bf16, fp8)
#   - GPU-sized 3-layer MLP 2048x2048->2048->2048->64 (f64, f32, f16, bf16, fp8)
# Writes raw JSON evidence to artifacts/gpu-benchmarks-raw.json.
set -euo pipefail

if { [ -n "${WSL_DISTRO_NAME:-}" ] || [ -n "${WSL_INTEROP:-}" ]; } \
  && [ -z "${COLAB_RELEASE_TAG:-}" ] && [ -z "${COLAB_GPU:-}" ] \
  && [ "${BML_ALLOW_LOCAL_CUDA:-0}" != "1" ]; then
  echo "Refusing to use local WSL2 GPU; run GPU benchmarks on Google Colab (tools/bml_colab.ipynb) or set BML_ALLOW_LOCAL_CUDA=1." >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi

mkdir -p artifacts
ws="/tmp/bml-gpu-bench-ws"
db="/tmp/bml-gpu-bench-db"
rm -rf "$ws" "$db"
mkdir -p "$ws/packages/gpubench"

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

cat > "$ws/packages/gpubench/package.blood" <<'EOF'
Package {
    name: "bml.gpubench"
    version: "0.1.0"
    entry: "bml.gpubench.main"
    caps: [.Env, .Fs, .Stdio]
    deps: [
        Dep { name: "bml.core", source: .Path { path: "../core" } }
        Dep { name: "bml.array", source: .Path { path: "../array" } }
        Dep { name: "bml.torch", source: .Path { path: "../torch" } }
        Dep { name: "bml.ptx", source: .Path { path: "../ptx" } }
        Dep { name: "bml.gpu", source: .Path { path: "../gpu" }, allow_ffi: true }
    ]
}
EOF

cat > "$ws/packages/gpubench/gpubench.blood" <<'EOF'
namespace bml.gpubench

@derive(Copy)
struct Stats {
    warmup: u64
    samples: u64
    median_ms: f64
    p95_ms: f64
    min_ms: f64
    max_ms: f64
    gflops: f64
    max_abs_err: f64
    rel_l2_err: f64
}

priv fn compute_stats(
    warmup: u64,
    mut times_ns: Vec<u64>,
    total_flops: f64,
    max_abs_err: f64,
    rel_l2_err: f64,
) -> Stats {
    times_ns.sort_by { a, b =>
        if a < b { .Less } else if a > b { .Greater } else { .Equal }
    }
    let n = times_ns.len()
    let med_ns: f64 = if n % 2 == 1 {
        times_ns[n / 2].to_f64()
    } else {
        0.5 * (times_ns[n / 2 - 1].to_f64() + times_ns[n / 2].to_f64())
    }
    let idx95 = ((n * 95 + 99) / 100) - 1
    let p95_ns = times_ns[idx95].to_f64()
    let min_ns = times_ns[0].to_f64()
    let max_ns = times_ns[n - 1].to_f64()
    let med_ms = med_ns / 1.0e6
    let gflops = if med_ms > 0.0 { total_flops / (med_ms * 1.0e6) } else { 0.0 }
    Stats {
        warmup,
        samples: n,
        median_ms: med_ms,
        p95_ms: p95_ns / 1.0e6,
        min_ms: min_ns / 1.0e6,
        max_ms: max_ns / 1.0e6,
        gflops,
        max_abs_err,
        rel_l2_err,
    }
}

priv fn gen_f64_mat(seed: u64, rows: u64, cols: u64, scale: f64) -> bml.array.Array fails { bml.core.Error } {
    let rng = bml.core.SplitMix64.new(seed)
    let vals = std.Vec.with_capacity<f64>(rows * cols)
    for _ in 0..(rows * cols) {
        vals.push((2.0 * rng.next_f64() - 1.0) * scale)
    }
    bml.array.Array.from_vec_f64(rows, cols, move vals)?
}

priv fn gen_f32_mat(seed: u64, rows: u64, cols: u64, scale: f64) -> bml.array.Array fails { bml.core.Error } {
    let rng = bml.core.SplitMix64.new(seed)
    let vals = std.Vec.with_capacity<f32>(rows * cols)
    for _ in 0..(rows * cols) {
        vals.push(((2.0 * rng.next_f64() - 1.0) * scale).to_f32())
    }
    bml.array.Array.from_vec_f32(rows, cols, move vals)?
}

priv fn to_f64_array(a: bml.array.Array) -> bml.array.Array fails { bml.core.Error } {
    bml.array.Array.from_vec_f64(a.rows(), a.cols(), a.to_f64_vec())?
}

priv fn slice_rows_f64(a: bml.array.Array, nrows: u64) -> bml.array.Array fails { bml.core.Error } {
    let r = if nrows < a.rows() { nrows } else { a.rows() }
    let cols = a.cols()
    let src = a.to_f64_vec()
    let out = std.Vec.with_capacity<f64>(r * cols)
    for i in 0..(r * cols) {
        out.push(src[i])
    }
    bml.array.Array.from_vec_f64(r, cols, move out)?
}

priv fn diff_metrics(actual: bml.array.Array, ref_arr: bml.array.Array) -> (f64, f64) fails { bml.core.Error } {
    let va = actual.to_f64_vec()
    let vb = ref_arr.to_f64_vec()
    let mx: f64 = 0.0
    let num: f64 = 0.0
    let den: f64 = 0.0
    for i in 0..vb.len() {
        if !va[i].is_finite() {
            fail bml.core.Error.NonFinite { index: i }
        }
        let d = va[i] - vb[i]
        let ad = d.abs()
        if ad > mx { mx = ad }
        num += d * d
        den += vb[i] * vb[i]
    }
    let rel = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() }
    (mx, rel)
}

priv fn max_abs_f32(a: bml.array.Array) -> f32 {
    let va = a.to_f64_vec()
    let mx: f64 = 0.0
    for v in va {
        let av = v.abs()
        if av > mx { mx = av }
    }
    mx.to_f32()
}

priv fn safe_fp8_scale(a: bml.array.Array) -> f32 {
    let s = max_abs_f32(a) / 448.0f32
    if s > 1.0e-12f32 { s } else { 1.0e-12f32 }
}

priv fn safe_fp8_scale_f16acc(a: bml.array.Array) -> f32 {
    // Scale unscaled E4M3 operands into [-8, 8] so dot products stay well under f16 max (65504) up to K=4096.
    let s = max_abs_f32(a) / 8.0f32
    if s > 1.0e-12f32 { s } else { 1.0e-12f32 }
}

priv fn push_row(mut out: str, first: bool, workload: str, mode: str, shape: str, dtype: str, st: Stats) {
    if !first { out.push(",\n") }
    out.push("    {\"workload\":\"")
    out.push(workload)
    out.push("\",\"mode\":\"")
    out.push(mode)
    out.push("\",\"shape\":\"")
    out.push(shape)
    out.push("\",\"dtype\":\"")
    out.push(dtype)
    out.push("\",\"warmup\":${st.warmup},\"samples\":${st.samples},\"median_ms\":")
    std.text.push_f64_shortest(mut out, st.median_ms)
    out.push(",\"p95_ms\":")
    std.text.push_f64_shortest(mut out, st.p95_ms)
    out.push(",\"min_ms\":")
    std.text.push_f64_shortest(mut out, st.min_ms)
    out.push(",\"max_ms\":")
    std.text.push_f64_shortest(mut out, st.max_ms)
    out.push(",\"gflops\":")
    std.text.push_f64_shortest(mut out, st.gflops)
    out.push(",\"max_abs_err\":")
    std.text.push_f64_shortest(mut out, st.max_abs_err)
    out.push(",\"rel_l2_err\":")
    std.text.push_f64_shortest(mut out, st.rel_l2_err)
    out.push("}")
}

priv fn bench_gemm_size(
    mut s: bml.gpu.Session,
    mut json: str,
    first_ref: bool,
    n: u64,
    dtype_tag: str,
    is_f32: bool,
    exact_f32: bool,
    cpu_warmup: u64,
    cpu_reps: u64,
    pc_warmup: u64,
    pc_reps: u64,
    res_warmup: u64,
    res_reps: u64,
) -> bool needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    let shape = "${n}x${n}@${n}x${n}"
    let flops = 2.0 * n.to_f64() * n.to_f64() * n.to_f64()
    let a = if is_f32 { gen_f32_mat(1000 + n, n, n, 1.0)? } else { gen_f64_mat(2000 + n, n, n, 1.0)? }
    let b = if is_f32 { gen_f32_mat(3000 + n, n, n, 1.0)? } else { gen_f64_mat(4000 + n, n, n, 1.0)? }

    // 1. Pure-Blood CPU (single thread)
    let cpu_ref = if is_f32 && exact_f32 { bml.gpu.cpu_matmul_f32_exact(a, b)? } else { a.matmul(b)? }
    for _ in 0..cpu_warmup {
        cpu_ref = if is_f32 && exact_f32 { bml.gpu.cpu_matmul_f32_exact(a, b)? } else { a.matmul(b)? }
    }
    let cpu_times: Vec<u64> = []
    for _ in 0..cpu_reps {
        let t0 = std.perf.now_ns()
        let c = if is_f32 && exact_f32 { bml.gpu.cpu_matmul_f32_exact(a, b)? } else { a.matmul(b)? }
        let t1 = std.perf.now_ns()
        cpu_ref = c
        cpu_times.push(t1 - t0)
    }
    let st_cpu = compute_stats(cpu_warmup, mut cpu_times, flops, 0.0, 0.0)
    push_row(mut json, first_ref, "gemm", "cpu_pure", shape, dtype_tag, st_cpu)

    // 2. Per-call bml.gpu (tiled PTX + scratch pool + async DMA)
    let pc_last = if is_f32 && exact_f32 {
        bml.gpu.matmul_f32_exact(a, b, .Cuda)?
    } else {
        bml.gpu.matmul(a, b, .Cuda)?
    }
    for _ in 0..pc_warmup {
        pc_last = if is_f32 && exact_f32 {
            bml.gpu.matmul_f32_exact(a, b, .Cuda)?
        } else {
            bml.gpu.matmul(a, b, .Cuda)?
        }
    }
    let pc_times: Vec<u64> = []
    for _ in 0..pc_reps {
        let t0 = std.perf.now_ns()
        let c = if is_f32 && exact_f32 {
            bml.gpu.matmul_f32_exact(a, b, .Cuda)?
        } else {
            bml.gpu.matmul(a, b, .Cuda)?
        }
        let t1 = std.perf.now_ns()
        pc_last = c
        pc_times.push(t1 - t0)
    }
    let (pc_mae, pc_rel) = diff_metrics(pc_last, cpu_ref)?
    let st_pc = compute_stats(pc_warmup, mut pc_times, flops, pc_mae, pc_rel)
    push_row(mut json, false, "gemm", "gpu_per_call", shape, dtype_tag, st_pc)

    // 3. Resident bml.gpu.Session (matmul_into / matmul_f32_exact_into, zero H2D/D2H in loop)
    let da = s.upload(a)?
    defer s.destroy(move da)
    let db = s.upload(b)?
    defer s.destroy(move db)
    let dc = s.alloc_zeros(a.dtype(), n, n)?
    defer s.destroy(move dc)

    for _ in 0..res_warmup {
        if is_f32 && exact_f32 {
            s.matmul_f32_exact_into(da, db, mut dc)?
        } else {
            s.matmul_into(da, db, mut dc)?
        }
        s.sync()?
    }
    let res_times: Vec<u64> = []
    for _ in 0..res_reps {
        let t0 = std.perf.now_ns()
        if is_f32 && exact_f32 {
            s.matmul_f32_exact_into(da, db, mut dc)?
        } else {
            s.matmul_into(da, db, mut dc)?
        }
        s.sync()?
        let t1 = std.perf.now_ns()
        res_times.push(t1 - t0)
    }
    let res_host = s.download(dc)?
    let (res_mae, res_rel) = diff_metrics(res_host, cpu_ref)?
    let st_res = compute_stats(res_warmup, mut res_times, flops, res_mae, res_rel)
    push_row(mut json, false, "gemm", "gpu_resident", shape, dtype_tag, st_res)
    false
}

priv fn bench_gemm_tc_size(
    mut s: bml.gpu.Session,
    mut json: str,
    n: u64,
    has_sm80: bool,
    has_sm89: bool,
) -> () needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    let shape = "${n}x${n}@${n}x${n}"
    let flops = 2.0 * n.to_f64() * n.to_f64() * n.to_f64()
    let a = gen_f32_mat(5000 + n, n, n, 1.0)?
    let b = gen_f32_mat(6000 + n, n, n, 1.0)?
    let b_t = b.transpose()

    // Exact f64 reference: full 100% matrix verification across all sizes (512..4096).
    let check_rows = n
    let ref64 = slice_rows_f64(a, check_rows)?.matmul(to_f64_array(b)?)?

    // f32 SIMT baseline at 4096 (matches gemm_tc comparison table)
    if n == 4096 {
        let da32 = s.upload(a)?
        defer s.destroy(move da32)
        let db32 = s.upload(b)?
        defer s.destroy(move db32)
        let dc32 = s.alloc_zeros(.F32, n, n)?
        defer s.destroy(move dc32)
        for _ in 0..5 {
            s.matmul_into(da32, db32, mut dc32)?
            s.sync()?
        }
        let ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_into(da32, db32, mut dc32)?
            s.sync()?
            ts.push(std.perf.now_ns() - t0)
        }
        let (mae, rel) = diff_metrics(slice_rows_f64(s.download(dc32)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "f32_simt", compute_stats(5, mut ts, flops, mae, rel))
    }

    if !has_sm80 {
        return
    }

    // F16 (f32acc and f16acc)
    {
        let da16 = s.upload_f16(a)?
        defer s.destroy(move da16)
        let db16 = s.upload_f16(b)?
        defer s.destroy(move db16)
        let dc16 = s.alloc_device_zeros(.F16, n, n, 1.0f32)?
        defer s.destroy(move dc16)

        for _ in 0..5 { s.matmul_tc_into(da16, db16, mut dc16, .F32)?; s.sync()? }
        let ts1: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_tc_into(da16, db16, mut dc16, .F32)?
            s.sync()?
            ts1.push(std.perf.now_ns() - t0)
        }
        let (mae1, rel1) = diff_metrics(slice_rows_f64(s.download_to_f32(dc16)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "f16_f32acc", compute_stats(5, mut ts1, flops, mae1, rel1))

        for _ in 0..5 { s.matmul_tc_into(da16, db16, mut dc16, .F16)?; s.sync()? }
        let ts2: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_tc_into(da16, db16, mut dc16, .F16)?
            s.sync()?
            ts2.push(std.perf.now_ns() - t0)
        }
        let (mae2, rel2) = diff_metrics(slice_rows_f64(s.download_to_f32(dc16)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "f16_f16acc", compute_stats(5, mut ts2, flops, mae2, rel2))
    }

    // BF16 (f32acc)
    {
        let dab = s.upload_bf16(a)?
        defer s.destroy(move dab)
        let dbb = s.upload_bf16(b)?
        defer s.destroy(move dbb)
        let dcb = s.alloc_device_zeros(.Bf16, n, n, 1.0f32)?
        defer s.destroy(move dcb)

        for _ in 0..5 { s.matmul_tc_into(dab, dbb, mut dcb, .F32)?; s.sync()? }
        let ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_tc_into(dab, dbb, mut dcb, .F32)?
            s.sync()?
            ts.push(std.perf.now_ns() - t0)
        }
        let (mae, rel) = diff_metrics(slice_rows_f64(s.download_to_f32(dcb)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "bf16_f32acc", compute_stats(5, mut ts, flops, mae, rel))
    }

    if !has_sm89 {
        return
    }

    // FP8 E4M3 (NN & NT x f32acc & f16acc)
    {
        let da8 = s.upload_fp8_e4m3(a)?
        defer s.destroy(move da8)
        let db8 = s.upload_fp8_e4m3(b)?
        defer s.destroy(move db8)
        let dbt8 = s.upload_fp8_e4m3(b_t)?
        defer s.destroy(move dbt8)
        let dc8 = s.alloc_device_zeros(.F32, n, n, 1.0f32)?
        defer s.destroy(move dc8)

        for _ in 0..5 { s.matmul_tc_into(da8, db8, mut dc8, .F32)?; s.sync()? }
        let t1: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_tc_into(da8, db8, mut dc8, .F32)?
            s.sync()?
            t1.push(std.perf.now_ns() - t0)
        }
        let (m1, r1) = diff_metrics(slice_rows_f64(s.download_to_f32(dc8)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "fp8_e4m3_nn_f32acc", compute_stats(5, mut t1, flops, m1, r1))

        for _ in 0..5 { s.matmul_nt_tc_into(da8, dbt8, mut dc8, .F32)?; s.sync()? }
        let t2: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_nt_tc_into(da8, dbt8, mut dc8, .F32)?
            s.sync()?
            t2.push(std.perf.now_ns() - t0)
        }
        let (m2, r2) = diff_metrics(slice_rows_f64(s.download_to_f32(dc8)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "fp8_e4m3_nt_f32acc", compute_stats(5, mut t2, flops, m2, r2))

        let da8_16 = s.upload_fp8_e4m3_with_scale(a, safe_fp8_scale_f16acc(a))?
        defer s.destroy(move da8_16)
        let db8_16 = s.upload_fp8_e4m3_with_scale(b, safe_fp8_scale_f16acc(b))?
        defer s.destroy(move db8_16)
        let dbt8_16 = s.upload_fp8_e4m3_with_scale(b_t, safe_fp8_scale_f16acc(b_t))?
        defer s.destroy(move dbt8_16)

        for _ in 0..5 { s.matmul_tc_into(da8_16, db8_16, mut dc8, .F16)?; s.sync()? }
        let t3: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_tc_into(da8_16, db8_16, mut dc8, .F16)?
            s.sync()?
            t3.push(std.perf.now_ns() - t0)
        }
        let (m3, r3) = diff_metrics(slice_rows_f64(s.download_to_f32(dc8)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "fp8_e4m3_nn_f16acc", compute_stats(5, mut t3, flops, m3, r3))

        for _ in 0..5 { s.matmul_nt_tc_into(da8_16, dbt8_16, mut dc8, .F16)?; s.sync()? }
        let t4: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_nt_tc_into(da8_16, dbt8_16, mut dc8, .F16)?
            s.sync()?
            t4.push(std.perf.now_ns() - t0)
        }
        let (m4, r4) = diff_metrics(slice_rows_f64(s.download_to_f32(dc8)?, check_rows)?, ref64)?
        push_row(mut json, false, "gemm_tc", "gpu_resident", shape, "fp8_e4m3_nt_f16acc", compute_stats(5, mut t4, flops, m4, r4))
    }
}

priv fn bench_mlp_suite(
    mut s: bml.gpu.Session,
    mut json: str,
    workload: str,
    batch: u64,
    d0: u64,
    d1: u64,
    d2: u64,
    d3: u64,
    w_scale: f64,
    seed_base: u64,
    cpu_warmup: u64,
    cpu_reps: u64,
    include_per_call: bool,
    has_sm80: bool,
    has_sm89: bool,
) -> () needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    let shape = "${batch}x${d0}->${d1}->${d2}->${d3}"
    let flops = 2.0 * batch.to_f64() * (d0 * d1 + d1 * d2 + d2 * d3).to_f64()

    let x32 = gen_f32_mat(seed_base + 1, batch, d0, 0.25)?
    let w1_32 = gen_f32_mat(seed_base + 2, d0, d1, w_scale)?
    let b1_32 = gen_f32_mat(seed_base + 3, 1, d1, 0.05)?
    let w2_32 = gen_f32_mat(seed_base + 4, d1, d2, w_scale)?
    let b2_32 = gen_f32_mat(seed_base + 5, 1, d2, 0.05)?
    let w3_32 = gen_f32_mat(seed_base + 6, d2, d3, w_scale)?
    let b3_32 = gen_f32_mat(seed_base + 7, 1, d3, 0.05)?

    // Exact f64 inputs constructed directly from f32 values so precision error isolates arithmetic/quantization.
    let x64 = to_f64_array(x32)?
    let w1_64 = to_f64_array(w1_32)?
    let b1_64 = to_f64_array(b1_32)?
    let w2_64 = to_f64_array(w2_32)?
    let b2_64 = to_f64_array(b2_32)?
    let w3_64 = to_f64_array(w3_32)?
    let b3_64 = to_f64_array(b3_32)?

    // 1. CPU Pure (f64 exact reference + f32)
    let ref_h1 = bml.gpu.cpu_relu(x64.matmul(w1_64)?.add(b1_64)?)?
    let ref_h2 = bml.gpu.cpu_relu(ref_h1.matmul(w2_64)?.add(b2_64)?)?
    let ref_out = ref_h2.matmul(w3_64)?.add(b3_64)?
    for _ in 0..cpu_warmup {
        let h1 = bml.gpu.cpu_relu(x64.matmul(w1_64)?.add(b1_64)?)?
        let h2 = bml.gpu.cpu_relu(h1.matmul(w2_64)?.add(b2_64)?)?
        ref_out = h2.matmul(w3_64)?.add(b3_64)?
    }
    let cpu64_ts: Vec<u64> = []
    for _ in 0..cpu_reps {
        let t0 = std.perf.now_ns()
        let h1 = bml.gpu.cpu_relu(x64.matmul(w1_64)?.add(b1_64)?)?
        let h2 = bml.gpu.cpu_relu(h1.matmul(w2_64)?.add(b2_64)?)?
        let out = h2.matmul(w3_64)?.add(b3_64)?
        cpu64_ts.push(std.perf.now_ns() - t0)
        ref_out = out
    }
    push_row(mut json, false, workload, "cpu_pure", shape, "f64", compute_stats(cpu_warmup, mut cpu64_ts, flops, 0.0, 0.0))

    let cpu32_out = bml.gpu.cpu_relu(x32.matmul(w1_32)?.add(b1_32)?)?
    for _ in 0..cpu_warmup {
        let h1 = bml.gpu.cpu_relu(x32.matmul(w1_32)?.add(b1_32)?)?
        let h2 = bml.gpu.cpu_relu(h1.matmul(w2_32)?.add(b2_32)?)?
        cpu32_out = h2.matmul(w3_32)?.add(b3_32)?
    }
    let cpu32_ts: Vec<u64> = []
    for _ in 0..cpu_reps {
        let t0 = std.perf.now_ns()
        let h1 = bml.gpu.cpu_relu(x32.matmul(w1_32)?.add(b1_32)?)?
        let h2 = bml.gpu.cpu_relu(h1.matmul(w2_32)?.add(b2_32)?)?
        let out = h2.matmul(w3_32)?.add(b3_32)?
        cpu32_ts.push(std.perf.now_ns() - t0)
        cpu32_out = out
    }
    let (c32_m, c32_r) = diff_metrics(cpu32_out, ref_out)?
    push_row(mut json, false, workload, "cpu_pure", shape, "f32", compute_stats(cpu_warmup, mut cpu32_ts, flops, c32_m, c32_r))

    // 2. Per-call bml.gpu (optional, f32 & f64)
    if include_per_call {
        let pc32 = cpu32_out.clone()
        for _ in 0..2 {
            let h1 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(x32, w1_32, .Cuda)?, b1_32, .Cuda)?, .Cuda)?
            let h2 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(h1, w2_32, .Cuda)?, b2_32, .Cuda)?, .Cuda)?
            pc32 = bml.gpu.add(bml.gpu.matmul(h2, w3_32, .Cuda)?, b3_32, .Cuda)?
        }
        let pc32_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            let h1 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(x32, w1_32, .Cuda)?, b1_32, .Cuda)?, .Cuda)?
            let h2 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(h1, w2_32, .Cuda)?, b2_32, .Cuda)?, .Cuda)?
            let out = bml.gpu.add(bml.gpu.matmul(h2, w3_32, .Cuda)?, b3_32, .Cuda)?
            pc32_ts.push(std.perf.now_ns() - t0)
            pc32 = out
        }
        let (pm32, pr32) = diff_metrics(pc32, ref_out)?
        push_row(mut json, false, workload, "gpu_per_call", shape, "f32", compute_stats(2, mut pc32_ts, flops, pm32, pr32))

        let pc64 = ref_out.clone()
        for _ in 0..2 {
            let h1 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(x64, w1_64, .Cuda)?, b1_64, .Cuda)?, .Cuda)?
            let h2 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(h1, w2_64, .Cuda)?, b2_64, .Cuda)?, .Cuda)?
            pc64 = bml.gpu.add(bml.gpu.matmul(h2, w3_64, .Cuda)?, b3_64, .Cuda)?
        }
        let pc64_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            let h1 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(x64, w1_64, .Cuda)?, b1_64, .Cuda)?, .Cuda)?
            let h2 = bml.gpu.relu(bml.gpu.add(bml.gpu.matmul(h1, w2_64, .Cuda)?, b2_64, .Cuda)?, .Cuda)?
            let out = bml.gpu.add(bml.gpu.matmul(h2, w3_64, .Cuda)?, b3_64, .Cuda)?
            pc64_ts.push(std.perf.now_ns() - t0)
            pc64 = out
        }
        let (pm64, pr64) = diff_metrics(pc64, ref_out)?
        push_row(mut json, false, workload, "gpu_per_call", shape, "f64", compute_stats(2, mut pc64_ts, flops, pm64, pr64))
    }

    // 3. Resident bml.gpu.Session: f32 SIMT
    {
        let dw1 = s.upload(w1_32)?; defer s.destroy(move dw1)
        let db1 = s.upload(b1_32)?; defer s.destroy(move db1)
        let dw2 = s.upload(w2_32)?; defer s.destroy(move dw2)
        let db2 = s.upload(b2_32)?; defer s.destroy(move db2)
        let dw3 = s.upload(w3_32)?; defer s.destroy(move dw3)
        let db3 = s.upload(b3_32)?; defer s.destroy(move db3)
        let dh1 = s.alloc_zeros(.F32, batch, d1)?; defer s.destroy(move dh1)
        let dh2 = s.alloc_zeros(.F32, batch, d2)?; defer s.destroy(move dh2)
        let dlog = s.alloc_zeros(.F32, batch, d3)?; defer s.destroy(move dlog)
        let dout = s.alloc_zeros(.F32, batch, d3)?; defer s.destroy(move dout)

        let e2e_out = cpu32_out.clone()
        for _ in 0..5 {
            let dx = s.upload(x32)?; defer s.destroy(move dx)
            s.matmul_bias_relu_into(dx, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            e2e_out = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x32)?; defer s.destroy(move dx)
            s.matmul_bias_relu_into(dx, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            let out = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
            e2e_out = out
        }
        let (em, er) = diff_metrics(e2e_out, ref_out)?
        push_row(mut json, false, workload, "gpu_resident_e2e", shape, "f32", compute_stats(5, mut e2e_ts, flops, em, er))

        let dx_res = s.upload(x32)?; defer s.destroy(move dx_res)
        for _ in 0..5 {
            s.matmul_bias_relu_into(dx_res, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_bias_relu_into(dx_res, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let (cm, cr) = diff_metrics(s.download(dout)?, ref_out)?
        push_row(mut json, false, workload, "gpu_resident_compute", shape, "f32", compute_stats(5, mut cmp_ts, flops, cm, cr))
    }

    // 4. Resident bml.gpu.Session: f64 SIMT
    {
        let dw1 = s.upload(w1_64)?; defer s.destroy(move dw1)
        let db1 = s.upload(b1_64)?; defer s.destroy(move db1)
        let dw2 = s.upload(w2_64)?; defer s.destroy(move dw2)
        let db2 = s.upload(b2_64)?; defer s.destroy(move db2)
        let dw3 = s.upload(w3_64)?; defer s.destroy(move dw3)
        let db3 = s.upload(b3_64)?; defer s.destroy(move db3)
        let dh1 = s.alloc_zeros(.F64, batch, d1)?; defer s.destroy(move dh1)
        let dh2 = s.alloc_zeros(.F64, batch, d2)?; defer s.destroy(move dh2)
        let dlog = s.alloc_zeros(.F64, batch, d3)?; defer s.destroy(move dlog)
        let dout = s.alloc_zeros(.F64, batch, d3)?; defer s.destroy(move dout)

        let e2e_out = ref_out.clone()
        for _ in 0..5 {
            let dx = s.upload(x64)?; defer s.destroy(move dx)
            s.matmul_bias_relu_into(dx, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            e2e_out = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x64)?; defer s.destroy(move dx)
            s.matmul_bias_relu_into(dx, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            let out = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
            e2e_out = out
        }
        let (em, er) = diff_metrics(e2e_out, ref_out)?
        push_row(mut json, false, workload, "gpu_resident_e2e", shape, "f64", compute_stats(5, mut e2e_ts, flops, em, er))

        let dx_res = s.upload(x64)?; defer s.destroy(move dx_res)
        for _ in 0..5 {
            s.matmul_bias_relu_into(dx_res, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_bias_relu_into(dx_res, dw1, db1, mut dh1)?
            s.matmul_bias_relu_into(dh1, dw2, db2, mut dh2)?
            s.matmul_into(dh2, dw3, mut dlog)?
            s.bias_add_into(dlog, db3, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let (cm, cr) = diff_metrics(s.download(dout)?, ref_out)?
        push_row(mut json, false, workload, "gpu_resident_compute", shape, "f64", compute_stats(5, mut cmp_ts, flops, cm, cr))
    }

    if !has_sm80 {
        return
    }

    // 5. Resident bml.gpu.Session: f16 Tensor Core (f32acc and f16acc)
    {
        let dw1 = s.upload_f16(w1_32)?; defer s.destroy(move dw1)
        let db1 = s.upload_f16(b1_32)?; defer s.destroy(move db1)
        let dw2 = s.upload_f16(w2_32)?; defer s.destroy(move dw2)
        let db2 = s.upload_f16(b2_32)?; defer s.destroy(move db2)
        let dw3 = s.upload_f16(w3_32)?; defer s.destroy(move dw3)
        let db3 = s.upload_f16(b3_32)?; defer s.destroy(move db3)
        let dx_tc = s.alloc_device_zeros(.F16, batch, d0, 1.0f32)?; defer s.destroy(move dx_tc)
        let dh1 = s.alloc_device_zeros(.F16, batch, d1, 1.0f32)?; defer s.destroy(move dh1)
        let dh2 = s.alloc_device_zeros(.F16, batch, d2, 1.0f32)?; defer s.destroy(move dh2)
        let dlog = s.alloc_device_zeros(.F16, batch, d3, 1.0f32)?; defer s.destroy(move dlog)
        let dout = s.alloc_device_zeros(.F16, batch, d3, 1.0f32)?; defer s.destroy(move dout)

        let acc_modes: [(bml.gpu.AccumMode, str); 2] = [(.F32, "f16_f32acc"), (.F16, "f16_f16acc")]
        for (acc, tag) in acc_modes {
            let e2e_out = cpu32_out.clone()
            for _ in 0..5 {
                let dx_f = s.upload(x32)?; defer s.destroy(move dx_f)
                s.cast_into(dx_f, mut dx_tc)?
                s.matmul_bias_relu_tc_into(dx_tc, dw1, db1, mut dh1, acc)?
                s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_tc_into(dh2, dw3, mut dlog, acc)?
                s.bias_add_into(dlog, db3, mut dout)?
                e2e_out = s.download_to_f32(dout)?
            }
            let e2e_ts: Vec<u64> = []
            for _ in 0..30 {
                let t0 = std.perf.now_ns()
                let dx_f = s.upload(x32)?; defer s.destroy(move dx_f)
                s.cast_into(dx_f, mut dx_tc)?
                s.matmul_bias_relu_tc_into(dx_tc, dw1, db1, mut dh1, acc)?
                s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_tc_into(dh2, dw3, mut dlog, acc)?
                s.bias_add_into(dlog, db3, mut dout)?
                let out = s.download_to_f32(dout)?
                e2e_ts.push(std.perf.now_ns() - t0)
                e2e_out = out
            }
            let (em, er) = diff_metrics(e2e_out, ref_out)?
            push_row(mut json, false, workload, "gpu_resident_e2e", shape, tag, compute_stats(5, mut e2e_ts, flops, em, er))

            let dx_res = s.upload_f16(x32)?; defer s.destroy(move dx_res)
            for _ in 0..5 {
                s.matmul_bias_relu_tc_into(dx_res, dw1, db1, mut dh1, acc)?
                s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_tc_into(dh2, dw3, mut dlog, acc)?
                s.bias_add_into(dlog, db3, mut dout)?
                s.sync()?
            }
            let cmp_ts: Vec<u64> = []
            for _ in 0..30 {
                let t0 = std.perf.now_ns()
                s.matmul_bias_relu_tc_into(dx_res, dw1, db1, mut dh1, acc)?
                s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_tc_into(dh2, dw3, mut dlog, acc)?
                s.bias_add_into(dlog, db3, mut dout)?
                s.sync()?
                cmp_ts.push(std.perf.now_ns() - t0)
            }
            let (cm, cr) = diff_metrics(s.download_to_f32(dout)?, ref_out)?
            push_row(mut json, false, workload, "gpu_resident_compute", shape, tag, compute_stats(5, mut cmp_ts, flops, cm, cr))
        }
    }

    // 6. Resident bml.gpu.Session: bf16 Tensor Core (f32acc)
    {
        let dw1 = s.upload_bf16(w1_32)?; defer s.destroy(move dw1)
        let db1 = s.upload_bf16(b1_32)?; defer s.destroy(move db1)
        let dw2 = s.upload_bf16(w2_32)?; defer s.destroy(move dw2)
        let db2 = s.upload_bf16(b2_32)?; defer s.destroy(move db2)
        let dw3 = s.upload_bf16(w3_32)?; defer s.destroy(move dw3)
        let db3 = s.upload_bf16(b3_32)?; defer s.destroy(move db3)
        let dx_tc = s.alloc_device_zeros(.Bf16, batch, d0, 1.0f32)?; defer s.destroy(move dx_tc)
        let dh1 = s.alloc_device_zeros(.Bf16, batch, d1, 1.0f32)?; defer s.destroy(move dh1)
        let dh2 = s.alloc_device_zeros(.Bf16, batch, d2, 1.0f32)?; defer s.destroy(move dh2)
        let dlog = s.alloc_device_zeros(.Bf16, batch, d3, 1.0f32)?; defer s.destroy(move dlog)
        let dout = s.alloc_device_zeros(.Bf16, batch, d3, 1.0f32)?; defer s.destroy(move dout)

        let e2e_out = cpu32_out.clone()
        for _ in 0..5 {
            let dx_f = s.upload(x32)?; defer s.destroy(move dx_f)
            s.cast_into(dx_f, mut dx_tc)?
            s.matmul_bias_relu_tc_into(dx_tc, dw1, db1, mut dh1, .F32)?
            s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, .F32)?
            s.matmul_tc_into(dh2, dw3, mut dlog, .F32)?
            s.bias_add_into(dlog, db3, mut dout)?
            e2e_out = s.download_to_f32(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx_f = s.upload(x32)?; defer s.destroy(move dx_f)
            s.cast_into(dx_f, mut dx_tc)?
            s.matmul_bias_relu_tc_into(dx_tc, dw1, db1, mut dh1, .F32)?
            s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, .F32)?
            s.matmul_tc_into(dh2, dw3, mut dlog, .F32)?
            s.bias_add_into(dlog, db3, mut dout)?
            let out = s.download_to_f32(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
            e2e_out = out
        }
        let (em, er) = diff_metrics(e2e_out, ref_out)?
        push_row(mut json, false, workload, "gpu_resident_e2e", shape, "bf16_f32acc", compute_stats(5, mut e2e_ts, flops, em, er))

        let dx_res = s.upload_bf16(x32)?; defer s.destroy(move dx_res)
        for _ in 0..5 {
            s.matmul_bias_relu_tc_into(dx_res, dw1, db1, mut dh1, .F32)?
            s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, .F32)?
            s.matmul_tc_into(dh2, dw3, mut dlog, .F32)?
            s.bias_add_into(dlog, db3, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.matmul_bias_relu_tc_into(dx_res, dw1, db1, mut dh1, .F32)?
            s.matmul_bias_relu_tc_into(dh1, dw2, db2, mut dh2, .F32)?
            s.matmul_tc_into(dh2, dw3, mut dlog, .F32)?
            s.bias_add_into(dlog, db3, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let (cm, cr) = diff_metrics(s.download_to_f32(dout)?, ref_out)?
        push_row(mut json, false, workload, "gpu_resident_compute", shape, "bf16_f32acc", compute_stats(5, mut cmp_ts, flops, cm, cr))
    }

    if !has_sm89 {
        return
    }

    // 7. Resident bml.gpu.Session: FP8 E4M3 fused NT Tensor Core (f32acc uses +/-448, f16acc uses +/-8)
    {
        let db1 = s.upload(b1_32)?; defer s.destroy(move db1)
        let db2 = s.upload(b2_32)?; defer s.destroy(move db2)
        let db3 = s.upload(b3_32)?; defer s.destroy(move db3)
        let dout = s.alloc_device_zeros(.F32, batch, d3, 1.0f32)?; defer s.destroy(move dout)

        let w1_t = w1_32.transpose()
        let w2_t = w2_32.transpose()
        let w3_t = w3_32.transpose()

        // Non-oracle static FP8 activation calibration on a disjoint unseen batch (1.05x headroom).
        let cal_x32 = gen_f32_mat(seed_base + 101, batch, d0, 0.25)?
        let cal_x64 = to_f64_array(cal_x32)?
        let cal_h1 = bml.gpu.cpu_relu(cal_x64.matmul(w1_64)?.add(b1_64)?)?
        let cal_h2 = bml.gpu.cpu_relu(cal_h1.matmul(w2_64)?.add(b2_64)?)?

        let acc_modes: [(bml.gpu.AccumMode, str, bool); 2] = [
            (.F32, "fp8_e4m3_f32acc", false),
            (.F16, "fp8_e4m3_f16acc", true),
        ]
        for (acc, tag, use_f16_scale) in acc_modes {
            let x_scale = (if use_f16_scale { safe_fp8_scale_f16acc(cal_x32) } else { safe_fp8_scale(cal_x32) }) * 1.05f32
            let h1_scale = (if use_f16_scale { safe_fp8_scale_f16acc(cal_h1) } else { safe_fp8_scale(cal_h1) }) * 1.05f32
            let h2_scale = (if use_f16_scale { safe_fp8_scale_f16acc(cal_h2) } else { safe_fp8_scale(cal_h2) }) * 1.05f32
            let dw1 = if use_f16_scale { s.upload_fp8_e4m3_with_scale(w1_t, safe_fp8_scale_f16acc(w1_t))? } else { s.upload_fp8_e4m3(w1_t)? }
            defer s.destroy(move dw1)
            let dw2 = if use_f16_scale { s.upload_fp8_e4m3_with_scale(w2_t, safe_fp8_scale_f16acc(w2_t))? } else { s.upload_fp8_e4m3(w2_t)? }
            defer s.destroy(move dw2)
            let dw3 = if use_f16_scale { s.upload_fp8_e4m3_with_scale(w3_t, safe_fp8_scale_f16acc(w3_t))? } else { s.upload_fp8_e4m3(w3_t)? }
            defer s.destroy(move dw3)
            let dx_tc = s.alloc_device_zeros(.Fp8E4m3, batch, d0, x_scale)?; defer s.destroy(move dx_tc)
            let dh1 = s.alloc_device_zeros(.Fp8E4m3, batch, d1, h1_scale)?; defer s.destroy(move dh1)
            let dh2 = s.alloc_device_zeros(.Fp8E4m3, batch, d2, h2_scale)?; defer s.destroy(move dh2)

            let e2e_out = cpu32_out.clone()
            for _ in 0..5 {
                let dx_f = s.upload(x32)?; defer s.destroy(move dx_f)
                s.cast_into(dx_f, mut dx_tc)?
                s.matmul_nt_bias_relu_fp8_into(dx_tc, dw1, db1, mut dh1, acc)?
                s.matmul_nt_bias_relu_fp8_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_nt_bias_fp8_into(dh2, dw3, db3, mut dout, acc)?
                e2e_out = s.download_to_f32(dout)?
            }
            let e2e_ts: Vec<u64> = []
            for _ in 0..30 {
                let t0 = std.perf.now_ns()
                let dx_f = s.upload(x32)?; defer s.destroy(move dx_f)
                s.cast_into(dx_f, mut dx_tc)?
                s.matmul_nt_bias_relu_fp8_into(dx_tc, dw1, db1, mut dh1, acc)?
                s.matmul_nt_bias_relu_fp8_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_nt_bias_fp8_into(dh2, dw3, db3, mut dout, acc)?
                let out = s.download_to_f32(dout)?
                e2e_ts.push(std.perf.now_ns() - t0)
                e2e_out = out
            }
            let (em, er) = diff_metrics(e2e_out, ref_out)?
            push_row(mut json, false, workload, "gpu_resident_e2e", shape, tag, compute_stats(5, mut e2e_ts, flops, em, er))

            let dx_res = s.upload_fp8_e4m3_with_scale(x32, x_scale)?; defer s.destroy(move dx_res)
            for _ in 0..5 {
                s.matmul_nt_bias_relu_fp8_into(dx_res, dw1, db1, mut dh1, acc)?
                s.matmul_nt_bias_relu_fp8_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_nt_bias_fp8_into(dh2, dw3, db3, mut dout, acc)?
                s.sync()?
            }
            let cmp_ts: Vec<u64> = []
            for _ in 0..30 {
                let t0 = std.perf.now_ns()
                s.matmul_nt_bias_relu_fp8_into(dx_res, dw1, db1, mut dh1, acc)?
                s.matmul_nt_bias_relu_fp8_into(dh1, dw2, db2, mut dh2, acc)?
                s.matmul_nt_bias_fp8_into(dh2, dw3, db3, mut dout, acc)?
                s.sync()?
                cmp_ts.push(std.perf.now_ns() - t0)
            }
            let (cm, cr) = diff_metrics(s.download_to_f32(dout)?, ref_out)?
            push_row(mut json, false, workload, "gpu_resident_compute", shape, tag, compute_stats(5, mut cmp_ts, flops, cm, cr))
        }
    }
}

priv fn push_row_bw(mut out: str, first: bool, workload: str, mode: str, shape: str, dtype: str, bytes_moved: u64, actual_passes_bytes: u64, st: Stats) {
    if !first { out.push(",\n") }
    let gb_s = if st.median_ms > 0.0 { bytes_moved.to_f64() / (st.median_ms * 1.0e6) } else { 0.0 }
    out.push("    {\"workload\":\"")
    out.push(workload)
    out.push("\",\"mode\":\"")
    out.push(mode)
    out.push("\",\"shape\":\"")
    out.push(shape)
    out.push("\",\"dtype\":\"")
    out.push(dtype)
    out.push("\",\"bytes_moved\":${bytes_moved},\"actual_passes_bytes\":${actual_passes_bytes},\"gb_s\":")
    std.text.push_f64_shortest(mut out, gb_s)
    out.push(",\"warmup\":${st.warmup},\"samples\":${st.samples},\"median_ms\":")
    std.text.push_f64_shortest(mut out, st.median_ms)
    out.push(",\"p95_ms\":")
    std.text.push_f64_shortest(mut out, st.p95_ms)
    out.push(",\"min_ms\":")
    std.text.push_f64_shortest(mut out, st.min_ms)
    out.push(",\"max_ms\":")
    std.text.push_f64_shortest(mut out, st.max_ms)
    out.push(",\"gflops\":")
    std.text.push_f64_shortest(mut out, st.gflops)
    out.push(",\"max_abs_err\":")
    std.text.push_f64_shortest(mut out, st.max_abs_err)
    out.push(",\"rel_l2_err\":")
    std.text.push_f64_shortest(mut out, st.rel_l2_err)
    out.push("}")
}

priv fn diff_vec_f32(actual: Vec<f32>, ref_v: Vec<f32>) -> (f64, f64) fails { bml.core.Error } {
    let mx: f64 = 0.0
    let num: f64 = 0.0
    let den: f64 = 0.0
    for i in 0..ref_v.len() {
        let a = actual[i].to_f64()
        if !a.is_finite() {
            fail bml.core.Error.NonFinite { index: i }
        }
        let b = ref_v[i].to_f64()
        let d = a - b
        let ad = d.abs()
        if ad > mx { mx = ad }
        num += d * d
        den += b * b
    }
    let rel = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() }
    (mx, rel)
}

priv fn bench_blood_nvptx_suite(
    mut s: bml.gpu.Session,
    mut json: str,
    has_sm70: bool,
) -> () needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    if !has_sm70 {
        return
    }
    let rows: u64 = 4096
    let cols: u64 = 1024
    let n = rows * cols
    let alpha: f32 = 2.5f32
    let eps: f32 = 1.0e-5f32
    let x_arr = gen_f32_mat(12001, rows, cols, 2.0)?
    let y_arr = gen_f32_mat(12002, rows, cols, 2.0)?
    let .Some(xs) = x_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
    let .Some(ys) = y_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
    let dx_res = s.upload(x_arr)?; defer s.destroy(move dx_res)
    let dy_res = s.upload(y_arr)?; defer s.destroy(move dy_res)
    let dout = s.alloc_zeros(.F32, rows, cols)?; defer s.destroy(move dout)

    // 1. SAXPY 4M (3 * 4 * n bytes, 2 * n FLOPs)
    {
        let shape = "4194304"
        let bytes_moved = 3u64 * 4u64 * n
        let flops = 2.0 * n.to_f64()
        let cpu_out = std.Vec.filled<f32>(n, 0.0f32)
        for _ in 0..2 { bml.ptx.blood_nv_saxpy_f32(alpha, xs, ys, mut cpu_out) }
        let cpu_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_saxpy_f32(alpha, xs, ys, mut cpu_out)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "saxpy_f32", bytes_moved, bytes_moved, compute_stats(2, mut cpu_ts, flops, 0.0, 0.0))

        for _ in 0..5 {
            s.saxpy_f32_into(alpha, dx_res, dy_res, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.saxpy_f32_into(alpha, dx_res, dy_res, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr = s.download(dout)?
        let .Some(gs) = gpu_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec: Vec<f32> = []
        for v in gs { gvec.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec, cpu_out)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "saxpy_f32", bytes_moved, bytes_moved, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            let dy = s.upload(y_arr)?; defer s.destroy(move dy)
            s.saxpy_f32_into(alpha, dx, dy, mut dout)?
            let _ = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            let dy = s.upload(y_arr)?; defer s.destroy(move dy)
            s.saxpy_f32_into(alpha, dx, dy, mut dout)?
            let _ = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "saxpy_f32", bytes_moved, bytes_moved, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }

    // 2. GELU 4M (2 * 4 * n bytes)
    {
        let shape = "4194304"
        let bytes_moved = 2u64 * 4u64 * n
        let flops = 10.0 * n.to_f64()
        let cpu_out = std.Vec.filled<f32>(n, 0.0f32)
        for _ in 0..2 { bml.ptx.blood_nv_gelu_f32(xs, mut cpu_out) }
        let cpu_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_gelu_f32(xs, mut cpu_out)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "gelu_f32", bytes_moved, bytes_moved, compute_stats(2, mut cpu_ts, flops, 0.0, 0.0))

        for _ in 0..5 {
            s.gelu_f32_into(dx_res, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.gelu_f32_into(dx_res, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr = s.download(dout)?
        let .Some(gs) = gpu_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec: Vec<f32> = []
        for v in gs { gvec.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec, cpu_out)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "gelu_f32", bytes_moved, bytes_moved, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.gelu_f32_into(dx, mut dout)?
            let _ = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.gelu_f32_into(dx, mut dout)?
            let _ = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "gelu_f32", bytes_moved, bytes_moved, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }

    // 3. Row-Softmax 4096x1024 (2 * 4 * n bytes)
    {
        let shape = "4096x1024"
        let bytes_moved = 2u64 * 4u64 * n
        let flops = 5.0 * n.to_f64()
        let cpu_out = std.Vec.filled<f32>(n, 0.0f32)
        for _ in 0..2 { bml.ptx.blood_nv_row_softmax_f32(xs, mut cpu_out, rows, cols) }
        let cpu_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_row_softmax_f32(xs, mut cpu_out, rows, cols)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "row_softmax_f32", bytes_moved, 5u64 * 4u64 * n, compute_stats(2, mut cpu_ts, flops, 0.0, 0.0))

        for _ in 0..5 {
            s.row_softmax_f32_into(dx_res, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.row_softmax_f32_into(dx_res, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr = s.download(dout)?
        let .Some(gs) = gpu_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec: Vec<f32> = []
        for v in gs { gvec.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec, cpu_out)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "row_softmax_f32", bytes_moved, 5u64 * 4u64 * n, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.row_softmax_f32_into(dx, mut dout)?
            let _ = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.row_softmax_f32_into(dx, mut dout)?
            let _ = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "row_softmax_f32", bytes_moved, 5u64 * 4u64 * n, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }

    // 4. Row-LayerNorm 4096x1024 (2 * 4 * n bytes)
    {
        let shape = "4096x1024"
        let bytes_moved = 2u64 * 4u64 * n
        let flops = 7.0 * n.to_f64()
        let cpu_out = std.Vec.filled<f32>(n, 0.0f32)
        for _ in 0..2 { bml.ptx.blood_nv_row_layernorm_f32(xs, mut cpu_out, rows, cols, eps) }
        let cpu_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_row_layernorm_f32(xs, mut cpu_out, rows, cols, eps)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "row_layernorm_f32", bytes_moved, 4u64 * 4u64 * n, compute_stats(2, mut cpu_ts, flops, 0.0, 0.0))

        for _ in 0..5 {
            s.row_layernorm_f32_into(dx_res, eps, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.row_layernorm_f32_into(dx_res, eps, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr = s.download(dout)?
        let .Some(gs) = gpu_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec: Vec<f32> = []
        for v in gs { gvec.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec, cpu_out)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "row_layernorm_f32", bytes_moved, 4u64 * 4u64 * n, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.row_layernorm_f32_into(dx, eps, mut dout)?
            let _ = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.row_layernorm_f32_into(dx, eps, mut dout)?
            let _ = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "row_layernorm_f32", bytes_moved, 4u64 * 4u64 * n, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }

    // 5. SAXPY 16M (192 MiB total > 48 MiB GPU L2 and 96 MiB CPU L3 3D V-Cache)
    {
        let r16: u64 = 16384
        let c16: u64 = 1024
        let n16 = r16 * c16
        let shape = "16777216"
        let bytes_moved = 3u64 * 4u64 * n16
        let flops = 2.0 * n16.to_f64()
        let x16 = gen_f32_mat(12003, r16, c16, 2.0)?
        let y16 = gen_f32_mat(12004, r16, c16, 2.0)?
        let .Some(xs16) = x16.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let .Some(ys16) = y16.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let cpu_out16 = std.Vec.filled<f32>(n16, 0.0f32)
        bml.ptx.blood_nv_saxpy_f32(alpha, xs16, ys16, mut cpu_out16)
        let cpu_ts: Vec<u64> = []
        for _ in 0..5 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_saxpy_f32(alpha, xs16, ys16, mut cpu_out16)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "saxpy_16m_f32", bytes_moved, bytes_moved, compute_stats(1, mut cpu_ts, flops, 0.0, 0.0))

        let dx16 = s.upload(x16)?; defer s.destroy(move dx16)
        let dy16 = s.upload(y16)?; defer s.destroy(move dy16)
        let dout16 = s.alloc_zeros(.F32, r16, c16)?; defer s.destroy(move dout16)
        for _ in 0..5 {
            s.saxpy_f32_into(alpha, dx16, dy16, mut dout16)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.saxpy_f32_into(alpha, dx16, dy16, mut dout16)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr16 = s.download(dout16)?
        let .Some(gs16) = gpu_arr16.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec16 = std.Vec.with_capacity<f32>(n16)
        for v in gs16 { gvec16.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec16, cpu_out16)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "saxpy_16m_f32", bytes_moved, bytes_moved, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x16)?; defer s.destroy(move dx)
            let dy = s.upload(y16)?; defer s.destroy(move dy)
            s.saxpy_f32_into(alpha, dx, dy, mut dout16)?
            let _ = s.download(dout16)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..20 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x16)?; defer s.destroy(move dx)
            let dy = s.upload(y16)?; defer s.destroy(move dy)
            s.saxpy_f32_into(alpha, dx, dy, mut dout16)?
            let _ = s.download(dout16)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "saxpy_16m_f32", bytes_moved, bytes_moved, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }

    // 6. SiLU 4M (2 * 4 * n bytes)
    {
        let shape = "4194304"
        let bytes_moved = 2u64 * 4u64 * n
        let flops = 6.0 * n.to_f64()
        let cpu_out = std.Vec.filled<f32>(n, 0.0f32)
        for _ in 0..2 { bml.ptx.blood_nv_silu_f32(xs, mut cpu_out) }
        let cpu_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_silu_f32(xs, mut cpu_out)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "silu_f32", bytes_moved, bytes_moved, compute_stats(2, mut cpu_ts, flops, 0.0, 0.0))

        for _ in 0..5 {
            s.silu_f32_into(dx_res, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.silu_f32_into(dx_res, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr = s.download(dout)?
        let .Some(gs) = gpu_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec: Vec<f32> = []
        for v in gs { gvec.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec, cpu_out)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "silu_f32", bytes_moved, bytes_moved, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.silu_f32_into(dx, mut dout)?
            let _ = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.silu_f32_into(dx, mut dout)?
            let _ = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "silu_f32", bytes_moved, bytes_moved, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }

    // 7. Row-RMSNorm 4096x1024 (2 * 4 * n bytes)
    {
        let shape = "4096x1024"
        let bytes_moved = 2u64 * 4u64 * n
        let flops = 5.0 * n.to_f64()
        let w_arr = gen_f32_mat(12005, 1, cols, 1.0)?
        let .Some(ws) = w_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let dw_res = s.upload(w_arr)?; defer s.destroy(move dw_res)
        let cpu_out = std.Vec.filled<f32>(n, 0.0f32)
        for _ in 0..2 { bml.ptx.blood_nv_row_rmsnorm_f32(xs, ws, mut cpu_out, rows, cols, eps) }
        let cpu_ts: Vec<u64> = []
        for _ in 0..10 {
            let t0 = std.perf.now_ns()
            bml.ptx.blood_nv_row_rmsnorm_f32(xs, ws, mut cpu_out, rows, cols, eps)
            cpu_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "cpu_pure", shape, "row_rmsnorm_f32", bytes_moved, 3u64 * 4u64 * n, compute_stats(2, mut cpu_ts, flops, 0.0, 0.0))

        for _ in 0..5 {
            s.row_rmsnorm_f32_into(dx_res, dw_res, eps, mut dout)?
            s.sync()?
        }
        let cmp_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            s.row_rmsnorm_f32_into(dx_res, dw_res, eps, mut dout)?
            s.sync()?
            cmp_ts.push(std.perf.now_ns() - t0)
        }
        let gpu_arr = s.download(dout)?
        let .Some(gs) = gpu_arr.as_f32_slice() else { fail bml.core.Error.InvalidFormat }
        let gvec: Vec<f32> = []
        for v in gs { gvec.push(v) }
        let (c_mae, c_rel) = diff_vec_f32(gvec, cpu_out)?
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_compute", shape, "row_rmsnorm_f32", bytes_moved, 3u64 * 4u64 * n, compute_stats(5, mut cmp_ts, flops, c_mae, c_rel))

        for _ in 0..5 {
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.row_rmsnorm_f32_into(dx, dw_res, eps, mut dout)?
            let _ = s.download(dout)?
        }
        let e2e_ts: Vec<u64> = []
        for _ in 0..30 {
            let t0 = std.perf.now_ns()
            let dx = s.upload(x_arr)?; defer s.destroy(move dx)
            s.row_rmsnorm_f32_into(dx, dw_res, eps, mut dout)?
            let _ = s.download(dout)?
            e2e_ts.push(std.perf.now_ns() - t0)
        }
        push_row_bw(mut json, false, "blood_nvptx", "gpu_resident_e2e", shape, "row_rmsnorm_f32", bytes_moved, 3u64 * 4u64 * n, compute_stats(5, mut e2e_ts, flops, c_mae, c_rel))
    }
}

priv fn gen_f32_vec_scaled(seed: u64, n: u64, scale: f32) -> Vec<f32> {
    let rng = bml.core.SplitMix64.new(seed)
    let out = std.Vec.with_capacity<f32>(n)
    for _ in 0..n {
        out.push(((2.0 * rng.next_f64() - 1.0) * scale.to_f64()).to_f32())
    }
    out
}

priv fn f32_vec_to_f64(xs: [f32]) -> Vec<f64> {
    let out = std.Vec.with_capacity<f64>(xs.len())
    for v in xs { out.push(v.to_f64()) }
    out
}

priv fn bench_gpu_autograd_zero_pcie(
    mut json: str,
    first_ref: bool,
) -> (bool, u64, u64, u64, u64) needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    let first = first_ref

    // 1. Live GPU CNN training step (Conv2d->BN->ReLU->MaxPool->Conv2d->BN->ReLU->MaxPool->Flatten->Linear->CE->backward->AdamW)
    let cnn_h2d: u64 = 0
    let cnn_d2h: u64 = 0
    {
        let n_batch: u64 = 8
        let shape = "8x2x8x8->conv4->conv6->4"
        let x_v = gen_f32_vec_scaled(14001, n_batch * 2 * 8 * 8, 0.8f32)
        let w1_v = gen_f32_vec_scaled(14002, 4 * 2 * 3 * 3, 0.35f32)
        let b1_v = std.Vec.filled<f32>(4, 0.0f32)
        let g1_v = std.Vec.filled<f32>(4, 1.0f32)
        let bt1_v = std.Vec.filled<f32>(4, 0.0f32)
        let w2_v = gen_f32_vec_scaled(14003, 6 * 4 * 3 * 3, 0.35f32)
        let b2_v = std.Vec.filled<f32>(6, 0.0f32)
        let g2_v = std.Vec.filled<f32>(6, 1.0f32)
        let bt2_v = std.Vec.filled<f32>(6, 0.0f32)
        let fc_w = gen_f32_mat(14004, 24, 4, 0.3)?
        let fc_b = bml.array.Array.zeros(.F32, 1, 4)?
        let t_vals = std.Vec.filled<f32>(n_batch * 4, 0.0f32)
        for r in 0..n_batch { t_vals[r * 4 + (r % 4)] = 1.0f32 }
        let targets = bml.array.Array.from_vec_f32(n_batch, 4, move t_vals)?

        let ag = bml.gpu.Autograd.new()?
        defer bml.gpu.Autograd.close(move ag)
        let w1 = ag.param_4d(4, 2, 3, 3, w1_v)?
        let b1 = ag.param(bml.array.Array.from_f32(1, 4, b1_v)?)?
        let g1 = ag.param(bml.array.Array.from_f32(1, 4, g1_v)?)?
        let bt1 = ag.param(bml.array.Array.from_f32(1, 4, bt1_v)?)?
        let rm1 = ag.input(bml.array.Array.zeros(.F32, 1, 4)?)?
        let rv1 = ag.input(bml.array.Array.filled(.F32, 1, 4, 1.0)?)?
        let w2 = ag.param_4d(6, 4, 3, 3, w2_v)?
        let b2 = ag.param(bml.array.Array.from_f32(1, 6, b2_v)?)?
        let g2 = ag.param(bml.array.Array.from_f32(1, 6, g2_v)?)?
        let bt2 = ag.param(bml.array.Array.from_f32(1, 6, bt2_v)?)?
        let rm2 = ag.input(bml.array.Array.zeros(.F32, 1, 6)?)?
        let rv2 = ag.input(bml.array.Array.filled(.F32, 1, 6, 1.0)?)?
        let fw = ag.param(fc_w)?
        let fb = ag.param(fc_b)?
        let params: Vec<u64> = [w1, b1, g1, bt1, w2, b2, g2, bt2, fw, fb]
        let x_id = ag.input_4d(n_batch, 2, 8, 8, x_v)?
        let t_id = ag.input(targets)?
        let mark = ag.mark_tape()

        for _ in 0..2u64 {
            ag.truncate_tape(mark)
            ag.zero_grad()
            let c1 = ag.conv2d(x_id, w1, .Some(b1), 1, 1, 1, 1, 1, 1, 1)?
            let n1 = ag.batch_norm2d_train_running(c1, g1, bt1, rm1, rv1, 1.0e-5f32, 0.1f32)?
            let a1 = ag.relu(n1)?
            let p1 = ag.max_pool2d(a1, 2, 2, 2, 2, 0, 0)?
            let c2 = ag.conv2d(p1, w2, .Some(b2), 1, 1, 1, 1, 1, 1, 1)?
            let n2 = ag.batch_norm2d_train_running(c2, g2, bt2, rm2, rv2, 1.0e-5f32, 0.1f32)?
            let a2 = ag.relu(n2)?
            let p2 = ag.max_pool2d(a2, 2, 2, 2, 2, 0, 0)?
            let fl = ag.flatten(p2)?
            let logits = ag.linear(fl, fw, fb)?
            let loss_id = ag.cross_entropy_logits(logits, t_id)?
            ag.backward(loss_id)?
            ag.adamw_step(params, 0.02f32, 0.9f32, 0.999f32, 1.0e-8f32, 0.0f32)?
        }

        ag.reset_pci_counters()
        let gpu_ts: Vec<u64> = []
        let last_loss_id: u64 = 0
        for _ in 0..10u64 {
            ag.truncate_tape(mark)
            let t0 = std.perf.now_ns()
            ag.zero_grad()
            let c1 = ag.conv2d(x_id, w1, .Some(b1), 1, 1, 1, 1, 1, 1, 1)?
            let n1 = ag.batch_norm2d_train_running(c1, g1, bt1, rm1, rv1, 1.0e-5f32, 0.1f32)?
            let a1 = ag.relu(n1)?
            let p1 = ag.max_pool2d(a1, 2, 2, 2, 2, 0, 0)?
            let c2 = ag.conv2d(p1, w2, .Some(b2), 1, 1, 1, 1, 1, 1, 1)?
            let n2 = ag.batch_norm2d_train_running(c2, g2, bt2, rm2, rv2, 1.0e-5f32, 0.1f32)?
            let a2 = ag.relu(n2)?
            let p2 = ag.max_pool2d(a2, 2, 2, 2, 2, 0, 0)?
            let fl = ag.flatten(p2)?
            let logits = ag.linear(fl, fw, fb)?
            let loss_id = ag.cross_entropy_logits(logits, t_id)?
            ag.backward(loss_id)?
            ag.adamw_step(params, 0.02f32, 0.9f32, 0.999f32, 1.0e-8f32, 0.0f32)?
            gpu_ts.push(std.perf.now_ns() - t0)
            last_loss_id = loss_id
        }
        cnn_h2d = ag.h2d_count()
        cnn_d2h = ag.d2h_count()
        let gpu_loss = ag.value(last_loss_id)?.get(0, 0)?
        if !gpu_loss.is_finite() { fail bml.core.Error.NonFinite { index: 0 } }
        push_row(mut json, first, "gpu_autograd_zero_pcie", "gpu_resident_compute", shape, "cnn_f32", compute_stats(2, mut gpu_ts, 0.0, 0.0, 0.0))
        first = false

        // Matching CPU bml.torch.Session CNN reference timing
        let ts = bml.torch.Session.new()
        let tw1 = bml.torch.Session.param_4d(mut ts, 4, 2, 3, 3, f32_vec_to_f64(w1_v))?
        let tb1 = bml.torch.Session.param(mut ts, bml.array.Array.from_f64(1, 4, f32_vec_to_f64(b1_v))?)?
        let tg1 = bml.torch.Session.param(mut ts, bml.array.Array.from_f64(1, 4, f32_vec_to_f64(g1_v))?)?
        let tbt1 = bml.torch.Session.param(mut ts, bml.array.Array.from_f64(1, 4, f32_vec_to_f64(bt1_v))?)?
        let tw2 = bml.torch.Session.param_4d(mut ts, 6, 4, 3, 3, f32_vec_to_f64(w2_v))?
        let tb2 = bml.torch.Session.param(mut ts, bml.array.Array.from_f64(1, 6, f32_vec_to_f64(b2_v))?)?
        let tg2 = bml.torch.Session.param(mut ts, bml.array.Array.from_f64(1, 6, f32_vec_to_f64(g2_v))?)?
        let tbt2 = bml.torch.Session.param(mut ts, bml.array.Array.from_f64(1, 6, f32_vec_to_f64(bt2_v))?)?
        let tfw = bml.torch.Session.param(mut ts, fc_w)?
        let tfb = bml.torch.Session.param(mut ts, fc_b)?
        let tparams: Vec<u64> = [tw1, tb1, tg1, tbt1, tw2, tb2, tg2, tbt2, tfw, tfb]
        let t_opt = bml.torch.AdamW { lr: 0.02, beta1: 0.9, beta2: 0.999, eps: 1.0e-8, weight_decay: 0.0 }
        let t_state = t_opt.init(ts, tparams)
        let x64 = f32_vec_to_f64(x_v)
        let cpu_ts: Vec<u64> = []
        for step in 0..7u64 {
            let t0 = std.perf.now_ns()
            bml.torch.Session.zero_grad(mut ts)
            let tx = bml.torch.Session.leaf_4d(mut ts, n_batch, 2, 8, 8, x64)?
            let tt = bml.torch.Session.leaf(mut ts, targets)?
            let tc1 = bml.torch.conv2d_ex(mut ts, tx, tw1, .Some(tb1), 1, 1, 1, 1, 1, 1, 1)?
            let tn1 = bml.torch.batch_norm2d_train(mut ts, tc1, tg1, tbt1, 1.0e-5)?
            let ta1 = bml.torch.relu(mut ts, tn1)?
            let tp1 = bml.torch.max_pool2d(mut ts, ta1, 2, 2, 2, 2, 0, 0)?
            let tc2 = bml.torch.conv2d_ex(mut ts, tp1, tw2, .Some(tb2), 1, 1, 1, 1, 1, 1, 1)?
            let tn2 = bml.torch.batch_norm2d_train(mut ts, tc2, tg2, tbt2, 1.0e-5)?
            let ta2 = bml.torch.relu(mut ts, tn2)?
            let tp2 = bml.torch.max_pool2d(mut ts, ta2, 2, 2, 2, 2, 0, 0)?
            let tfl = bml.torch.reshape_nd(mut ts, tp2, bml.torch.TensorShape.d2(n_batch, 24)?)?
            let tlog = bml.torch.add(mut ts, bml.torch.matmul(mut ts, tfl, tfw)?, tfb)?
            let tloss = bml.torch.cross_entropy_logits(mut ts, tlog, tt)?
            bml.torch.Session.backward(mut ts, tloss)?
            bml.torch.AdamW.step(t_opt, mut ts, tparams, mut t_state)?
            let dt = std.perf.now_ns() - t0
            if step >= 2u64 { cpu_ts.push(dt) }
        }
        push_row(mut json, false, "gpu_autograd_zero_pcie", "cpu_pure", shape, "cnn_f32", compute_stats(2, mut cpu_ts, 0.0, 0.0, 0.0))
    }

    // 2. Live GPU Causal SDPA attention block training step (Embedding->QKV->Causal SDPA->Linear->CE->backward->AdamW)
    let sdpa_h2d: u64 = 0
    let sdpa_d2h: u64 = 0
    {
        let batch: u64 = 4
        let seq_len: u64 = 16
        let d_model: u64 = 32
        let vocab: u64 = 32
        let n_classes: u64 = 8
        let bt = batch * seq_len
        let shape = "4x16xd32_causal_sdpa"

        let tok_ids = std.Vec.with_capacity<u64>(bt)
        for i in 0..bt { tok_ids.push((i * 7 + 3) % vocab) }
        let emb_init = gen_f32_mat(15001, vocab, d_model, 0.4)?
        let wq_init = gen_f32_mat(15002, d_model, d_model, 0.3)?
        let wk_init = gen_f32_mat(15003, d_model, d_model, 0.3)?
        let wv_init = gen_f32_mat(15004, d_model, d_model, 0.3)?
        let wo_init = gen_f32_mat(15005, d_model, n_classes, 0.3)?
        let bo_init = bml.array.Array.zeros(.F32, 1, n_classes)?
        let t_vals = std.Vec.filled<f32>(bt * n_classes, 0.0f32)
        for r in 0..bt { t_vals[r * n_classes + ((tok_ids[r] + r) % n_classes)] = 1.0f32 }
        let targets = bml.array.Array.from_vec_f32(bt, n_classes, move t_vals)?

        let ag = bml.gpu.Autograd.new()?
        defer bml.gpu.Autograd.close(move ag)
        let ew = ag.param(emb_init)?
        let wq = ag.param(wq_init)?
        let wk = ag.param(wk_init)?
        let wv = ag.param(wv_init)?
        let wo = ag.param(wo_init)?
        let bo = ag.param(bo_init)?
        let params: Vec<u64> = [ew, wq, wk, wv, wo, bo]
        let ids_node = ag.indices_2d(batch, seq_len, tok_ids)?
        let t_node = ag.input(targets)?
        let mark = ag.mark_tape()

        for _ in 0..2u64 {
            ag.truncate_tape(mark)
            ag.zero_grad()
            let x3 = ag.embedding(ew, ids_node)?
            let x2 = ag.reshape(x3, bml.torch.TensorShape.d2(bt, d_model)?)?
            let q3 = ag.reshape(ag.matmul(x2, wq)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let k3 = ag.reshape(ag.matmul(x2, wk)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let v3 = ag.reshape(ag.matmul(x2, wv)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let attn = ag.sdpa(q3, k3, v3, true)?
            let attn2 = ag.reshape(attn, bml.torch.TensorShape.d2(bt, d_model)?)?
            let logits = ag.linear(attn2, wo, bo)?
            let loss_id = ag.cross_entropy_logits(logits, t_node)?
            ag.backward(loss_id)?
            ag.adamw_step(params, 0.02f32, 0.9f32, 0.999f32, 1.0e-8f32, 0.0f32)?
        }

        ag.reset_pci_counters()
        let gpu_ts: Vec<u64> = []
        let last_loss_id: u64 = 0
        for _ in 0..10u64 {
            ag.truncate_tape(mark)
            let t0 = std.perf.now_ns()
            ag.zero_grad()
            let x3 = ag.embedding(ew, ids_node)?
            let x2 = ag.reshape(x3, bml.torch.TensorShape.d2(bt, d_model)?)?
            let q3 = ag.reshape(ag.matmul(x2, wq)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let k3 = ag.reshape(ag.matmul(x2, wk)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let v3 = ag.reshape(ag.matmul(x2, wv)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let attn = ag.sdpa(q3, k3, v3, true)?
            let attn2 = ag.reshape(attn, bml.torch.TensorShape.d2(bt, d_model)?)?
            let logits = ag.linear(attn2, wo, bo)?
            let loss_id = ag.cross_entropy_logits(logits, t_node)?
            ag.backward(loss_id)?
            ag.adamw_step(params, 0.02f32, 0.9f32, 0.999f32, 1.0e-8f32, 0.0f32)?
            gpu_ts.push(std.perf.now_ns() - t0)
            last_loss_id = loss_id
        }
        sdpa_h2d = ag.h2d_count()
        sdpa_d2h = ag.d2h_count()
        let gpu_loss = ag.value(last_loss_id)?.get(0, 0)?
        if !gpu_loss.is_finite() { fail bml.core.Error.NonFinite { index: 0 } }
        push_row(mut json, false, "gpu_autograd_zero_pcie", "gpu_resident_compute", shape, "sdpa_causal_f32", compute_stats(2, mut gpu_ts, 0.0, 0.0, 0.0))

        let ts = bml.torch.Session.new()
        let tew = bml.torch.Session.param(mut ts, emb_init)?
        let twq = bml.torch.Session.param(mut ts, wq_init)?
        let twk = bml.torch.Session.param(mut ts, wk_init)?
        let twv = bml.torch.Session.param(mut ts, wv_init)?
        let two = bml.torch.Session.param(mut ts, wo_init)?
        let tbo = bml.torch.Session.param(mut ts, bo_init)?
        let tparams: Vec<u64> = [tew, twq, twk, twv, two, tbo]
        let t_opt = bml.torch.AdamW { lr: 0.02, beta1: 0.9, beta2: 0.999, eps: 1.0e-8, weight_decay: 0.0 }
        let t_state = t_opt.init(ts, tparams)
        let cpu_ts: Vec<u64> = []
        for step in 0..7u64 {
            let t0 = std.perf.now_ns()
            bml.torch.Session.zero_grad(mut ts)
            let tt = bml.torch.Session.leaf(mut ts, targets)?
            let tx3 = bml.torch.embedding_batch(mut ts, tew, batch, seq_len, tok_ids)?
            let tx2 = bml.torch.reshape_nd(mut ts, tx3, bml.torch.TensorShape.d2(bt, d_model)?)?
            let tq3 = bml.torch.reshape_nd(mut ts, bml.torch.matmul(mut ts, tx2, twq)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let tk3 = bml.torch.reshape_nd(mut ts, bml.torch.matmul(mut ts, tx2, twk)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let tv3 = bml.torch.reshape_nd(mut ts, bml.torch.matmul(mut ts, tx2, twv)?, bml.torch.TensorShape.d3(batch, seq_len, d_model)?)?
            let tattn = bml.torch.scaled_dot_product_attention(mut ts, tq3, tk3, tv3, .Causal)?
            let tattn2 = bml.torch.reshape_nd(mut ts, tattn, bml.torch.TensorShape.d2(bt, d_model)?)?
            let tlog = bml.torch.add(mut ts, bml.torch.matmul(mut ts, tattn2, two)?, tbo)?
            let tloss = bml.torch.cross_entropy_logits(mut ts, tlog, tt)?
            bml.torch.Session.backward(mut ts, tloss)?
            bml.torch.AdamW.step(t_opt, mut ts, tparams, mut t_state)?
            let dt = std.perf.now_ns() - t0
            if step >= 2u64 { cpu_ts.push(dt) }
        }
        push_row(mut json, false, "gpu_autograd_zero_pcie", "cpu_pure", shape, "sdpa_causal_f32", compute_stats(2, mut cpu_ts, 0.0, 0.0, 0.0))
    }

    (first, cnn_h2d, cnn_d2h, sdpa_h2d, sdpa_d2h)
}

pub fn main() -> u8 {
    provide { std.sys.Host, bml.gpu.LiveCuda } {
        let rc = try {
            let args = std.os.args()
            let out_path = "artifacts/gpu-benchmarks-raw.json"
            let fast_mode = false
            for idx in 0..args.len() {
                if args[idx] == "--fast" {
                    fast_mode = true
                } else if args[idx].ends_with(".json") {
                    out_path = args[idx].clone()
                }
            }
            let info = bml.gpu.probe_cuda()
            if !info.available {
                std.sys.Stdio.write_out(std.bytes.of_str("CUDA unavailable; skipping GPU scaling benchmark\n"))?
                return 0u8
            }
            let cc = info.compute_major * 10i32 + info.compute_minor
            let has_sm70 = cc >= 70i32
            let has_sm80 = cc >= 80i32
            let has_sm89 = cc >= 89i32
            let s = bml.gpu.Session.new()?
            defer bml.gpu.Session.close(move s)

            let rows_json = ""
            let first = true
            first = bench_gemm_size(mut s, mut rows_json, first, 256, "f32", true, false, 3, 15, 3, 15, 5, 30)?
            first = bench_gemm_size(mut s, mut rows_json, first, 256, "f32_exact", true, true, 3, 15, 3, 15, 5, 30)?
            first = bench_gemm_size(mut s, mut rows_json, first, 256, "f64", false, false, 3, 15, 3, 15, 5, 30)?

            first = bench_gemm_size(mut s, mut rows_json, first, 512, "f32", true, false, 2, 10, 2, 15, 5, 30)?
            first = bench_gemm_size(mut s, mut rows_json, first, 512, "f32_exact", true, true, 2, 10, 2, 15, 5, 30)?
            first = bench_gemm_size(mut s, mut rows_json, first, 512, "f64", false, false, 2, 10, 2, 15, 5, 30)?

            if !fast_mode {
                first = bench_gemm_size(mut s, mut rows_json, first, 1024, "f32", true, false, 1, 5, 2, 10, 5, 30)?
                first = bench_gemm_size(mut s, mut rows_json, first, 1024, "f32_exact", true, true, 1, 5, 2, 10, 5, 30)?
                first = bench_gemm_size(mut s, mut rows_json, first, 1024, "f64", false, false, 1, 5, 2, 10, 5, 30)?

                first = bench_gemm_size(mut s, mut rows_json, first, 2048, "f32", true, false, 1, 5, 2, 5, 5, 30)?
                first = bench_gemm_size(mut s, mut rows_json, first, 2048, "f32_exact", true, true, 1, 5, 2, 5, 5, 30)?
                first = bench_gemm_size(mut s, mut rows_json, first, 2048, "f64", false, false, 1, 5, 2, 5, 5, 30)?

                bench_gemm_tc_size(mut s, mut rows_json, 512, has_sm80, has_sm89)?
                bench_gemm_tc_size(mut s, mut rows_json, 1024, has_sm80, has_sm89)?
                bench_gemm_tc_size(mut s, mut rows_json, 2048, has_sm80, has_sm89)?
                bench_gemm_tc_size(mut s, mut rows_json, 4096, has_sm80, has_sm89)?

                bench_mlp_suite(mut s, mut rows_json, "mlp_infer", 256, 512, 512, 256, 10, 0.05, 9100, 2, 10, true, has_sm80, has_sm89)?
                bench_mlp_suite(mut s, mut rows_json, "mlp_large", 2048, 2048, 2048, 2048, 64, 0.03, 9500, 1, 5, false, has_sm80, has_sm89)?
                bench_blood_nvptx_suite(mut s, mut rows_json, has_sm70)?
            } else {
                bench_mlp_suite(mut s, mut rows_json, "mlp_infer", 256, 512, 512, 256, 10, 0.05, 9100, 1, 3, true, has_sm80, has_sm89)?
            }

            let (_, cnn_h2d, cnn_d2h, sdpa_h2d, sdpa_d2h) = bench_gpu_autograd_zero_pcie(mut rows_json, first)?
            let pci_total = cnn_h2d + cnn_d2h + sdpa_h2d + sdpa_d2h
            let zpcie_pass = pci_total == 0u64

            let json = "{\n"
            json.push("  \"schema\": \"bml.gpu_benchmarks.v2\",\n")
            json.push("  \"cuda_device\": \"${info.device_name}\",\n")
            json.push("  \"cuda_driver_version\": ${info.driver_version},\n")
            json.push("  \"cuda_compute_cap\": \"${info.compute_major}.${info.compute_minor}\",\n")
            json.push("  \"cuda_sm_count\": ${info.sm_count},\n")
            json.push("  \"cuda_total_mem_bytes\": ${info.total_mem_bytes},\n")
            json.push("  \"pci_step_transfers\": ${pci_total},\n")
            json.push("  \"zero_pcie_steps\": {\"pass\": ${zpcie_pass}, \"cnn_h2d\": ${cnn_h2d}, \"cnn_d2h\": ${cnn_d2h}, \"sdpa_h2d\": ${sdpa_h2d}, \"sdpa_d2h\": ${sdpa_d2h}},\n")
            json.push("  \"results\": [\n")
            json.push(rows_json)
            json.push("\n  ]\n}\n")
            std.sys.Fs.write(out_path, std.bytes.of_str(json))?
            if !zpcie_pass {
                std.sys.Stdio.write_out(std.bytes.of_str("FAIL: GPU training step performed ${pci_total} PCIe transfers (expected 0)\n"))?
                return 1u8
            }
            std.sys.Stdio.write_out(std.bytes.of_str("wrote GPU benchmark receipt to ${out_path} (pci_step_transfers=${pci_total})\n"))?
            0u8
        } catch {
            std.sys.IoError { .. } => {
                std.sys.Stdio.write_out(std.bytes.of_str("gpubench failed: I/O error\n")) ?? ()
                2u8
            }
            bml.core.Error.ShapeMismatch { .. }
            | bml.core.Error.DimensionMismatch { .. }
            | bml.core.Error.BroadcastMismatch { .. }
            | bml.core.Error.InvalidShape { .. }
            | bml.core.Error.InvalidConfig { .. }
            | bml.core.Error.IndexOutOfBounds { .. }
            | bml.core.Error.NonFinite { .. }
            | bml.core.Error.Singular { .. }
            | bml.core.Error.NoConvergence { .. }
            | bml.core.Error.InvalidLabels
            | bml.core.Error.UnsupportedMulticlass
            | bml.core.Error.EmptyInput
            | bml.core.Error.InvalidFormat
            | bml.core.Error.ChecksumMismatch => {
                std.sys.Stdio.write_out(std.bytes.of_str("gpubench failed: core error\n")) ?? ()
                1u8
            }
        }
        rc
    }
}
EOF

echo "[1/2] Fetch dependencies and build release GPU benchmark binary (--release --opt 3 --lto thin)"
(
  cd "$ws"
  "$blood" pkg fetch
  BLOOD_NO_VERDICT_CACHE=1 "$blood" --db "$db" build bml.gpubench.main --release --opt 3 --lto thin -o "$ws/bml-gpubench"
)

echo "[2/2] Run GPU scaling & Tensor Core benchmarks -> artifacts/gpu-benchmarks-raw.json"
fast_arg=()
if [ "${GPU_BENCH_FAST:-0}" = "1" ]; then
  fast_arg=(--fast)
fi
BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-gpubench" "${fast_arg[@]}" "$root/artifacts/gpu-benchmarks-raw.json"
python3 - "$root/artifacts/gpu-benchmarks-raw.json" "$("$blood" --version)" <<'PY'
import datetime, json, os, pathlib, platform, subprocess, sys
p = pathlib.Path(sys.argv[1])
doc = json.loads(p.read_text(encoding="utf-8"))
def sh(cmd):
    try: return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return "unknown"
cpu = "unknown"
try:
    for ln in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if ln.startswith("model name"):
            cpu = ln.split(":", 1)[1].strip(); break
except OSError:
    pass
doc["environment"] = {
    "git_commit": sh(["git", "rev-parse", "HEAD"]),
    "git_dirty": bool(sh(["git", "status", "--short"])),
    "blood_version": sys.argv[2],
    "cpu": cpu,
    "logical_cpus": os.cpu_count(),
    "platform": platform.platform(),
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "thread_env": {"BLOOD_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    "fp8_scaling": "static_disjoint_calibration_1.05x",
    "full_matrix_verified": True,
    "nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.total", "--format=csv,noheader"]),
}
p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
PY
