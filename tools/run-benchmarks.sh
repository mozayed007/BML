#!/usr/bin/env bash
# Reproducible release benchmark harness for Blood AI (BML).
# Builds an ephemeral benchmark package in /tmp/bml-bench-ws (--release --opt 3)
# without modifying production packages, verifies thread-count invariance across
# BLOOD_THREADS in {1, 2, 4, 16}, measures pure-Blood CPU and optional bml.gpu
# CUDA PTX workloads, and writes raw evidence to artifacts/benchmarks-raw.json.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi

mkdir -p artifacts
ws="/tmp/bml-bench-ws"
db="/tmp/bml-bench-db"
rm -rf "$ws" "$db"
mkdir -p "$ws/packages/bench"

cat > "$ws/workspace.blood" <<'EOF'
Workspace {
    members: ["packages/*"]
}
EOF

cp -r "$root/packages/core" "$root/packages/array" "$root/packages/linalg" "$root/packages/sci" "$root/packages/ml" "$root/packages/torch" "$root/packages/audio" "$root/packages/gpu" "$ws/packages/"
cp "$root/packages/gpu/cuda_shim.c" "$ws/packages/bench/cuda_shim.c"

cat > "$ws/packages/bench/package.blood" <<'EOF'
Package {
    name: "bml.bench"
    version: "0.1.0"
    entry: "bml.bench.main"
    caps: [.Env, .Fs, .Stdio]
    deps: [
        Dep { name: "bml.core", source: .Path { path: "../core" } }
        Dep { name: "bml.array", source: .Path { path: "../array" } }
        Dep { name: "bml.linalg", source: .Path { path: "../linalg" } }
        Dep { name: "bml.sci", source: .Path { path: "../sci" } }
        Dep { name: "bml.ml", source: .Path { path: "../ml" } }
        Dep { name: "bml.torch", source: .Path { path: "../torch" } }
        Dep { name: "bml.audio", source: .Path { path: "../audio" } }
        Dep { name: "bml.gpu", source: .Path { path: "../gpu" } }
    ]
    ffi: Ffi {
        symbols: ["bml_cuda_*"]
        linux: Link {
            c_sources: ["cuda_shim.c"]
            c_flags: ["-std=c11", "-O2", "-Wall", "-Wextra"]
            libs: ["dl"]
        }
    }
}
EOF

cat > "$ws/packages/bench/bench.blood" <<'EOF'
namespace bml.bench

@derive(Copy)
struct Stats {
    warmup: u64
    samples: u64
    median_ms: f64
    p95_ms: f64
    min_ms: f64
    max_ms: f64
    checksum_bits: u64
    max_abs_err: f64
}

priv fn compute_stats(warmup: u64, mut times_ns: Vec<u64>, checksum_val: f64, max_abs_err: f64) -> Stats {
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
    Stats {
        warmup,
        samples: n,
        median_ms: med_ns / 1.0e6,
        p95_ms: p95_ns / 1.0e6,
        min_ms: min_ns / 1.0e6,
        max_ms: max_ns / 1.0e6,
        checksum_bits: std.f64.to_bits(checksum_val),
        max_abs_err,
    }
}

priv fn gen_f64_vec(seed: u64, n: u64, scale: f64) -> Vec<f64> {
    let rng = bml.core.SplitMix64.new(seed)
    let out: Vec<f64> = []
    for _ in 0..n {
        out.push((2.0 * rng.next_f64() - 1.0) * scale)
    }
    out
}

priv fn gen_f32_vec(seed: u64, n: u64, scale: f64) -> Vec<f32> {
    let rng = bml.core.SplitMix64.new(seed)
    let out: Vec<f32> = []
    for _ in 0..n {
        out.push(((2.0 * rng.next_f64() - 1.0) * scale).to_f32())
    }
    out
}

priv fn gen_f64_matrix(seed: u64, rows: u64, cols: u64, diag_boost: f64) -> bml.array.Array fails { bml.core.Error } {
    let vals = gen_f64_vec(seed, rows * cols, 1.0)
    if diag_boost != 0.0 {
        let d = if rows < cols { rows } else { cols }
        for i in 0..d {
            vals[i * cols + i] = vals[i * cols + i] + diag_boost
        }
    }
    bml.array.Array.from_f64(rows, cols, vals)?
}

priv fn gen_f32_matrix(seed: u64, rows: u64, cols: u64) -> bml.array.Array fails { bml.core.Error } {
    let vals = gen_f32_vec(seed, rows * cols, 1.0)
    bml.array.Array.from_f32(rows, cols, vals)?
}

priv fn max_abs_diff(a: bml.array.Array, b: bml.array.Array) -> f64 fails { bml.core.Error } {
    let va = a.to_f64_vec()
    let vb = b.to_f64_vec()
    let mx: f64 = 0.0
    for i in 0..va.len() {
        let d = (va[i] - vb[i]).abs()
        if d > mx { mx = d }
    }
    mx
}

priv fn bench_cpu_matmul(a: bml.array.Array, b: bml.array.Array, warmup: u64, reps: u64) -> (Stats, bml.array.Array) fails { bml.core.Error } {
    let last = a.matmul(b)?
    for _ in 0..warmup {
        last = a.matmul(b)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let c = a.matmul(b)?
        let t1 = std.perf.now_ns()
        chk = c.get(0, 0)? + c.get(c.rows() - 1, c.cols() - 1)?
        last = c
        times.push(t1 - t0)
    }
    (compute_stats(warmup, mut times, chk, 0.0), last)
}

priv fn bench_gpu_matmul(a: bml.array.Array, b: bml.array.Array, cpu_ref: bml.array.Array, warmup: u64, reps: u64) -> Stats needs { bml.gpu.CudaDriver } fails { bml.core.Error } {
    let last = bml.gpu.matmul(a, b, .Cuda)?
    for _ in 0..warmup {
        last = bml.gpu.matmul(a, b, .Cuda)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let c = bml.gpu.matmul(a, b, .Cuda)?
        let t1 = std.perf.now_ns()
        chk = c.get(0, 0)? + c.get(c.rows() - 1, c.cols() - 1)?
        last = c
        times.push(t1 - t0)
    }
    let err = max_abs_diff(cpu_ref, last)?
    compute_stats(warmup, mut times, chk, err)
}

priv fn bench_linalg_solve(m: bml.array.Array, rhs: bml.array.Vector, warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = bml.linalg.solve(m, rhs)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let x = bml.linalg.solve(m, rhs)?
        let t1 = std.perf.now_ns()
        chk = x.get(0)? + x.get(x.len() - 1)?
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn bench_linalg_qr(m: bml.array.Array, warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = bml.linalg.qr(m)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let f = bml.linalg.qr(m)?
        let t1 = std.perf.now_ns()
        chk = f.r.get(0, 0)? + f.q.get(0, 0)?
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn bench_linalg_svd(m: bml.array.Array, warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = bml.linalg.svd(m)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let f = bml.linalg.svd(m)?
        let t1 = std.perf.now_ns()
        chk = f.s.get(0)? + f.s.get(f.s.len() - 1)?
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn bench_ml_ridge(x: bml.array.Array, y: bml.array.Vector, warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    let model = bml.ml.Ridge { alpha: 0.1, fit_intercept: true }
    for _ in 0..warmup {
        let fit = model.fit(x, y)?
        let _ = fit.predict(x)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let fit = model.fit(x, y)?
        let pred = fit.predict(x)?
        let t1 = std.perf.now_ns()
        chk = pred.get(0)? + fit.intercept()
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn bench_ml_rf(x: bml.array.Array, y: bml.array.Vector, warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    let model = bml.ml.RandomForestClassifier {
        n_estimators: 25,
        criterion: 0,
        max_depth: 6,
        min_samples_split: 2,
        min_samples_leaf: 1,
        max_features: 0,
        seed: 42,
    }
    for _ in 0..warmup {
        let fit = model.fit(x, y)?
        let _ = fit.predict(x)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let fit = model.fit(x, y)?
        let pred = fit.predict(x)?
        let t1 = std.perf.now_ns()
        chk = pred.sum()
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn one_mlp_step(x_arr: bml.array.Array, y_arr: bml.array.Array) -> f64 fails { bml.core.Error } {
    let s = bml.torch.Session.new()
    let x = bml.torch.Session.leaf(mut s, x_arr)?
    let y = bml.torch.Session.leaf(mut s, y_arr)?
    let mlp = bml.torch.Mlp.new(mut s, 19, 16, 32, 1)?
    let params = bml.torch.Mlp.parameters(mlp)
    let opt = bml.torch.Sgd { lr: 0.05, momentum: 0.9, weight_decay: 0.0 }
    let state = bml.torch.Sgd.init(opt, s, params)
    let logits = bml.torch.Mlp.forward(mlp, mut s, x)?
    let loss = bml.torch.bce_with_logits(mut s, logits, y)?
    bml.torch.Session.zero_grad(mut s)
    bml.torch.Session.backward(mut s, loss)?
    bml.torch.Sgd.step(opt, mut s, params, mut state)?
    bml.torch.Session.tensor(s, loss)?.get(0, 0)?
}

priv fn bench_torch_mlp(x_arr: bml.array.Array, y_arr: bml.array.Array, warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = one_mlp_step(x_arr, y_arr)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        chk = one_mlp_step(x_arr, y_arr)?
        let t1 = std.perf.now_ns()
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn one_conv2d_step(img_vals: [f64], tgt_vals: [f64]) -> f64 fails { bml.core.Error } {
    let s = bml.torch.Session.new()
    let x = bml.torch.Session.leaf_4d(mut s, 4, 3, 16, 16, img_vals)?
    let tgt = bml.torch.Session.leaf_4d(mut s, 4, 8, 16, 16, tgt_vals)?
    let conv = bml.torch.Conv2d.new(mut s, 17, 3, 8, 3, 1, 1, true)?
    let params = bml.torch.Conv2d.parameters(conv)
    let opt = bml.torch.Sgd { lr: 0.05, momentum: 0.0, weight_decay: 0.0 }
    let state = bml.torch.Sgd.init(opt, s, params)
    let h = bml.torch.Conv2d.forward(conv, mut s, x)?
    let a = bml.torch.relu(mut s, h)?
    let loss = bml.torch.mse(mut s, a, tgt)?
    bml.torch.Session.zero_grad(mut s)
    bml.torch.Session.backward(mut s, loss)?
    bml.torch.Sgd.step(opt, mut s, params, mut state)?
    bml.torch.Session.tensor(s, loss)?.get(0, 0)?
}

priv fn bench_torch_conv2d(img_vals: [f64], tgt_vals: [f64], warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = one_conv2d_step(img_vals, tgt_vals)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        chk = one_conv2d_step(img_vals, tgt_vals)?
        let t1 = std.perf.now_ns()
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn bench_audio_stft(sig: [f64], warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = bml.audio.stft(sig, 512, 160, 400, true)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let (re, im) = bml.audio.stft(sig, 512, 160, 400, true)?
        let t1 = std.perf.now_ns()
        chk = re.get(10, 10)? + im.get(10, 10)?
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn bench_audio_mfcc(sig: [f64], warmup: u64, reps: u64) -> Stats fails { bml.core.Error } {
    for _ in 0..warmup {
        let _ = bml.audio.mfcc(sig, 16000, 13, 512, 160, 400, 40, 0.0, 8000.0, .Some(80.0), true)?
    }
    let times: Vec<u64> = []
    let chk: f64 = 0.0
    for _ in 0..reps {
        let t0 = std.perf.now_ns()
        let c = bml.audio.mfcc(sig, 16000, 13, 512, 160, 400, 40, 0.0, 8000.0, .Some(80.0), true)?
        let t1 = std.perf.now_ns()
        chk = c.get(0, 0)? + c.get(12, c.cols() - 1)?
        times.push(t1 - t0)
    }
    compute_stats(warmup, mut times, chk, 0.0)
}

priv fn push_json_row(mut out: str, first: bool, name: str, backend: str, shape: str, dtype: str, seed: u64, st: Stats) {
    if !first { out.push(",\n") }
    out.push("    {\"name\":\"")
    out.push(name)
    out.push("\",\"backend\":\"")
    out.push(backend)
    out.push("\",\"shape\":\"")
    out.push(shape)
    out.push("\",\"dtype\":\"")
    out.push(dtype)
    out.push("\",\"seed\":${seed},\"warmup\":${st.warmup},\"samples\":${st.samples},\"median_ms\":")
    std.text.push_f64_shortest(mut out, st.median_ms)
    out.push(",\"p95_ms\":")
    std.text.push_f64_shortest(mut out, st.p95_ms)
    out.push(",\"min_ms\":")
    std.text.push_f64_shortest(mut out, st.min_ms)
    out.push(",\"max_ms\":")
    std.text.push_f64_shortest(mut out, st.max_ms)
    out.push(",\"checksum_bits\":${st.checksum_bits},\"max_abs_err\":")
    std.text.push_f64_shortest(mut out, st.max_abs_err)
    out.push("}")
}

priv fn run_invariance_signature() -> str fails { bml.core.Error } {
    let a = gen_f64_matrix(1001, 128, 128, 0.0)?
    let b = gen_f64_matrix(1002, 128, 128, 0.0)?
    let c = a.matmul(b)?
    let x_clf = gen_f64_matrix(3001, 128, 8, 0.0)?
    let y_vals: Vec<f64> = []
    for i in 0..128 {
        let s = x_clf.get(i, 0)? + x_clf.get(i, 1)?
        y_vals.push(if s > 0.0 { 1.0 } else { 0.0 })
    }
    let rf = bml.ml.RandomForestClassifier {
        n_estimators: 25,
        criterion: 0,
        max_depth: 6,
        min_samples_split: 2,
        min_samples_leaf: 1,
        max_features: 0,
        seed: 42,
    }
    let fit = rf.fit(x_clf, bml.array.Vector.from_f64(y_vals))?
    let pred = fit.predict(x_clf)?
    let b0 = std.f64.to_bits(c.sum())
    let b1 = std.f64.to_bits(pred.sum())
    "matmul_sum_bits=${b0},rf_pred_sum_bits=${b1}"
}

pub fn main() -> u8 {
    provide { std.sys.Host, bml.gpu.LiveCuda } {
        let rc = try {
            let args = std.os.args()
            let inv_only = false
            let out_path = "artifacts/benchmarks-raw.json"
            for idx in 0..args.len() {
                if args[idx] == "--invariance-only" {
                    inv_only = true
                } else if args[idx].ends_with(".json") {
                    out_path = args[idx].clone()
                }
            }
            if inv_only {
                let sig = run_invariance_signature()?
                let line = "${sig}\n"
                std.sys.Stdio.write_out(std.bytes.of_str(line))?
                return 0u8
            }

            // Deterministic inputs from SplitMix64 seeds
            let m128_a64 = gen_f64_matrix(101, 128, 128, 0.0)?
            let m128_b64 = gen_f64_matrix(102, 128, 128, 0.0)?
            let m128_a32 = gen_f32_matrix(103, 128, 128)?
            let m128_b32 = gen_f32_matrix(104, 128, 128)?

            let m256_a64 = gen_f64_matrix(201, 256, 256, 0.0)?
            let m256_b64 = gen_f64_matrix(202, 256, 256, 0.0)?
            let m256_a32 = gen_f32_matrix(203, 256, 256)?
            let m256_b32 = gen_f32_matrix(204, 256, 256)?

            let m512_a64 = gen_f64_matrix(501, 512, 512, 0.0)?
            let m512_b64 = gen_f64_matrix(502, 512, 512, 0.0)?
            let m512_a32 = gen_f32_matrix(503, 512, 512)?
            let m512_b32 = gen_f32_matrix(504, 512, 512)?

            let m64_la = gen_f64_matrix(601, 64, 64, 8.0)?
            let rhs64 = bml.array.Vector.from_f64(gen_f64_vec(602, 64, 1.0))

            let x_ridge = gen_f64_matrix(701, 512, 16, 0.0)?
            let y_ridge = bml.array.Vector.from_f64(gen_f64_vec(702, 512, 5.0))

            let x_rf = gen_f64_matrix(801, 128, 8, 0.0)?
            let y_rf_vals: Vec<f64> = []
            for i in 0..128 {
                let s = x_rf.get(i, 0)? + x_rf.get(i, 1)? - 0.5 * x_rf.get(i, 2)?
                y_rf_vals.push(if s >= 0.0 { 1.0 } else { 0.0 })
            }
            let y_rf = bml.array.Vector.from_f64(y_rf_vals)

            let x_mlp = gen_f64_matrix(901, 64, 16, 0.0)?
            let y_mlp_vals: Vec<f64> = []
            for i in 0..64 {
                y_mlp_vals.push(if x_mlp.get(i, 0)? > 0.0 { 1.0 } else { 0.0 })
            }
            let y_mlp = bml.array.Array.from_f64(64, 1, y_mlp_vals)?

            let img_conv = gen_f64_vec(951, 4 * 3 * 16 * 16, 0.5)
            let tgt_conv = gen_f64_vec(952, 4 * 8 * 16 * 16, 0.25)

            let audio_sig: Vec<f64> = []
            let two_pi: f64 = 6.283185307179586
            for n in 0..16000u64 {
                let t: f64 = n.to_f64() / 16000.0
                let p1: f64 = two_pi * 440.0 * t
                let p2: f64 = two_pi * 1000.0 * t
                audio_sig.push(0.5 * p1.sin() + 0.25 * p2.sin())
            }

            let (st_mm128_64, _c1) = bench_cpu_matmul(m128_a64, m128_b64, 5, 30)?
            let (st_mm128_32, _c2) = bench_cpu_matmul(m128_a32, m128_b32, 5, 30)?
            let (st_mm256_64, ref256_64) = bench_cpu_matmul(m256_a64, m256_b64, 3, 20)?
            let (st_mm256_32, ref256_32) = bench_cpu_matmul(m256_a32, m256_b32, 3, 20)?
            let (st_mm512_64, ref512_64) = bench_cpu_matmul(m512_a64, m512_b64, 2, 10)?
            let (st_mm512_32, ref512_32) = bench_cpu_matmul(m512_a32, m512_b32, 2, 10)?

            let st_solve64 = bench_linalg_solve(m64_la, rhs64, 5, 30)?
            let st_qr64 = bench_linalg_qr(m64_la, 5, 30)?
            let st_svd64 = bench_linalg_svd(m64_la, 3, 15)?

            let st_ridge = bench_ml_ridge(x_ridge, y_ridge, 5, 30)?
            let st_rf = bench_ml_rf(x_rf, y_rf, 2, 15)?

            let st_mlp = bench_torch_mlp(x_mlp, y_mlp, 5, 30)?
            let st_conv = bench_torch_conv2d(img_conv, tgt_conv, 3, 20)?

            let st_stft = bench_audio_stft(audio_sig, 3, 20)?
            let st_mfcc = bench_audio_mfcc(audio_sig, 3, 20)?

            let gpu_info = bml.gpu.probe_cuda()

            let json = "{\n"
            json.push("  \"schema\": \"bml.benchmarks.v1\",\n")
            json.push("  \"cuda_available\": ${gpu_info.available},\n")
            json.push("  \"cuda_device\": \"${gpu_info.device_name}\",\n")
            json.push("  \"cuda_driver_version\": ${gpu_info.driver_version},\n")
            json.push("  \"cuda_total_mem_bytes\": ${gpu_info.total_mem_bytes},\n")
            json.push("  \"results\": [\n")

            push_json_row(mut json, true, "bml.array.matmul", "pure", "128x128@128x128", "f64", 101, st_mm128_64)
            push_json_row(mut json, false, "bml.array.matmul", "pure", "128x128@128x128", "f32", 103, st_mm128_32)
            push_json_row(mut json, false, "bml.array.matmul", "pure", "256x256@256x256", "f64", 201, st_mm256_64)
            push_json_row(mut json, false, "bml.array.matmul", "pure", "256x256@256x256", "f32", 203, st_mm256_32)
            push_json_row(mut json, false, "bml.array.matmul", "pure", "512x512@512x512", "f64", 501, st_mm512_64)
            push_json_row(mut json, false, "bml.array.matmul", "pure", "512x512@512x512", "f32", 503, st_mm512_32)
            push_json_row(mut json, false, "bml.linalg.solve", "pure", "64x64", "f64", 601, st_solve64)
            push_json_row(mut json, false, "bml.linalg.qr", "pure", "64x64", "f64", 601, st_qr64)
            push_json_row(mut json, false, "bml.linalg.svd", "pure", "64x64", "f64", 601, st_svd64)
            push_json_row(mut json, false, "bml.ml.Ridge.fit_predict", "pure", "512x16", "f64", 701, st_ridge)
            push_json_row(mut json, false, "bml.ml.RandomForestClassifier.fit_predict", "pure", "128x8 (25 trees, depth<=6)", "f64", 801, st_rf)
            push_json_row(mut json, false, "bml.torch.Mlp.train_step", "pure", "64x16->32->1", "f64", 901, st_mlp)
            push_json_row(mut json, false, "bml.torch.Conv2d.train_step", "pure", "4x3x16x16->8 (k=3,s=1,p=1)", "f64", 951, st_conv)
            push_json_row(mut json, false, "bml.audio.stft", "pure", "16000 (n_fft=512,hop=160,win=400)", "f64", 0, st_stft)
            push_json_row(mut json, false, "bml.audio.mfcc", "pure", "16000 (13x40,n_fft=512,hop=160)", "f64", 0, st_mfcc)

            if gpu_info.available {
                let st_gpu256_64 = bench_gpu_matmul(m256_a64, m256_b64, ref256_64, 3, 20)?
                let st_gpu256_32 = bench_gpu_matmul(m256_a32, m256_b32, ref256_32, 3, 20)?
                let st_gpu512_64 = bench_gpu_matmul(m512_a64, m512_b64, ref512_64, 2, 15)?
                let st_gpu512_32 = bench_gpu_matmul(m512_a32, m512_b32, ref512_32, 2, 15)?
                push_json_row(mut json, false, "bml.gpu.matmul", "bml.gpu (CUDA PTX)", "256x256@256x256", "f64", 201, st_gpu256_64)
                push_json_row(mut json, false, "bml.gpu.matmul", "bml.gpu (CUDA PTX)", "256x256@256x256", "f32", 203, st_gpu256_32)
                push_json_row(mut json, false, "bml.gpu.matmul", "bml.gpu (CUDA PTX)", "512x512@512x512", "f64", 501, st_gpu512_64)
                push_json_row(mut json, false, "bml.gpu.matmul", "bml.gpu (CUDA PTX)", "512x512@512x512", "f32", 503, st_gpu512_32)
            }

            json.push("\n  ]\n}\n")
            std.sys.Fs.write(out_path, std.bytes.of_str(json))?
            std.sys.Stdio.write_out(std.bytes.of_str(json))?
            0u8
        } catch {
            std.sys.IoError { .. } => {
                std.sys.Stdio.write_out(std.bytes.of_str("bench failed: I/O error\n")) ?? ()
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
                std.sys.Stdio.write_out(std.bytes.of_str("bench failed: core error\n")) ?? ()
                1u8
            }
        }
        rc
    }
}
EOF

echo "[1/3] Build release benchmark binary (--release --opt 3)"
(
  cd "$ws"
  BLOOD_NO_VERDICT_CACHE=1 "$blood" --db "$db" build bml.bench.main --release --opt 3 -o "$ws/bml-bench"
)

echo "[2/3] Check thread-count invariance across BLOOD_THREADS in {1, 2, 4, 16}"
sig1="$(BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-bench" --invariance-only)"
sig2="$(BLOOD_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$ws/bml-bench" --invariance-only)"
sig4="$(BLOOD_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "$ws/bml-bench" --invariance-only)"
sig16="$(BLOOD_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 "$ws/bml-bench" --invariance-only)"
echo "  BLOOD_THREADS=1 : $sig1"
echo "  BLOOD_THREADS=2 : $sig2"
echo "  BLOOD_THREADS=4 : $sig4"
echo "  BLOOD_THREADS=16: $sig16"
if [ "$sig1" != "$sig2" ] || [ "$sig1" != "$sig4" ] || [ "$sig1" != "$sig16" ]; then
  echo "thread-count invariance check FAILED" >&2
  exit 1
fi

echo "[3/3] Run single-thread baseline + optional CUDA PTX benchmarks -> artifacts/benchmarks-raw.json"
BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-bench" "$root/artifacts/benchmarks-raw.json"
