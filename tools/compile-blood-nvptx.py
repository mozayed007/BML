#!/usr/bin/env python3
"""Zero-fork Blood-source to NVPTX64 compiler pipeline.

Uses stock, unforked `blood 0.0.29 --emit ir`, `opt-18`, and `llc-18` (stdlib only):
  1. Stages `packages/ptx` and a minimal driver calling the six
     freestanding `@overflow(wrap)` kernels in `packages/ptx/blood_kernels.blood`.
  2. Runs `blood build --emit ir` to export LLVM IR shards.
  3. Extracts the six Blood function definitions, rewrites `nv_*` placeholder calls
     to LLVM NVVM intrinsics (`tid.x`, `ctaid.x`, `ntid.x`, `nctaid.x`, `ex2.approx.f`,
     `sqrt.rn.f`), lowers `@__blood_trap*` calls to `@llvm.trap()`, wraps each body in
     a `ptx_kernel` entry point with `!nvvm.annotations`.
  4. Runs `opt-18 -O3` -> `llc-18 -mtriple=nvptx64-nvidia-cuda -mcpu=<arch> -O3`
     (default `--arch sm_70` so the emitted PTX runs on Volta/Turing/Ampere/Ada/Hopper).
  5. Verifies the generated PTX with `cuModuleLoadDataEx` and `cuFuncGetAttribute`
     on a live CUDA device when available, failing if any kernel spills local memory.
  6. Emits `packages/gpu/blood_nvptx_gen.blood` (`namespace bml.gpu`).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_KERNELS = ROOT / "packages" / "ptx" / "blood_kernels.blood"
OUT_BLOOD = ROOT / "packages" / "gpu" / "blood_nvptx_gen.blood"

WS = pathlib.Path("/tmp/bml-nvptx-compile-ws")
DB = pathlib.Path("/tmp/bml-nvptx-compile-db")

KERNEL_NAMES = [
    "blood_nv_saxpy_f32",
    "blood_nv_gelu_f32",
    "blood_nv_silu_f32",
    "blood_nv_row_softmax_f32",
    "blood_nv_row_layernorm_f32",
    "blood_nv_row_rmsnorm_f32",
]

INTRINSIC_MAP = {
    "nv_tid_x": (
        "i32",
        "",
        "  %v = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n  ret i32 %v\n",
        "alwaysinline nounwind readnone",
    ),
    "nv_ctaid_x": (
        "i32",
        "",
        "  %v = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()\n  ret i32 %v\n",
        "alwaysinline nounwind readnone",
    ),
    "nv_ntid_x": (
        "i32",
        "",
        "  %v = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()\n  ret i32 %v\n",
        "alwaysinline nounwind readnone",
    ),
    "nv_nctaid_x": (
        "i32",
        "",
        "  %v = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()\n  ret i32 %v\n",
        "alwaysinline nounwind readnone",
    ),
    "nv_warp_size": (
        "i32",
        "",
        "  ret i32 32\n",
        "alwaysinline nounwind readnone",
    ),
    "nv_shfl_down_f32": (
        "float",
        "float %val, i32 %delta",
        "  %v = call float @llvm.nvvm.shfl.sync.down.f32(i32 -1, float %val, i32 %delta, i32 31)\n"
        "  ret float %v\n",
        "alwaysinline nounwind convergent",
    ),
    "nv_shfl_idx_f32": (
        "float",
        "float %val, i32 %src",
        "  %v = call float @llvm.nvvm.shfl.sync.idx.f32(i32 -1, float %val, i32 %src, i32 31)\n"
        "  ret float %v\n",
        "alwaysinline nounwind convergent",
    ),
    "nv_exp_f32": (
        "float",
        "float %x",
        "  %scaled = fmul float %x, 0x3FF7154760000000\n"
        "  %v = call float @llvm.nvvm.ex2.approx.f(float %scaled)\n"
        "  ret float %v\n",
        "alwaysinline nounwind readnone",
    ),
    "nv_rsqrt_f32": (
        "float",
        "float %x",
        "  %sq = call float @llvm.nvvm.sqrt.rn.f(float %x)\n"
        "  %v = fdiv float 1.0, %sq\n"
        "  ret float %v\n",
        "alwaysinline nounwind readnone",
    ),
}


def find_tool(name: str, fallback: str = "") -> str:
    found = shutil.which(name)
    if found:
        return found
    if fallback and pathlib.Path(fallback).is_file():
        return fallback
    raise RuntimeError(f"required tool not found: {name}")


def run(cmd: list[str], cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if res.returncode != 0:
        sys.stderr.write(f"command failed ({res.returncode}): {' '.join(cmd)}\n")
        if res.stdout:
            sys.stderr.write(res.stdout + "\n")
        if res.stderr:
            sys.stderr.write(res.stderr + "\n")
        res.check_returncode()
    return res


def stage_and_emit_ir(blood: str) -> pathlib.Path:
    if WS.exists():
        shutil.rmtree(WS)
    if DB.exists():
        shutil.rmtree(DB)
    drv_dir = WS / "packages" / "nvptx_driver"
    drv_dir.mkdir(parents=True)
    # Minimal staging workspace: only `bml.ptx` (deps: []) and the driver. The root
    # workspace.blood/package.lock name members and official deps that are not staged
    # here, which `blood pkg` 0.0.29 rejects, so the stage gets its own manifest/lock.
    (WS / "workspace.blood").write_text('Workspace {\n    members: ["packages/*"]\n}\n', encoding="utf-8")
    shutil.copytree(ROOT / "packages" / "ptx", WS / "packages" / "ptx")

    (drv_dir / "package.blood").write_text(
        'Package {\n'
        '    name: "bml.nvptx_driver"\n'
        '    version: "0.1.0"\n'
        '    entry: "bml.nvptx_driver.main"\n'
        '    caps: []\n'
        '    deps: [\n'
        '        Dep { name: "bml.ptx", source: .Path { path: "../ptx" } }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (drv_dir / "driver.blood").write_text(
        "namespace bml.nvptx_driver\n"
        "pub fn main() -> u8 {\n"
        "    let x: Vec<f32> = [1.0f32, 2.0f32]\n"
        "    let y: Vec<f32> = [3.0f32, 4.0f32]\n"
        "    let out: Vec<f32> = [0.0f32, 0.0f32]\n"
        "    bml.ptx.blood_nv_saxpy_f32(2.0f32, x, y, mut out)\n"
        "    bml.ptx.blood_nv_gelu_f32(x, mut out)\n"
        "    bml.ptx.blood_nv_silu_f32(x, mut out)\n"
        "    bml.ptx.blood_nv_row_softmax_f32(x, mut out, 1u64, 2u64)\n"
        "    bml.ptx.blood_nv_row_layernorm_f32(x, mut out, 1u64, 2u64, 1.0e-5f32)\n"
        "    bml.ptx.blood_nv_row_rmsnorm_f32(x, y, mut out, 1u64, 2u64, 1.0e-5f32)\n"
        "    if out[0] > -100.0f32 { 0u8 } else { 1u8 }\n"
        "}\n",
        encoding="utf-8",
    )

    run([blood, "pkg", "lock"], cwd=WS)
    ir_dir = WS / "ir"
    res = run([blood, "--db", str(DB), "build", "bml.nvptx_driver.main", "--emit", "ir", "-o", str(ir_dir)], cwd=WS)
    print(res.stdout.strip())
    return ir_dir


def extract_fn_blocks(ir_dir: pathlib.Path) -> tuple[dict[str, tuple[str, str]], set[str]]:
    found: dict[str, tuple[str, str]] = {}
    all_text = []
    for p in sorted(ir_dir.glob("*.ll")):
        txt = p.read_text(encoding="utf-8")
        all_text.append(txt)
        for name in KERNEL_NAMES:
            if name in found:
                continue
            m = re.search(rf"(define [^\n]*@{re.escape('blood$')}[^\s(]*\.{re.escape(name)}\$[^\n]*\{{.*?\n\}})", txt, re.S)
            if m:
                block = m.group(1)
                sym_m = re.search(r"@([^\s(]+)\(", block.splitlines()[0])
                assert sym_m is not None
                found[name] = (sym_m.group(1), block)
    missing = [n for n in KERNEL_NAMES if n not in found]
    if missing:
        raise RuntimeError(f"missing emitted Blood IR functions: {missing}")

    joined = "\n".join(all_text)
    intrinsic_syms: set[str] = set()
    for _, block in found.values():
        for m in re.finditer(r"call [^\n]*@(blood\$[^\s(]+)\(", block):
            intrinsic_syms.add(m.group(1))
    # Confirm every called Blood helper matches one of our known intrinsic stubs.
    for sym in sorted(intrinsic_syms):
        if not any(f".{k}$" in sym for k in INTRINSIC_MAP):
            raise RuntimeError(f"unexpected callee inside freestanding kernel IR: {sym}")
    return found, intrinsic_syms


def rewrite_fn_block(block: str) -> str:
    lines = block.splitlines()
    hdr = lines[0]
    # Make helper internal alwaysinline and strip host align 64 / attr group refs.
    hdr = re.sub(r"^define\s+(?:internal|hidden|dso_local)\s+fastcc\s+", "define internal ", hdr)
    hdr = re.sub(r"\s+align\s+64", "", hdr)
    hdr = re.sub(r"\s+#\d+", "", hdr)
    hdr = re.sub(r"\s*\{$", " alwaysinline {", hdr)
    # Remove noreturn/attr refs and host-specific metadata/globals on trap calls.
    out_lines = [hdr]
    for line in lines[1:]:
        if "@__blood_trap" in line:
            out_lines.append("  call void @llvm.trap()")
            continue
        # Drop trailing attribute group markers (#1, #2, etc.) and host !prof metadata refs.
        line = re.sub(r",\s*!prof\s+!\d+", "", line)
        line = re.sub(r"\s+#\d+\s*$", "", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def build_nvptx_module_ir(
    found: dict[str, tuple[str, str]],
    intrinsic_syms: set[str],
) -> str:
    parts = [
        'target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"',
        'target triple = "nvptx64-nvidia-cuda"',
        "",
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone",
        "declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x() nounwind readnone",
        "declare float @llvm.nvvm.shfl.sync.down.f32(i32, float, i32, i32) nounwind convergent",
        "declare float @llvm.nvvm.shfl.sync.idx.f32(i32, float, i32, i32) nounwind convergent",
        "declare float @llvm.nvvm.ex2.approx.f(float) nounwind readnone",
        "declare float @llvm.nvvm.sqrt.rn.f(float) nounwind readnone",
        "declare void @llvm.trap() noreturn nounwind",
        "declare void @llvm.assume(i1)",
        "",
    ]

    for sym in sorted(intrinsic_syms):
        matched_key = None
        for k in INTRINSIC_MAP:
            if f".{k}$" in sym:
                matched_key = k
                break
        assert matched_key is not None
        ret_ty, params_ir, body_ir, attrs = INTRINSIC_MAP[matched_key]
        parts.append(f"define internal {ret_ty} @{sym}({params_ir}) {attrs} {{")
        parts.append(body_ir.rstrip("\n"))
        parts.append("}")
        parts.append("")

    for name in KERNEL_NAMES:
        _, block = found[name]
        parts.append(rewrite_fn_block(block))
        parts.append("")

    # Emit CUDA-ABI ptx_kernel entry wrappers calling the alwaysinline Blood bodies.
    s_saxpy = found["blood_nv_saxpy_f32"][0]
    s_gelu = found["blood_nv_gelu_f32"][0]
    s_silu = found["blood_nv_silu_f32"][0]
    s_soft = found["blood_nv_row_softmax_f32"][0]
    s_ln = found["blood_nv_row_layernorm_f32"][0]
    s_rms = found["blood_nv_row_rmsnorm_f32"][0]

    parts.extend([
        "define ptx_kernel void @blood_nv_saxpy_f32(ptr noalias readonly %x, ptr noalias readonly %y, ptr noalias %out, i64 %n, float %a) {",
        "  %o_slot = alloca { ptr, i64 }, align 8",
        "  %o_p = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 0",
        "  store ptr %out, ptr %o_p, align 8",
        "  %o_l = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 1",
        "  store i64 %n, ptr %o_l, align 8",
        f"  %_r = call i8 @{s_saxpy}(float %a, ptr %x, i64 %n, ptr %y, i64 %n, ptr %o_slot)",
        "  ret void",
        "}",
        "",
        "define ptx_kernel void @blood_nv_gelu_f32(ptr noalias readonly %x, ptr noalias %out, i64 %n) {",
        "  %o_slot = alloca { ptr, i64 }, align 8",
        "  %o_p = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 0",
        "  store ptr %out, ptr %o_p, align 8",
        "  %o_l = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 1",
        "  store i64 %n, ptr %o_l, align 8",
        f"  %_r = call i8 @{s_gelu}(ptr %x, i64 %n, ptr %o_slot)",
        "  ret void",
        "}",
        "",
        "define ptx_kernel void @blood_nv_silu_f32(ptr noalias readonly %x, ptr noalias %out, i64 %n) {",
        "  %o_slot = alloca { ptr, i64 }, align 8",
        "  %o_p = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 0",
        "  store ptr %out, ptr %o_p, align 8",
        "  %o_l = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 1",
        "  store i64 %n, ptr %o_l, align 8",
        f"  %_r = call i8 @{s_silu}(ptr %x, i64 %n, ptr %o_slot)",
        "  ret void",
        "}",
        "",
        "define ptx_kernel void @blood_nv_row_softmax_f32(ptr noalias readonly %x, ptr noalias %out, i64 %rows, i64 %cols) {",
        "  %n = mul i64 %rows, %cols",
        "  %o_slot = alloca { ptr, i64 }, align 8",
        "  %o_p = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 0",
        "  store ptr %out, ptr %o_p, align 8",
        "  %o_l = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 1",
        "  store i64 %n, ptr %o_l, align 8",
        f"  %_r = call i8 @{s_soft}(ptr %x, i64 %n, ptr %o_slot, i64 %rows, i64 %cols)",
        "  ret void",
        "}",
        "",
        "define ptx_kernel void @blood_nv_row_layernorm_f32(ptr noalias readonly %x, ptr noalias %out, i64 %rows, i64 %cols, float %eps) {",
        "  %n = mul i64 %rows, %cols",
        "  %o_slot = alloca { ptr, i64 }, align 8",
        "  %o_p = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 0",
        "  store ptr %out, ptr %o_p, align 8",
        "  %o_l = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 1",
        "  store i64 %n, ptr %o_l, align 8",
        f"  %_r = call i8 @{s_ln}(ptr %x, i64 %n, ptr %o_slot, i64 %rows, i64 %cols, float %eps)",
        "  ret void",
        "}",
        "",
        "define ptx_kernel void @blood_nv_row_rmsnorm_f32(ptr noalias readonly %x, ptr noalias readonly %weight, ptr noalias %out, i64 %rows, i64 %cols, float %eps) {",
        "  %n = mul i64 %rows, %cols",
        "  %o_slot = alloca { ptr, i64 }, align 8",
        "  %o_p = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 0",
        "  store ptr %out, ptr %o_p, align 8",
        "  %o_l = getelementptr inbounds { ptr, i64 }, ptr %o_slot, i64 0, i32 1",
        "  store i64 %n, ptr %o_l, align 8",
        f"  %_r = call i8 @{s_rms}(ptr %x, i64 %n, ptr %weight, i64 %cols, ptr %o_slot, i64 %rows, i64 %cols, float %eps)",
        "  ret void",
        "}",
        "",
        "!nvvm.annotations = !{!0, !1, !2, !3, !4, !5}",
        '!0 = !{ptr @blood_nv_saxpy_f32, !"kernel", i32 1}',
        '!1 = !{ptr @blood_nv_gelu_f32, !"kernel", i32 1}',
        '!2 = !{ptr @blood_nv_silu_f32, !"kernel", i32 1}',
        '!3 = !{ptr @blood_nv_row_softmax_f32, !"kernel", i32 1}',
        '!4 = !{ptr @blood_nv_row_layernorm_f32, !"kernel", i32 1}',
        '!5 = !{ptr @blood_nv_row_rmsnorm_f32, !"kernel", i32 1}',
        "",
    ])
    return "\n".join(parts)


def verify_ptx_with_cuda(ptx_path: pathlib.Path) -> None:
    if os.environ.get("BML_CUDA_DISABLE") in ("1", "true"):
        print("BML_CUDA_DISABLE set; skipping cuModuleLoadDataEx check")
        return
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"))
    is_wsl = bool(os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"))
    allow_local = os.environ.get("BML_ALLOW_LOCAL_CUDA") == "1"
    if is_wsl and not in_colab and not allow_local:
        print("Local WSL2 GPU disabled by default; skipping cuModuleLoadDataEx check (run on Colab or set BML_ALLOW_LOCAL_CUDA=1)")
        return
    c_path = WS / "verify_nvptx.c"
    bin_path = WS / "verify_nvptx"
    c_path.write_text(
        r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
typedef int CUresult; typedef int CUdevice; typedef void *CUcontext; typedef void *CUmodule; typedef void *CUfunction;
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) return 4;
    buf[sz] = 0; fclose(f);

    void *lib = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lib) {
        const char *allow_local = getenv("BML_ALLOW_LOCAL_CUDA");
        if (allow_local && strcmp(allow_local, "1") == 0) {
            lib = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_LAZY);
        }
    }
    if (!lib) { printf("CUDA library absent; skipping cuModuleLoadDataEx check\n"); free(buf); return 0; }
    CUresult (*cuInit)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*cuDeviceGet)(CUdevice*, int) = dlsym(lib, "cuDeviceGet");
    CUresult (*cuCtxCreate)(CUcontext*, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**) = dlsym(lib, "cuModuleLoadDataEx");
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = dlsym(lib, "cuModuleGetFunction");
    CUresult (*cuFuncGetAttribute)(int*, int, CUfunction) = dlsym(lib, "cuFuncGetAttribute");
    CUresult (*cuGetErrorString)(CUresult, const char**) = dlsym(lib, "cuGetErrorString");

    cuInit(0); CUdevice dev = 0; cuDeviceGet(&dev, 0); CUcontext ctx = 0; cuCtxCreate(&ctx, 0, dev);
    char err[32768] = {0}; int opts[2] = {5, 6}; void *vals[2] = {err, (void*)(size_t)sizeof(err)};
    CUmodule mod = 0;
    CUresult rc = cuModuleLoadDataEx(&mod, buf, 2, opts, vals);
    const char *es = "?"; cuGetErrorString(rc, &es);
    printf("cuModuleLoadDataEx(%s, %ld B): rc=%d (%s)\n", argv[1], sz, rc, es);
    if (err[0]) printf("ERR_LOG:\n%s\n", err);
    if (rc != 0) return 6;

    const char *names[] = {
        "blood_nv_saxpy_f32",
        "blood_nv_gelu_f32",
        "blood_nv_silu_f32",
        "blood_nv_row_softmax_f32",
        "blood_nv_row_layernorm_f32",
        "blood_nv_row_rmsnorm_f32"
    };
    int spilled = 0;
    for (int i = 0; i < 6; i++) {
        CUfunction fn = 0;
        CUresult grc = cuModuleGetFunction(&fn, mod, names[i]);
        if (grc != 0) { printf("missing kernel %s (rc=%d)\n", names[i], grc); return 7; }
        int regs = 0, loc = 0, smem = 0, maxt = 0;
        cuFuncGetAttribute(&regs, 4, fn);
        cuFuncGetAttribute(&loc, 2, fn);
        cuFuncGetAttribute(&smem, 1, fn);
        cuFuncGetAttribute(&maxt, 0, fn);
        printf("  %-28s regs=%3d local=%4dB smem=%4dB maxT=%d\n", names[i], regs, loc, smem, maxt);
        if (loc > 0) spilled = 1;
    }
    free(buf);
    if (spilled) { printf("ERROR: local memory spills detected\n"); return 8; }
    return 0;
}
''',
        encoding="utf-8",
    )
    gcc = find_tool("gcc")
    run([gcc, "-O2", str(c_path), "-ldl", "-o", str(bin_path)])
    res = run([str(bin_path), str(ptx_path)])
    print(res.stdout.strip())


def escape_blood_str(s: str) -> str:
    if "${" in s:
        raise RuntimeError("PTX unexpectedly contains '${' interpolation sequence")
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$").replace("\n", "\\n")


def emit_blood_file(ptx_text: str, src_sha: str, arch: str) -> None:
    esc = escape_blood_str(ptx_text)
    out = (
        "// GENERATED by tools/compile-blood-nvptx.py from packages/ptx/blood_kernels.blood\n"
        f"// via stock unforked `blood 0.0.29 --emit ir` -> `opt-18 -O3` -> `llc-18 -mtriple=nvptx64-nvidia-cuda -mcpu={arch} -O3`.\n"
        "// Do not edit by hand; regenerate via `python3 tools/compile-blood-nvptx.py`.\n"
        "namespace bml.gpu\n\n"
        f'pub const BLOOD_NVPTX_SOURCE_SHA256: str = "{src_sha}"\n\n'
        'pub const KERNEL_BLOOD_NV_SAXPY_F32: str = "blood_nv_saxpy_f32"\n'
        'pub const KERNEL_BLOOD_NV_GELU_F32: str = "blood_nv_gelu_f32"\n'
        'pub const KERNEL_BLOOD_NV_SILU_F32: str = "blood_nv_silu_f32"\n'
        'pub const KERNEL_BLOOD_NV_ROW_SOFTMAX_F32: str = "blood_nv_row_softmax_f32"\n'
        'pub const KERNEL_BLOOD_NV_ROW_LAYERNORM_F32: str = "blood_nv_row_layernorm_f32"\n'
        'pub const KERNEL_BLOOD_NV_ROW_RMSNORM_F32: str = "blood_nv_row_rmsnorm_f32"\n\n'
        f'pub const BLOOD_NVPTX_PTX: str = "{esc}"\n'
    )
    OUT_BLOOD.write_text(out, encoding="utf-8")
    print(f"wrote {OUT_BLOOD.relative_to(ROOT)} ({len(out)} B, ptx={len(ptx_text)} B, arch={arch}, src_sha={src_sha})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile freestanding Blood kernels to NVPTX64 PTX")
    ap.add_argument("--arch", default="sm_70", help="Target NVPTX SM architecture (default: sm_70)")
    args = ap.parse_args()
    arch = args.arch

    blood_env = os.environ.get("BLOOD_BIN", "")
    if blood_env and pathlib.Path(blood_env).is_file():
        blood = blood_env
    elif blood_env:
        raise RuntimeError(f"BLOOD_BIN does not point to a file: {blood_env}")
    else:
        blood = find_tool("blood", os.path.expanduser("~/.local/bin/blood"))
    opt = find_tool("opt-18")
    llc = find_tool("llc-18")

    src_sha = hashlib.sha256(SRC_KERNELS.read_bytes()).hexdigest()
    ir_dir = stage_and_emit_ir(blood)
    found, intrinsic_syms = extract_fn_blocks(ir_dir)
    raw_ll = build_nvptx_module_ir(found, intrinsic_syms)

    raw_ll_path = WS / "blood_kernels_nvptx_raw.ll"
    opt_ll_path = WS / "blood_kernels_nvptx_opt.ll"
    ptx_path = WS / f"blood_kernels_{arch}.ptx"
    raw_ll_path.write_text(raw_ll, encoding="utf-8")

    run([opt, "-O3", "-mtriple=nvptx64-nvidia-cuda", f"-mcpu={arch}", "-S", str(raw_ll_path), "-o", str(opt_ll_path)])
    run([llc, "-mtriple=nvptx64-nvidia-cuda", f"-mcpu={arch}", "-O3", str(opt_ll_path), "-o", str(ptx_path)])

    ptx_text = ptx_path.read_text(encoding="utf-8")
    verify_ptx_with_cuda(ptx_path)
    emit_blood_file(ptx_text, src_sha, arch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
