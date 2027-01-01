#!/usr/bin/env python3
"""Receipt-to-Markdown validator and deterministic table renderer for BML benchmarks.

Verifies:
1. `artifacts/kaggle-benchmarks-raw.json` invariants (zero-leakage proof,
   DT_NEEDED == [libc.so.6], BLOOD_THREADS 1T == 4T bit-equality, all 6 KPI score
   thresholds, strict ensemble dominance, Huber parity, full prediction SHA-256
   digests, paired bootstrap 95% CIs, ABBA interleaving) and 0 Markdown drift in
   `docs/kaggle-benchmarks.md`.
2. `artifacts/benchmarks-raw.json` (`bml.benchmarks.v2`): 1T == 4T full-element
   IEEE-754 SHA-256 bit-equality, DT_NEEDED == [libc.so.6], full-element digests
   on every microbenchmark row, and optional generated block sync in `docs/benchmarks.md`.
3. `artifacts/gpu-benchmarks-raw.json`: live zero-PCIe training proof
   (`pci_step_transfers == 0`, `zero_pcie_steps.pass == true`), finite metrics,
   and optional generated block sync in `docs/gpu-benchmarks.md`.
4. SVG freshness across `docs/plots/*.svg` (rejects stale hardcoded strings or
   outdated Blood version/count mismatches relative to active receipts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECEIPT = ROOT / "artifacts" / "kaggle-benchmarks-raw.json"
DEFAULT_DOC = ROOT / "docs" / "kaggle-benchmarks.md"
DEFAULT_BENCH_RECEIPT = ROOT / "artifacts" / "benchmarks-raw.json"
DEFAULT_BENCH_DOC = ROOT / "docs" / "benchmarks.md"
DEFAULT_GPU_RECEIPT = ROOT / "artifacts" / "gpu-benchmarks-raw.json"
DEFAULT_GPU_DOC = ROOT / "docs" / "gpu-benchmarks.md"
DEFAULT_PLOTS_DIR = ROOT / "docs" / "plots"

BEGIN_MARKER = "<!-- BEGIN_GENERATED_KAGGLE_RECEIPT_SUMMARY -->"
END_MARKER = "<!-- END_GENERATED_KAGGLE_RECEIPT_SUMMARY -->"
BEGIN_MICRO_MARKER = "<!-- BEGIN_GENERATED_MICROBENCH_RECEIPT_SUMMARY -->"
END_MICRO_MARKER = "<!-- END_GENERATED_MICROBENCH_RECEIPT_SUMMARY -->"
BEGIN_GPU_MARKER = "<!-- BEGIN_GENERATED_GPU_RECEIPT_SUMMARY -->"
END_GPU_MARKER = "<!-- END_GENERATED_GPU_RECEIPT_SUMMARY -->"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def index_metrics(doc: dict) -> dict[tuple[str, str], float]:
    return {(r["case"], r["metric"]): float(r["value"]) for r in doc.get("metrics", [])}


def index_timings(doc: dict) -> dict[tuple[str, str], dict]:
    return {(r["case"], r["stage"]): r for r in doc.get("timings", [])}


def validate_receipt(receipt: dict) -> list[str]:
    errors: list[str] = []

    if receipt.get("schema") != "bml.kaggle_benchmarks_report.v1":
        errors.append(f"unexpected schema: {receipt.get('schema')!r}")

    env = receipt.get("environment", {})
    needed = env.get("dt_needed", [])
    if needed != ["libc.so.6"]:
        errors.append(f"DT_NEEDED gate failed: expected ['libc.so.6'], got {needed!r}")

    inv = receipt.get("invariance", {})
    if not inv.get("pass", False):
        errors.append("thread-count invariance gate failed (invariance.pass != true)")
    if not inv.get("t1") or inv.get("t1") != inv.get("t4"):
        errors.append(f"BLOOD_THREADS=1 vs BLOOD_THREADS=4 mismatch: t1={inv.get('t1')!r} t4={inv.get('t4')!r}")

    zl = receipt.get("zero_leakage", {})
    if not zl.get("pass", False):
        errors.append("zero-leakage perturbation invariance gate failed (zero_leakage.pass != true)")
    for case_name in ("house_prices", "titanic", "bike_sharing", "march_mania"):
        cz = zl.get("cases", {}).get(case_name, {})
        if not cz.get("pass", False) or cz.get("weight_bit_diffs", 1) != 0 or cz.get("val_tail_bit_diffs", 1) != 0:
            errors.append(f"zero-leakage failed on {case_name}: {cz!r}")

    abba = receipt.get("abba", {})
    if abba.get("order") != "ABBA" or int(abba.get("rounds", 0)) < 1:
        errors.append(f"missing ABBA interleaved ordering metadata: {abba!r}")

    bml_m = index_metrics(receipt.get("bml", {}))
    py_m: dict[tuple[str, str], float] = {}
    for sub in receipt.get("python", {}).values():
        if isinstance(sub, dict):
            py_m.update(index_metrics(sub))

    def req_bml(case: str, key: str) -> float:
        val = bml_m.get((case, key))
        if val is None or not math.isfinite(val):
            errors.append(f"missing/non-finite BML metric {case}.{key}")
            return float("nan")
        return val

    if req_bml("vision_digits", "train_rows") != 5000.0 or req_bml("vision_digits", "val_rows") != 1000.0:
        errors.append("vision_digits must use stratified 5,000 train / 1,000 val split")
    vd_acc = req_bml("vision_digits", "val_accuracy")
    if vd_acc < 0.985:
        errors.append(f"vision_digits.val_accuracy {vd_acc:.6f} < 0.985 KPI floor")

    if req_bml("audio_fsdd", "test_clips") != 3000.0:
        errors.append(f"audio_fsdd.test_clips must be 3000 (6-fold LOSO OOF), got {bml_m.get(('audio_fsdd', 'test_clips'))}")
    ad_loss = req_bml("audio_fsdd", "conv1d_final_loss")
    if ad_loss < 0.02:
        errors.append(f"audio_fsdd.conv1d_final_loss {ad_loss:.6f} < 0.02 memorization floor")
    ad_lr = req_bml("audio_fsdd", "lr_acc")
    ad_hgb = req_bml("audio_fsdd", "hgb_acc")
    ad_c1 = req_bml("audio_fsdd", "conv1d_acc")
    ad_bl = req_bml("audio_fsdd", "blend_acc")
    if ad_bl < 0.900:
        errors.append(f"audio_fsdd.blend_acc {ad_bl:.6f} < 0.900 LOSO KPI floor")
    if not (ad_bl > max(ad_lr, ad_hgb, ad_c1)):
        errors.append(f"audio_fsdd blend_acc ({ad_bl:.6f}) did not strictly beat max constituent ({max(ad_lr, ad_hgb, ad_c1):.6f})")

    if req_bml("bike_sharing", "train_rows") != 9519.0 or req_bml("bike_sharing", "val_rows") != 1367.0:
        errors.append("bike_sharing must use 9,519 / 1,367 Q4-2012 chronological split")
    bk_const = [req_bml("bike_sharing", k) for k in ("ols_rmsle", "rf_rmsle", "gbr_rmsle", "mlp_rmsle")]
    bk_bl = req_bml("bike_sharing", "blend_rmsle")
    if bk_bl > 0.340:
        errors.append(f"bike_sharing.blend_rmsle {bk_bl:.6f} > 0.340 KPI ceiling")
    if not (bk_bl < min(bk_const)):
        errors.append(f"bike_sharing.blend_rmsle ({bk_bl:.6f}) did not strictly beat min constituent ({min(bk_const):.6f})")

    if req_bml("march_mania", "val_rows") != 802.0:
        errors.append(f"march_mania.val_rows must be 802, got {bml_m.get(('march_mania', 'val_rows'))}")
    mm_const = [req_bml("march_mania", k) for k in ("seed_lr_brier", "sm_logit_brier", "lr_brier", "hgb_brier", "mlp_brier")]
    mm_bl = req_bml("march_mania", "blend_brier")
    if mm_bl > 0.188:
        errors.append(f"march_mania.blend_brier {mm_bl:.6f} > 0.188 KPI ceiling")
    if not (mm_bl < min(mm_const)):
        errors.append(f"march_mania.blend_brier ({mm_bl:.6f}) did not strictly beat min constituent ({min(mm_const):.6f})")

    if req_bml("house_prices", "rows") != 1460.0:
        errors.append(f"house_prices.rows must be 1460 (untouched validation), got {bml_m.get(('house_prices', 'rows'))}")
    hp_const = [req_bml("house_prices", k) for k in ("ridge_rmsle", "lasso_rmsle", "enet_rmsle", "huber_rmsle", "gbr_rmsle")]
    hp_bl = req_bml("house_prices", "blend_rmsle")
    if hp_bl > 0.122:
        errors.append(f"house_prices.blend_rmsle {hp_bl:.6f} > 0.122 KPI ceiling")
    if not (hp_bl < min(hp_const)):
        errors.append(f"house_prices.blend_rmsle ({hp_bl:.6f}) did not strictly beat min constituent ({min(hp_const):.6f})")
    py_huber = py_m.get(("house_prices", "huber_rmsle"))
    if py_huber is None or abs(req_bml("house_prices", "huber_rmsle") - py_huber) > 5e-3:
        errors.append(f"house_prices.huber_rmsle parity > 5e-3: bml={bml_m.get(('house_prices', 'huber_rmsle'))} py={py_huber}")

    if req_bml("titanic", "rows") != 891.0:
        errors.append(f"titanic.rows must be 891, got {bml_m.get(('titanic', 'rows'))}")
    ti_const = [req_bml("titanic", k) for k in ("lr_auc", "svm_auc", "rf_auc", "hgb_auc", "mlp_auc")]
    ti_bl = req_bml("titanic", "blend_auc")
    if ti_bl < 0.875:
        errors.append(f"titanic.blend_auc {ti_bl:.6f} < 0.875 KPI floor")
    if not (ti_bl > max(ti_const)):
        errors.append(f"titanic.blend_auc ({ti_bl:.6f}) did not strictly beat max constituent ({max(ti_const):.6f})")

    for chk in receipt.get("parity_checks", []):
        if not chk.get("pass", False):
            errors.append(f"parity_check failed: {chk!r}")

    digests = receipt.get("prediction_digests", {})
    for case_name in ("house_prices", "titanic", "bike_sharing", "march_mania", "vision_digits", "audio_fsdd"):
        cd = digests.get(case_name, {})
        b_sha = cd.get("bml_sha256", "")
        p_sha = cd.get("python_sha256", "")
        if not (isinstance(b_sha, str) and HEX64_RE.match(b_sha) and isinstance(p_sha, str) and HEX64_RE.match(p_sha)):
            errors.append(f"missing/invalid prediction SHA-256 digest for {case_name}: {cd!r}")

    boot = receipt.get("paired_bootstrap_cis", [])
    if len(boot) < 6:
        errors.append(f"expected >= 6 paired_bootstrap_cis entries, found {len(boot)}")
    for entry in boot:
        dc = entry.get("delta_bml_minus_py", {})
        if not (dc.get("low") is not None and dc.get("high") is not None and dc["low"] <= dc["mean"] <= dc["high"]):
            errors.append(f"malformed paired bootstrap CI: {entry!r}")

    return errors


def validate_microbench_receipt(bench: dict) -> list[str]:
    errors: list[str] = []
    if bench.get("schema") != "bml.benchmarks.v2":
        errors.append(f"benchmarks-raw.json schema expected 'bml.benchmarks.v2', got {bench.get('schema')!r}")

    env = bench.get("environment", {})
    needed = env.get("dt_needed", [])
    if needed != ["libc.so.6"]:
        errors.append(f"microbench DT_NEEDED gate failed: expected ['libc.so.6'], got {needed!r}")

    inv = bench.get("invariance_1t_4t", {})
    if not inv.get("pass", False):
        errors.append("microbench 1T == 4T invariance gate failed (invariance_1t_4t.pass != true)")
    checks = inv.get("checks", [])
    if len(checks) < 3:
        errors.append(f"expected >= 3 1T == 4T SHA-256 invariance checks, found {len(checks)}")
    for chk in checks:
        s1 = chk.get("sha256_1t", "")
        s4 = chk.get("sha256_4t", "")
        if not chk.get("pass", False) or not HEX64_RE.match(str(s1)) or s1 != s4:
            errors.append(f"1T == 4T full-element SHA-256 check failed on {chk.get('name')!r}: 1T={s1!r} 4T={s4!r}")
        if int(chk.get("element_count", 0)) <= 0:
            errors.append(f"invalid element_count on invariance check {chk.get('name')!r}")

    cp_inv = bench.get("cross_process_invariance", {})
    if cp_inv:
        if not cp_inv.get("pass", False) or not cp_inv.get("t1") or cp_inv.get("t1") != cp_inv.get("t4"):
            errors.append(f"cross-process microbench invariance failed: {cp_inv!r}")

    rows = bench.get("results", [])
    if len(rows) < 10:
        errors.append(f"expected >= 10 microbenchmark result rows, found {len(rows)}")
    for r in rows:
        sha = str(r.get("sha256", ""))
        if not HEX64_RE.match(sha):
            errors.append(f"missing/invalid full-element SHA-256 on microbench row {r.get('name')!r}: {sha!r}")
        if int(r.get("element_count", 0)) <= 0:
            errors.append(f"missing element_count on microbench row {r.get('name')!r}")
        for k in ("median_ms", "p95_ms", "min_ms", "max_ms"):
            if not math.isfinite(float(r.get(k, float("nan")))):
                errors.append(f"non-finite {k} on microbench row {r.get('name')!r}")

    # Verify paired 1T vs 4T rows in results match SHA-256 bit-for-bit
    r1_map = {(r["name"].replace("_1t", ""), r["shape"], r["dtype"]): r for r in rows if r["name"].endswith("_1t")}
    for r4 in rows:
        if r4["name"].endswith("_4t"):
            key = (r4["name"].replace("_4t", ""), r4["shape"], r4["dtype"])
            r1 = r1_map.get(key)
            if r1 is None or r1["sha256"] != r4["sha256"]:
                errors.append(f"1T vs 4T result row SHA-256 mismatch for {key}")

    return errors


def validate_gpu_receipt(gpu: dict) -> list[str]:
    errors: list[str] = []
    if gpu.get("schema") not in ("bml.gpu_benchmarks.v2", "bml.gpu_benchmarks.v3"):
        errors.append(f"unexpected gpu receipt schema: {gpu.get('schema')!r}")

    if "pci_step_transfers" not in gpu:
        errors.append("gpu-benchmarks-raw.json missing top-level pci_step_transfers field")
    elif int(gpu["pci_step_transfers"]) != 0:
        errors.append(f"GPU zero-PCIe gate failed: pci_step_transfers={gpu['pci_step_transfers']} != 0")

    zpcie = gpu.get("zero_pcie_steps", {})
    if not zpcie.get("pass", False):
        errors.append(f"GPU zero_pcie_steps gate failed: {zpcie!r}")
    for fld in ("cnn_h2d", "cnn_d2h", "sdpa_h2d", "sdpa_d2h"):
        if int(zpcie.get(fld, -1)) != 0:
            errors.append(f"GPU zero-PCIe field {fld}={zpcie.get(fld)!r} != 0")

    ag_rows = [r for r in gpu.get("results", []) if r.get("workload") == "gpu_autograd_zero_pcie"]
    if len(ag_rows) < 2:
        errors.append(f"expected >= 2 gpu_autograd_zero_pcie rows (CNN + SDPA), found {len(ag_rows)}")
    for r in gpu.get("results", []):
        for k in ("median_ms", "p95_ms", "min_ms", "max_ms"):
            if not math.isfinite(float(r.get(k, float("nan")))):
                errors.append(f"non-finite {k} on GPU row {r.get('workload')}/{r.get('dtype')}")

    return errors


def validate_svgs(
    plots_dir: Path,
    kaggle: dict | None,
    bench: dict | None,
    gpu: dict | None,
    only_gpu: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not plots_dir.exists():
        return [f"missing plots directory: {plots_dir}"]

    gpu_svgs = [
        "gpu_ptx_vs_cpu_scaling.svg",
        "gpu_tensorcore_precisions.svg",
        "blood_nvptx64_kernels.svg",
    ]
    expected_svgs = gpu_svgs if only_gpu else [
        "kaggle_speedup_diverging.svg",
        "kaggle_latency_range.svg",
        "kaggle_score_parity.svg",
        "numerical_parity_precision.svg",
        "microbench_cpu_vs_gpu.svg",
        "conformance_kpi_coverage.svg",
        *gpu_svgs,
    ]
    banned_stale = [
        "idle WSL2 host (warmup=1, samples=5; SVM 0/3)",
        "496 / 496",
        "477 pure + 19 bml.gpu",
    ]

    active_bv = ""
    for src in (kaggle, bench, gpu):
        if isinstance(src, dict):
            bv = str(src.get("environment", {}).get("blood_version", ""))
            if bv:
                active_bv = bv.split("(", 1)[0].strip()
                break

    for name in expected_svgs:
        p = plots_dir / name
        if not p.exists():
            errors.append(f"missing SVG plot: {p}")
            continue
        txt = p.read_text(encoding="utf-8")
        for stale in banned_stale:
            if stale in txt:
                errors.append(f"stale hardcoded text {stale!r} found in {p.name}; regenerate with tools/generate-benchmark-plots.py")
        if active_bv and any(v in active_bv for v in ("0.0.26", "0.0.28", "0.0.29")) and "blood 0.0.25" in txt:
            errors.append(f"stale 'blood 0.0.25' string found in {p.name} while active receipt is {active_bv!r}")

    return errors


def render_receipt_block(receipt: dict, receipt_sha256: str) -> str:
    env = receipt.get("environment", {})
    bml_m = index_metrics(receipt.get("bml", {}))
    py_m: dict[tuple[str, str], float] = {}
    for sub in receipt.get("python", {}).values():
        if isinstance(sub, dict):
            py_m.update(index_metrics(sub))

    bml_t = index_timings(receipt.get("bml", {}))
    py_t: dict[tuple[str, str], dict] = {}
    for sub in receipt.get("python", {}).values():
        if isinstance(sub, dict):
            py_t.update(index_timings(sub))

    lines = [
        BEGIN_MARKER,
        "## Receipt-verified Wave P1 ABBA scorecard",
        "",
        f"- **Receipt SHA-256**: `{receipt_sha256}`",
        f"- **Blood compiler**: `{env.get('blood_version', 'unknown')}` (`DT_NEEDED = {env.get('dt_needed', [])}`)",
        f"- **ABBA schedule**: `order={receipt.get('abba', {}).get('order')}`, `rounds={receipt.get('abba', {}).get('rounds')}`, `warmup={receipt.get('abba', {}).get('warmup')}`, `samples={receipt.get('abba', {}).get('samples')}`",
        f"- **Thread invariance (`1T == 4T`)**: `pass={receipt.get('invariance', {}).get('pass')}` (`{receipt.get('invariance', {}).get('t1')}`)",
        f"- **Zero-leakage perturbation proof**: `pass={receipt.get('zero_leakage', {}).get('pass')}` (`0`-bit IEEE-754 delta across all 4 tabular/CV pipelines)",
        "",
        "### Primary competition metrics and paired bootstrap 95% CIs",
        "",
        "| Case | Metric | BML | Python | Paired Delta 95% CI (BML - Py) | BML Pred SHA-256 |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]

    boot_map = {(e["case"], e["metric"]): e for e in receipt.get("paired_bootstrap_cis", [])}
    digests = receipt.get("prediction_digests", {})
    primary = [
        ("house_prices", "blend_rmsle"),
        ("house_prices", "huber_rmsle"),
        ("titanic", "blend_auc"),
        ("bike_sharing", "blend_rmsle"),
        ("march_mania", "blend_brier"),
        ("vision_digits", "val_accuracy"),
        ("audio_fsdd", "blend_acc"),
    ]
    for case, metric in primary:
        bv = bml_m.get((case, metric), float("nan"))
        pv = py_m.get((case, metric), float("nan"))
        ci = boot_map.get((case, metric), {}).get("delta_bml_minus_py", {})
        ci_str = (
            f"`[{ci['low']:+.6f}, {ci['high']:+.6f}]`"
            if "low" in ci and "high" in ci
            else "`n/a`"
        )
        sha_short = digests.get(case, {}).get("bml_sha256", "")[:16]
        lines.append(f"| `{case}` | `{metric}` | `{bv:.6f}` | `{pv:.6f}` | {ci_str} | `{sha_short}` |")

    lines.extend([
        "",
        "### ABBA stage latency medians (ms)",
        "",
        "| Case | Stage | BML median (ms) | Python median (ms) | Py / BML |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for (case, stage), bt in bml_t.items():
        bm = float(bt["median_ms"])
        pt = py_t.get((case, stage))
        if pt is None:
            lines.append(f"| `{case}` | `{stage}` | `{bm:.2f}` | `n/a` | `n/a` |")
        else:
            pm = float(pt["median_ms"])
            ratio = pm / bm if bm > 0 else 0.0
            lines.append(f"| `{case}` | `{stage}` | `{bm:.2f}` | `{pm:.2f}` | `{ratio:.2f}x` |")

    lines.append(END_MARKER)
    return "\n".join(lines)


def render_microbench_block(bench: dict, bench_sha: str) -> str:
    env = bench.get("environment", {})
    inv = bench.get("invariance_1t_4t", {})
    py_map = {(r["name"], r["shape"], r["dtype"]): r for r in bench.get("python_oracle_results", [])}
    lines = [
        BEGIN_MICRO_MARKER,
        "## Receipt-verified microbenchmark & 1T == 4T SHA-256 summary",
        "",
        f"- **Receipt SHA-256**: `{bench_sha}`",
        f"- **Blood compiler**: `{env.get('blood_version', 'unknown')}` (`DT_NEEDED = {env.get('dt_needed', [])}`)",
        f"- **CPU**: `{env.get('cpu', 'unknown')}` | **ABBA**: `{bench.get('abba', {}).get('order', 'n/a')}`",
        f"- **Full-element `1T == 4T` SHA-256 invariance**: `pass={inv.get('pass')}` (`{len(inv.get('checks', []))}` checks, `0` bit diffs)",
        "",
        "| Kernel | Shape | Dtype | Threads | Median (ms) | p95 (ms) | Python (ms) | Full-Element SHA-256 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in bench.get("results", []):
        pr = py_map.get((r["name"], r["shape"], r["dtype"]))
        py_s = f"`{float(pr['median_ms']):.3f}`" if pr is not None else "`n/a`"
        lines.append(
            f"| `{r['name']}` | `{r['shape']}` | `{r['dtype']}` | `{r.get('threads', 1)}` | "
            f"`{float(r['median_ms']):.3f}` | `{float(r['p95_ms']):.3f}` | {py_s} | `{str(r.get('sha256', ''))[:16]}` |"
        )
    lines.append(END_MICRO_MARKER)
    return "\n".join(lines)


def render_gpu_block(gpu: dict, gpu_sha: str) -> str:
    env = gpu.get("environment", {})
    z = gpu.get("zero_pcie_steps", {})
    lines = [
        BEGIN_GPU_MARKER,
        "## Receipt-verified live GPU & zero-PCIe summary",
        "",
        f"- **Receipt SHA-256**: `{gpu_sha}`",
        f"- **Device**: `{gpu.get('cuda_device', 'unknown')}` (`sm_{str(gpu.get('cuda_compute_cap', '')).replace('.', '')}`, `{gpu.get('cuda_sm_count', 0)}` SMs)",
        f"- **Blood compiler**: `{env.get('blood_version', 'unknown')}`",
        f"- **Zero-PCIe training steps**: `pass={z.get('pass')}`, `pci_step_transfers={gpu.get('pci_step_transfers')}` (`cnn_h2d={z.get('cnn_h2d')}`, `cnn_d2h={z.get('cnn_d2h')}`, `sdpa_h2d={z.get('sdpa_h2d')}`, `sdpa_d2h={z.get('sdpa_d2h')}`)",
        "",
        "| Workload | Mode | Shape | Dtype | Median (ms) | GFLOP/s | Max abs err |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for r in gpu.get("results", []):
        if r.get("workload") in ("gpu_autograd_zero_pcie", "gemm") and (r.get("workload") == "gpu_autograd_zero_pcie" or r.get("shape") == "1024x1024@1024x1024"):
            lines.append(
                f"| `{r['workload']}` | `{r['mode']}` | `{r['shape']}` | `{r['dtype']}` | "
                f"`{float(r['median_ms']):.3f}` | `{float(r.get('gflops', 0.0)):.1f}` | `{float(r.get('max_abs_err', 0.0)):.2e}` |"
            )
    lines.append(END_GPU_MARKER)
    return "\n".join(lines)


def check_or_update_marked_block(
    doc_path: Path,
    begin_marker: str,
    end_marker: str,
    expected_block: str,
    receipt_rel: str,
    receipt_sha: str,
    update: bool,
    require_markers: bool,
    default_title: str,
) -> list[str]:
    errors: list[str] = []
    if not doc_path.exists():
        if update:
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            doc_path.write_text(f"# {default_title}\n\n" + expected_block + "\n", encoding="utf-8")
            return []
        return [f"missing Markdown document: {doc_path}"] if require_markers else []

    text = doc_path.read_text(encoding="utf-8")
    if update:
        if begin_marker in text and end_marker in text:
            pattern = re.compile(re.escape(begin_marker) + r".*?" + re.escape(end_marker), re.DOTALL)
            new_text = pattern.sub(expected_block, text, count=1)
        else:
            new_text = text.rstrip() + "\n\n" + expected_block + "\n"
        new_text = re.sub(
            rf"(`{re.escape(receipt_rel)}`:\s*`)[0-9a-f]{{64}}(`)",
            rf"\g<1>{receipt_sha}\2",
            new_text,
        )
        doc_path.write_text(new_text, encoding="utf-8")
        return []

    if begin_marker not in text or end_marker not in text:
        if require_markers:
            errors.append(
                f"{doc_path} is missing generated receipt block markers ({begin_marker} .. {end_marker}); "
                "run `python3 tools/validate-benchmarks.py --update` to eliminate hand-typed drift"
            )
        return errors

    start = text.index(begin_marker)
    end = text.index(end_marker) + len(end_marker)
    actual_block = text[start:end]
    if actual_block != expected_block:
        act_lines = actual_block.splitlines()
        exp_lines = expected_block.splitlines()
        for idx, (al, el) in enumerate(zip(act_lines, exp_lines), start=1):
            if al != el:
                errors.append(f"Markdown drift in {doc_path} generated block line {idx}:\n  doc    : {al}\n  receipt: {el}")
                break
        if len(act_lines) != len(exp_lines):
            errors.append(f"Markdown line-count drift in {doc_path}: doc={len(act_lines)} vs receipt={len(exp_lines)}")

    m_sha = re.search(rf"`{re.escape(receipt_rel)}`:\s*`([0-9a-f]{{64}})`", text)
    if m_sha and m_sha.group(1) != receipt_sha:
        errors.append(f"stale {receipt_rel} SHA-256 in {doc_path}: {m_sha.group(1)} != {receipt_sha}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate BML benchmark JSON receipts, Markdown docs, and SVGs for 0 drift.")
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    ap.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    ap.add_argument("--bench-receipt", type=Path, default=DEFAULT_BENCH_RECEIPT)
    ap.add_argument("--bench-doc", type=Path, default=DEFAULT_BENCH_DOC)
    ap.add_argument("--gpu-receipt", type=Path, default=DEFAULT_GPU_RECEIPT)
    ap.add_argument("--gpu-doc", type=Path, default=DEFAULT_GPU_DOC)
    ap.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    ap.add_argument("--check", action="store_true", help="Verify receipt gates and 0 Markdown drift")
    ap.add_argument("--update", action="store_true", help="Deterministically update Markdown doc(s) from receipts")
    ap.add_argument("--receipt-only", action="store_true", help="Verify receipt gates only (skip Markdown & SVG checks)")
    ap.add_argument("--check-micro", action="store_true", help="Require v2 microbench receipt validation")
    ap.add_argument("--check-gpu", action="store_true", help="Require GPU zero-PCIe receipt validation")
    ap.add_argument("--gpu-only", action="store_true", help="Validate/update only artifacts/gpu-benchmarks-raw.json, docs/gpu-benchmarks.md, and the 3 GPU SVGs")
    ap.add_argument("--check-svgs", action="store_true", help="Verify docs/plots/*.svg freshness against receipts")
    ap.add_argument("--strict-all", action="store_true", help="Enforce Kaggle + microbench + GPU + SVG checks")
    args = ap.parse_args()

    if args.gpu_only:
        if not args.gpu_receipt.exists():
            print(f"ERROR: missing GPU receipt {args.gpu_receipt}", file=sys.stderr)
            return 1
        g_bytes = args.gpu_receipt.read_bytes()
        gpu_sha = hashlib.sha256(g_bytes).hexdigest()
        gpu_doc_json = json.loads(g_bytes.decode("utf-8"))
        g_errs = validate_gpu_receipt(gpu_doc_json)
        if g_errs:
            print(f"FAILED GPU receipt validation ({len(g_errs)} error(s)):", file=sys.stderr)
            for e in g_errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        expected_gpu = render_gpu_block(gpu_doc_json, gpu_sha)
        if args.update:
            doc_errs = check_or_update_marked_block(
                args.gpu_doc, BEGIN_GPU_MARKER, END_GPU_MARKER,
                expected_gpu, "artifacts/gpu-benchmarks-raw.json", gpu_sha,
                update=True, require_markers=True, default_title="GPU Benchmarks",
            )
            if doc_errs:
                for e in doc_errs:
                    print(f"  - {e}", file=sys.stderr)
                return 1
            print(f"Updated {args.gpu_doc.name} from GPU receipt ({gpu_sha[:16]}...)")
        if (args.check or not args.update) and not args.receipt_only:
            doc_errs = check_or_update_marked_block(
                args.gpu_doc, BEGIN_GPU_MARKER, END_GPU_MARKER,
                expected_gpu, "artifacts/gpu-benchmarks-raw.json", gpu_sha,
                update=False, require_markers=True, default_title="GPU Benchmarks",
            )
            doc_errs.extend(validate_svgs(args.plots_dir, None, None, gpu_doc_json, only_gpu=True))
            if doc_errs:
                print(f"FAILED GPU Markdown/SVG drift check ({len(doc_errs)} error(s)):", file=sys.stderr)
                for e in doc_errs:
                    print(f"  - {e}", file=sys.stderr)
                return 1
        print(
            f"OK: GPU receipt {args.gpu_receipt.name} (sha256={gpu_sha[:16]}...) passed all checks"
            + ("" if args.receipt_only else f" with 0 drift against {args.gpu_doc.name}")
        )
        return 0

    if not args.receipt.exists():
        print(f"ERROR: missing receipt {args.receipt}", file=sys.stderr)
        return 1

    raw_bytes = args.receipt.read_bytes()
    receipt_sha = hashlib.sha256(raw_bytes).hexdigest()
    receipt = json.loads(raw_bytes.decode("utf-8"))

    errs = validate_receipt(receipt)

    bench_doc_json: dict | None = None
    bench_sha = ""
    if args.bench_receipt.exists():
        b_bytes = args.bench_receipt.read_bytes()
        bench_sha = hashlib.sha256(b_bytes).hexdigest()
        bench_doc_json = json.loads(b_bytes.decode("utf-8"))
        if args.strict_all or args.check_micro or bench_doc_json.get("schema") == "bml.benchmarks.v2":
            errs.extend(validate_microbench_receipt(bench_doc_json))
    elif args.strict_all or args.check_micro:
        errs.append(f"missing microbench receipt: {args.bench_receipt}")

    gpu_doc_json: dict | None = None
    gpu_sha = ""
    if args.gpu_receipt.exists():
        g_bytes = args.gpu_receipt.read_bytes()
        gpu_sha = hashlib.sha256(g_bytes).hexdigest()
        gpu_doc_json = json.loads(g_bytes.decode("utf-8"))
        if args.strict_all or args.check_gpu or "zero_pcie_steps" in gpu_doc_json:
            errs.extend(validate_gpu_receipt(gpu_doc_json))
    elif args.strict_all or args.check_gpu:
        errs.append(f"missing GPU receipt: {args.gpu_receipt}")

    if errs:
        print(f"FAILED receipt validation ({len(errs)} error(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    expected_kaggle = render_receipt_block(receipt, receipt_sha)
    if args.update:
        doc_errs = check_or_update_marked_block(
            args.doc, BEGIN_MARKER, END_MARKER, expected_kaggle,
            "artifacts/kaggle-benchmarks-raw.json", receipt_sha,
            update=True, require_markers=True,
            default_title="Kaggle competition end-to-end benchmarks",
        )
        if bench_doc_json is not None and bench_doc_json.get("schema") == "bml.benchmarks.v2":
            doc_errs.extend(check_or_update_marked_block(
                args.bench_doc, BEGIN_MICRO_MARKER, END_MICRO_MARKER,
                render_microbench_block(bench_doc_json, bench_sha),
                "artifacts/benchmarks-raw.json", bench_sha,
                update=True, require_markers=False, default_title="Benchmarks",
            ))
        if gpu_doc_json is not None and "zero_pcie_steps" in gpu_doc_json and args.gpu_doc.exists():
            doc_errs.extend(check_or_update_marked_block(
                args.gpu_doc, BEGIN_GPU_MARKER, END_GPU_MARKER,
                render_gpu_block(gpu_doc_json, gpu_sha),
                "artifacts/gpu-benchmarks-raw.json", gpu_sha,
                update=True, require_markers=False, default_title="GPU Benchmarks",
            ))
        if doc_errs:
            for e in doc_errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(f"Updated docs from receipts (kaggle={receipt_sha[:16]}...)")

    if (args.check or not args.update) and not args.receipt_only:
        doc_errs = check_or_update_marked_block(
            args.doc, BEGIN_MARKER, END_MARKER, expected_kaggle,
            "artifacts/kaggle-benchmarks-raw.json", receipt_sha,
            update=False, require_markers=True,
            default_title="Kaggle competition end-to-end benchmarks",
        )
        if bench_doc_json is not None and bench_doc_json.get("schema") == "bml.benchmarks.v2":
            doc_errs.extend(check_or_update_marked_block(
                args.bench_doc, BEGIN_MICRO_MARKER, END_MICRO_MARKER,
                render_microbench_block(bench_doc_json, bench_sha),
                "artifacts/benchmarks-raw.json", bench_sha,
                update=False, require_markers=False, default_title="Benchmarks",
            ))
        if gpu_doc_json is not None and "zero_pcie_steps" in gpu_doc_json and args.gpu_doc.exists():
            doc_errs.extend(check_or_update_marked_block(
                args.gpu_doc, BEGIN_GPU_MARKER, END_GPU_MARKER,
                render_gpu_block(gpu_doc_json, gpu_sha),
                "artifacts/gpu-benchmarks-raw.json", gpu_sha,
                update=False, require_markers=False, default_title="GPU Benchmarks",
            ))
        if args.check_svgs or args.strict_all or (bench_doc_json is not None and bench_doc_json.get("schema") == "bml.benchmarks.v2"):
            doc_errs.extend(validate_svgs(args.plots_dir, receipt, bench_doc_json, gpu_doc_json))
        if doc_errs:
            print(f"FAILED Markdown/SVG drift check ({len(doc_errs)} error(s)):", file=sys.stderr)
            for e in doc_errs:
                print(f"  - {e}", file=sys.stderr)
            return 1

    print(
        f"OK: receipt {args.receipt.name} (sha256={receipt_sha[:16]}...) passed all checks"
        + ("" if args.receipt_only else f" with 0 drift against {args.doc.name}")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
