#!/usr/bin/env python3
"""Emit packages/conformance/generated_cases.blood from the pinned Stage 1 cassettes.

This is dev-only code generation. The emitted Blood program embeds exact cassette inputs
and computes outputs with Blood packages only; it never calls Python.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "reference" / "fixtures"
OUT = ROOT / "packages" / "conformance" / "generated_cases.blood"
MODULES = ["array", "preprocessing", "linear", "logistic", "metrics", "selection", "pipeline", "linalg", "sci", "torch", "frame", "ml", "statsmodels", "vision", "audio"]


def flit(x: Any, dtype: str) -> str:
    if x == "NaN":
        return "std.f32.NAN" if dtype == "f32" else "std.f64.NAN"
    if x == "+Inf":
        return "std.f32.INFINITY" if dtype == "f32" else "std.f64.INFINITY"
    if x == "-Inf":
        return "(-std.f32.INFINITY)" if dtype == "f32" else "(-std.f64.INFINITY)"
    text = repr(float(x))
    if text == "nan":
        return "std.f32.NAN" if dtype == "f32" else "std.f64.NAN"
    if text == "inf":
        return "std.f32.INFINITY" if dtype == "f32" else "std.f64.INFINITY"
    if text == "-inf":
        return "(-std.f32.INFINITY)" if dtype == "f32" else "(-std.f64.INFINITY)"
    if "e" not in text and "E" not in text and "." not in text:
        text += ".0"
    return text + dtype


def array_expr(desc: dict[str, Any], fail_suffix: str = "?") -> str:
    dtype = desc["dtype"]
    shape = desc["shape"]
    data = desc["data"]
    if len(shape) == 1:
        values = ", ".join(flit(v, "f64") for v in data)
        return f"bml.array.Vector.from_f64([{values}])"
    if len(shape) == 2:
        rows, cols = shape
        flat = [v for row in data for v in row]
        values = ", ".join(flit(v, "f32" if dtype == "f32" else "f64") for v in flat)
        ctor = "from_f32" if dtype == "f32" else "from_f64"
        return f"bml.array.Array.{ctor}({rows}u64, {cols}u64, [{values}]){fail_suffix}"
    raise ValueError(f"unsupported shape {shape}")


def flatten_nested(data: Any) -> list[Any]:
    if isinstance(data, list):
        out: list[Any] = []
        for item in data:
            out.extend(flatten_nested(item))
        return out
    return [data]


def ndarray_expr(desc: dict[str, Any]) -> str:
    shape_lit = ", ".join(f"{int(d)}u64" for d in desc["shape"])
    flat = ", ".join(flit(float(v), "f64") for v in flatten_nested(desc["data"]))
    return f"bml.array.NdArray.from_f64([{shape_lit}], [{flat}])?"


def complex_ndarray_expr(re_desc: dict[str, Any], im_desc: dict[str, Any]) -> str:
    shape_lit = ", ".join(f"{int(d)}u64" for d in re_desc["shape"])
    re_flat = ", ".join(flit(float(v), "f64") for v in flatten_nested(re_desc["data"]))
    im_flat = ", ".join(flit(float(v), "f64") for v in flatten_nested(im_desc["data"]))
    return f"bml.array.ComplexNdArray.from_re_im([{shape_lit}], [{re_flat}], [{im_flat}])?"


def image_expr(desc: dict[str, Any]) -> str:
    c, h, w = [int(d) for d in desc["shape"]]
    flat = ", ".join(flit(float(v), "f64") for v in flatten_nested(desc["data"]))
    return f"bml.vision.ImageTensor.new({c}u64, {h}u64, {w}u64, [{flat}])?"


def boxes_lines(desc: dict[str, Any], var: str) -> list[str]:
    out = [f"let {var}: Vec<bml.vision.Box> = []"]
    for row in desc["data"]:
        x1, y1, x2, y2 = [flit(float(c), "f64") for c in row]
        out.append(f"{var}.push(bml.vision.Box.new({x1}, {y1}, {x2}, {y2})?)")
    return out


def waveform_expr(desc: dict[str, Any], sr: int) -> str:
    c, _t = [int(d) for d in desc["shape"]]
    flat = ", ".join(flit(float(v), "f64") for v in flatten_nested(desc["data"]))
    return f"bml.audio.Waveform.new({sr}u64, {c}u64, [{flat}])?"


def torch_nd_push(desc: dict[str, Any], is_param: bool) -> str:
    shape = [int(d) for d in desc["shape"]]
    flat = ", ".join(flit(float(v), "f64") for v in flatten_nested(desc["data"]))
    if len(shape) == 2:
        ctor = "param" if is_param else "leaf"
        return f"bml.torch.Session.{ctor}(mut s, bml.array.Array.from_f64({shape[0]}u64, {shape[1]}u64, [{flat}])?)?"
    if len(shape) == 3:
        ctor = "param_3d" if is_param else "leaf_3d"
        return f"bml.torch.Session.{ctor}(mut s, {shape[0]}u64, {shape[1]}u64, {shape[2]}u64, [{flat}])?"
    if len(shape) == 4:
        ctor = "param_4d" if is_param else "leaf_4d"
        return f"bml.torch.Session.{ctor}(mut s, {shape[0]}u64, {shape[1]}u64, {shape[2]}u64, {shape[3]}u64, [{flat}])?"
    if len(shape) == 5:
        ctor = "param_5d" if is_param else "leaf_5d"
        return f"bml.torch.Session.{ctor}(mut s, {shape[0]}u64, {shape[1]}u64, {shape[2]}u64, {shape[3]}u64, {shape[4]}u64, [{flat}])?"
    raise ValueError(f"unsupported torch tensor shape {shape}")


def set_torch_param_line(pid_expr: str, desc: dict[str, Any]) -> str:
    shape = [int(d) for d in desc["shape"]]
    flat = ", ".join(flit(val, "f64") for val in flatten_nested(desc["data"]))
    if len(shape) == 2:
        return f"bml.torch.Session.set_param(mut s, {pid_expr}, bml.array.Array.from_f64({shape[0]}u64, {shape[1]}u64, [{flat}])?)?"
    if len(shape) == 3:
        return f"bml.torch.Session.set_param_nd(mut s, {pid_expr}, bml.torch.TensorShape.d3({shape[0]}u64, {shape[1]}u64, {shape[2]}u64)?, [{flat}])?"
    if len(shape) == 4:
        return f"bml.torch.Session.set_param_nd(mut s, {pid_expr}, bml.torch.TensorShape.d4({shape[0]}u64, {shape[1]}u64, {shape[2]}u64, {shape[3]}u64)?, [{flat}])?"
    raise ValueError(f"unsupported param shape {shape}")


def bind_inputs(inputs: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    lines: list[str] = []
    names: dict[str, str] = {}
    for idx, (name, value) in enumerate(inputs.items()):
        if isinstance(value, dict) and "dtype" in value:
            if len(value["shape"]) in (1, 2):
                var = f"in_{idx}_{name.lower()}"
                lines.append(f"let {var} = {array_expr(value)}")
                names[name] = var
        else:
            # Scalar metadata inputs (for example n_samples) are consumed by code generation via options.
            continue
    return lines, names


def frame_expr(desc: dict[str, Any], var: str) -> list[str]:
    lines = [f"let {var}_cols: Vec<bml.frame.Column> = []"]
    for c in desc["columns"]:
        name = json.dumps(c["name"])
        dtype = c["dtype"]
        valid = c.get("valid", [True] * len(c["data"]))
        if dtype == "f64":
            data = ", ".join(flit(v, "f64") for v in c["data"])
            ctor = "from_f64"
        elif dtype == "i64":
            data = ", ".join(f"{int(v)}i64" for v in c["data"])
            ctor = "from_i64"
        elif dtype == "bool":
            data = ", ".join("true" if v else "false" for v in c["data"])
            ctor = "from_bool"
        elif dtype == "str":
            data = ", ".join(json.dumps(str(v)) for v in c["data"])
            ctor = "from_str"
        else:
            raise ValueError(f"unsupported frame dtype {dtype}")
        if all(valid):
            lines.append(f"{var}_cols.push(bml.frame.Column.{ctor}({name}, [{data}]))")
        else:
            mask = ", ".join("true" if b else "false" for b in valid)
            lines.append(f"{var}_cols.push(bml.frame.Column.{ctor}_masked({name}, [{data}], [{mask}])?)")
    lines.append(f"let {var} = bml.frame.DataFrame.new({var}_cols)?")
    return lines


def emit_case(fx: dict[str, Any]) -> str:
    fid = fx["id"]
    module = fx["module"]
    op = fx["operation"]
    opts = fx.get("options", {})
    inputs = fx["inputs"]
    if module == "frame":
        lines = []
        v: dict[str, str] = {}
        for idx, (name, val) in enumerate(inputs.items()):
            var = f"in_{idx}_{name.lower()}"
            if name in ("frame", "left", "right"):
                lines.extend(frame_expr(json.loads(val), var))
            else:
                lines.append(f"let {var} = {json.dumps(str(val))}")
            v[name] = var
    else:
        lines, v = bind_inputs(inputs)
    outputs: list[tuple[str, str, str]] = []  # (key, expression, helper)

    if module == "array":
        if op == "stable_sum":
            lines.append(f"let out = {v['a']}.stable_sum()")
            outputs.append(("out", "out", "jf64"))
        elif op == "ndarray_broadcast_3d":
            sdiv = flit(float(opts["scalar_divisor"]), "f64")
            lines.append(f"let nd_a = {ndarray_expr(inputs['a'])}")
            lines.append(f"let nd_b = {ndarray_expr(inputs['b'])}")
            lines.append(f"let nd_c = {ndarray_expr(inputs['c'])}")
            lines.append("let add_out = nd_a.add(nd_b)?")
            lines.append("let mul_out = nd_a.mul(nd_b)?")
            lines.append("let sub_1d_out = add_out.sub(nd_c)?")
            lines.append(f"let div_scalar_out = add_out.div_scalar({sdiv})")
            outputs += [
                ("add_out", "add_out", "jndarray"),
                ("mul_out", "mul_out", "jndarray"),
                ("sub_1d_out", "sub_1d_out", "jndarray"),
                ("div_scalar_out", "div_scalar_out", "jndarray"),
            ]
        elif op == "ndarray_views":
            st_lit = ", ".join(f"{int(x)}u64" for x in opts["slice_starts"])
            en_lit = ", ".join(f"{int(x)}u64" for x in opts["slice_ends"])
            ax_lit = ", ".join(f"{int(x)}u64" for x in opts["permute_axes"])
            rs_lit = ", ".join(f"{int(x)}u64" for x in opts["reshape_dims"])
            lines.append(f"let nd_a = {ndarray_expr(inputs['a'])}")
            lines.append(f"let sliced = nd_a.slice([{st_lit}], [{en_lit}])?")
            lines.append("let transposed = sliced.transpose()")
            lines.append(f"let permuted = nd_a.permute([{ax_lit}])?")
            lines.append(f"let reshaped = permuted.reshape([{rs_lit}])?")
            outputs += [
                ("sliced", "sliced", "jndarray"),
                ("transposed", "transposed", "jndarray"),
                ("permuted", "permuted", "jndarray"),
                ("reshaped", "reshaped", "jndarray"),
            ]
        elif op == "ndarray_reductions":
            lines.append(f"let nd_a = {ndarray_expr(inputs['a'])}")
            lines.append("let sum_all = nd_a.sum_all()")
            lines.append("let mean_all = nd_a.mean_all()?")
            lines.append("let sum_ax0 = nd_a.sum_axis(0u64, false)?")
            lines.append("let sum_ax2_keep = nd_a.sum_axis(2u64, true)?")
            lines.append("let mean_ax1 = nd_a.mean_axis(1u64, false)?")
            lines.append("let mean_ax0_keep = nd_a.mean_axis(0u64, true)?")
            lines.append("let min_ax1 = nd_a.min_axis(1u64, false)?")
            lines.append("let max_ax2_keep = nd_a.max_axis(2u64, true)?")
            outputs += [
                ("sum_all", "sum_all", "jf64"),
                ("mean_all", "mean_all", "jf64"),
                ("sum_ax0", "sum_ax0", "jndarray"),
                ("sum_ax2_keep", "sum_ax2_keep", "jndarray"),
                ("mean_ax1", "mean_ax1", "jndarray"),
                ("mean_ax0_keep", "mean_ax0_keep", "jndarray"),
                ("min_ax1", "min_ax1", "jndarray"),
                ("max_ax2_keep", "max_ax2_keep", "jndarray"),
            ]
        elif op == "ndarray_nonfinite_masks":
            lines.append(f"let nd_num = {ndarray_expr(inputs['num'])}")
            lines.append(f"let nd_den = {ndarray_expr(inputs['den'])}")
            lines.append("let quot = nd_num.div(nd_den)?")
            lines.append("let nan_mask = quot.is_nan_mask()")
            lines.append("let pos_inf_mask = quot.is_pos_inf_mask()")
            lines.append("let neg_inf_mask = quot.is_neg_inf_mask()")
            lines.append("let first_nf = quot.first_non_finite() ?? 999999u64")
            outputs += [
                ("nan_mask", "nan_mask", "jndarray"),
                ("pos_inf_mask", "pos_inf_mask", "jndarray"),
                ("neg_inf_mask", "neg_inf_mask", "jndarray"),
                ("first_non_finite", "first_nf", "ju64"),
            ]
        elif op == "ndarray_boolean_mask_and_where":
            thr = flit(float(opts["threshold"]), "f64")
            lines.append(f"let nd_a = {ndarray_expr(inputs['a'])}")
            lines.append(f"let nd_b = {ndarray_expr(inputs['b'])}")
            lines.append(f"let nd_x = {ndarray_expr(inputs['x'])}")
            lines.append(f"let nd_y = {ndarray_expr(inputs['y'])}")
            lines.append(f"let m_gt0 = nd_a.gt_scalar({thr})")
            lines.append(f"let m_ge0 = nd_a.ge_scalar({thr})")
            lines.append("let m_gt_b = nd_a.gt(nd_b)?")
            lines.append("let m_eq_b = nd_a.eq(nd_b)?")
            lines.append("let m_and = m_gt0.and(m_gt_b)?")
            lines.append("let m_or_not = m_eq_b.or(m_ge0.not())?")
            lines.append("let selected_gt0 = nd_a.mask_select(m_gt0)?")
            lines.append("let selected_and = nd_a.mask_select(m_and)?")
            lines.append("let where_bcast = bml.array.NdArray.where_mask(m_or_not, nd_x, nd_y)?")
            lines.append("let where_gt_b = bml.array.NdArray.where_mask(m_gt_b, nd_a, nd_y)?")
            lines.append("let ma_f: Vec<f64> = []")
            lines.append("for mv in m_and.to_vec() { ma_f.push(if mv { 1.0f64 } else { 0.0f64 }) }")
            lines.append("let mask_and_flat = bml.array.Vector.from_f64(ma_f)")
            lines.append("let mo_f: Vec<f64> = []")
            lines.append("for mv in m_or_not.to_vec() { mo_f.push(if mv { 1.0f64 } else { 0.0f64 }) }")
            lines.append("let mask_or_not_flat = bml.array.Vector.from_f64(mo_f)")
            outputs += [
                ("selected_gt0", "selected_gt0", "jvec_f64"),
                ("selected_and", "selected_and", "jvec_f64"),
                ("where_bcast", "where_bcast", "jndarray"),
                ("where_gt_b", "where_gt_b", "jndarray"),
                ("mask_and_flat", "mask_and_flat", "jvec_i64"),
                ("mask_or_not_flat", "mask_or_not_flat", "jvec_i64"),
            ]
        elif op == "ndarray_integer_take_and_argsort":
            flat_lit = ", ".join(f"{int(x)}i64" for x in inputs["flat_idx"]["data"])
            ax1_lit = ", ".join(f"{int(x)}i64" for x in inputs["axis1_idx"]["data"])
            axis = int(opts["axis"])
            lines.append(f"let nd_a = {ndarray_expr(inputs['a'])}")
            lines.append(f"let take_flat = nd_a.take_flat([{flat_lit}])?")
            lines.append(f"let take_axis1 = nd_a.take_axis([{ax1_lit}], {axis}u64)?")
            lines.append(f"let argsort_idx = bml.array.argsort_f64({v['sort_v']})")
            lines.append("let as_f: Vec<f64> = []")
            lines.append("for idx_v in argsort_idx { as_f.push(idx_v.to_f64()) }")
            lines.append("let argsort_stable = bml.array.Vector.from_f64(as_f)")
            outputs += [
                ("take_flat", "take_flat", "jvec_f64"),
                ("take_axis1", "take_axis1", "jndarray"),
                ("argsort_stable", "argsort_stable", "jvec_i64"),
            ]
        elif op == "complex_ndarray_ops_and_matmul":
            rs_lit = ", ".join(f"{int(d)}u64" for d in opts["reshape_dims"])
            sum_ax = int(opts["sum_axis"])
            kd_lit = "true" if opts["keepdims"] else "false"
            lines.append(f"let ca = {complex_ndarray_expr(inputs['a_re'], inputs['a_im'])}")
            lines.append(f"let cb = {complex_ndarray_expr(inputs['b_re'], inputs['b_im'])}")
            lines.append(f"let cm1 = {complex_ndarray_expr(inputs['m1_re'], inputs['m1_im'])}")
            lines.append(f"let cm2 = {complex_ndarray_expr(inputs['m2_re'], inputs['m2_im'])}")
            lines.append("let add_c = ca.add(cb)?")
            lines.append("let sub_c = ca.sub(cb)?")
            lines.append("let mul_c = ca.mul(cb)?")
            lines.append("let div_c = ca.div(cb)?")
            lines.append("let conj_a = ca.conj()")
            lines.append("let abs_a = ca.abs()")
            lines.append("let angle_a = ca.angle()")
            lines.append("let tr_m1 = cm1.transpose()")
            lines.append(f"let rs_add = add_c.reshape([{rs_lit}])?")
            lines.append("let mm_c = cm1.matmul_2d(cm2)?")
            lines.append("let sa = add_c.sum_all()")
            lines.append(f"let sax1 = add_c.sum_axis({sum_ax}u64, {kd_lit})?")
            lines.append("let add_re = add_c.real(); let add_im = add_c.imag()")
            lines.append("let sub_re = sub_c.real(); let sub_im = sub_c.imag()")
            lines.append("let mul_re = mul_c.real(); let mul_im = mul_c.imag()")
            lines.append("let div_re = div_c.real(); let div_im = div_c.imag()")
            lines.append("let conj_re = conj_a.real(); let conj_im = conj_a.imag()")
            lines.append("let transpose_re = tr_m1.real(); let transpose_im = tr_m1.imag()")
            lines.append("let reshape_re = rs_add.real(); let reshape_im = rs_add.imag()")
            lines.append("let matmul_re = mm_c.real(); let matmul_im = mm_c.imag()")
            lines.append("let sum_all_re = sa.0; let sum_all_im = sa.1")
            lines.append("let sum_axis1_re = sax1.real(); let sum_axis1_im = sax1.imag()")
            outputs += [
                ("add_re", "add_re", "jndarray"),
                ("add_im", "add_im", "jndarray"),
                ("sub_re", "sub_re", "jndarray"),
                ("sub_im", "sub_im", "jndarray"),
                ("mul_re", "mul_re", "jndarray"),
                ("mul_im", "mul_im", "jndarray"),
                ("div_re", "div_re", "jndarray"),
                ("div_im", "div_im", "jndarray"),
                ("conj_re", "conj_re", "jndarray"),
                ("conj_im", "conj_im", "jndarray"),
                ("abs_a", "abs_a", "jndarray"),
                ("angle_a", "angle_a", "jndarray"),
                ("transpose_re", "transpose_re", "jndarray"),
                ("transpose_im", "transpose_im", "jndarray"),
                ("reshape_re", "reshape_re", "jndarray"),
                ("reshape_im", "reshape_im", "jndarray"),
                ("matmul_re", "matmul_re", "jndarray"),
                ("matmul_im", "matmul_im", "jndarray"),
                ("sum_all_re", "sum_all_re", "jf64"),
                ("sum_all_im", "sum_all_im", "jf64"),
                ("sum_axis1_re", "sum_axis1_re", "jndarray"),
                ("sum_axis1_im", "sum_axis1_im", "jndarray"),
            ]
        elif op in ("gemm_transpose_blis_tile", "gemm_transpose_blis_panel"):
            sr0 = int(opts["seam_r0"])
            sc0 = int(opts["seam_c0"])
            pt = int(opts["patch"])
            atr0 = int(opts.get("at_r0", sc0))
            atc0 = int(opts.get("at_c0", sr0))
            lines.append(f"let (a64, b64) = build_blis_pair_f64({v['u_m']}, {v['u_k']}, {v['v_n']})?")
            lines.append("let a32 = array_to_f32(a64)?")
            lines.append("let b32 = array_to_f32(b64)?")
            lines.append("let c64 = a64.matmul(b64)?")
            lines.append("let c64_par = provide { std.tasks.Tasks.Deterministic } { bml.parallel.matmul_par(a64, b64)? }")
            lines.append("assert_arrays_bits_eq(c64, c64_par)?")
            lines.append("let c32_raw = a32.matmul(b32)?")
            lines.append("let c32 = array_to_f64(c32_raw)?")
            lines.append("let at64 = a64.transpose()")
            lines.append("let c64_row_sums = c64.sum_axis1()")
            lines.append("let c64_col_sums = c64.sum_axis0()")
            lines.append(f"let c64_seam = submatrix_f64(c64, {sr0}u64, {sc0}u64, {pt}u64, {pt}u64)?")
            lines.append("let c32_row_sums = c32.sum_axis1()")
            lines.append("let c32_col_sums = c32.sum_axis0()")
            lines.append(f"let c32_seam = submatrix_f64(c32, {sr0}u64, {sc0}u64, {pt}u64, {pt}u64)?")
            lines.append(f"let at64_seam = submatrix_f64(at64, {atr0}u64, {atc0}u64, {pt}u64, {pt}u64)?")
            if op == "gemm_transpose_blis_tile":
                outputs += [
                    ("c64_row_sums", "c64_row_sums", "jvec_f64"),
                    ("c64_col_sums", "c64_col_sums", "jvec_f64"),
                    ("c64_seam_9x9", "c64_seam", "jarray"),
                    ("c32_row_sums", "c32_row_sums", "jvec_f64"),
                    ("c32_col_sums", "c32_col_sums", "jvec_f64"),
                    ("c32_seam_9x9", "c32_seam", "jarray"),
                    ("at64_seam_9x9", "at64_seam", "jarray"),
                ]
            else:
                lines.append("let c64_frobenius = bml.linalg.frobenius_norm(c64)?")
                outputs += [
                    ("c64_row_sums", "c64_row_sums", "jvec_f64"),
                    ("c64_col_sums", "c64_col_sums", "jvec_f64"),
                    ("c64_seam_12x12", "c64_seam", "jarray"),
                    ("c64_frobenius", "c64_frobenius", "jf64"),
                    ("c32_row_sums", "c32_row_sums", "jvec_f64"),
                    ("c32_col_sums", "c32_col_sums", "jvec_f64"),
                    ("c32_seam_12x12", "c32_seam", "jarray"),
                    ("at64_seam_12x12", "at64_seam", "jarray"),
                ]
        elif op == "ieee754_nonfinite_exact":
            lines.append(f"let quot_f64 = {v['num']}.div({v['den']})?")
            lines.append(f"let exp_f64 = {v['exp_in64']}.exp()")
            lines.append(f"let exp_f32 = {v['exp_in32']}.exp()")
            outputs += [
                ("quot_f64", "quot_f64", "jarray"),
                ("exp_f64", "exp_f64", "jarray"),
                ("exp_f32", "exp_f32", "jarray"),
            ]
        elif op == "nonfinite_div_exp_masks":
            lines.append(f"let quot64 = {v['a64']}.div({v['b64']})?")
            lines.append("let exp64 = quot64.exp()")
            lines.append(f"let quot32 = {v['a32']}.div({v['b32']})?")
            lines.append(f"let exp32 = {v['a32']}.exp()")
            outputs += [
                ("quot64", "quot64", "jarray"),
                ("exp64", "exp64", "jarray"),
                ("quot32", "quot32", "jarray"),
                ("exp32", "exp32", "jarray"),
            ]
        elif op == "error_ndarray_reshape":
            tsh = ", ".join(f"{int(d)}u64" for d in opts["target_shape"])
            lines.append(f"let nd = {ndarray_expr(inputs['a'])}")
            lines.append(f"let _ = nd.reshape([{tsh}])?")
        elif op == "error_array_oob":
            rr = int(opts["row"])
            cc = int(opts["col"])
            lines.append(f"let _ = {v['a']}.get({rr}u64, {cc}u64)?")
        elif op == "npy_npz_roundtrip":
            lines.append(f"let b_f64 = hex_to_bytes({json.dumps(str(inputs['f64_c_hex']))})?")
            lines.append(f"let b_f32 = hex_to_bytes({json.dumps(str(inputs['f32_f_hex']))})?")
            lines.append(f"let b_i64 = hex_to_bytes({json.dumps(str(inputs['i64_1d_hex']))})?")
            lines.append(f"let b_bool = hex_to_bytes({json.dumps(str(inputs['bool_1d_hex']))})?")
            lines.append(f"let b_npz = hex_to_bytes({json.dumps(str(inputs['npz_hex']))})?")
            lines.append("let a_f64 = bml.array.decode_npy(b_f64.view_of())?")
            lines.append("let a_f32 = bml.array.decode_npy(b_f32.view_of())?")
            lines.append("let a_i64 = bml.array.decode_npy(b_i64.view_of())?")
            lines.append("let a_bool = bml.array.decode_npy(b_bool.view_of())?")
            lines.append("let npz_e = bml.array.decode_npz(b_npz.view_of())?")
            lines.append("let rt_ok = (bml.array.decode_npy(bml.array.encode_npy(a_f64)?.view_of())? == a_f64)")
            lines.append("    && (bml.array.decode_npy(bml.array.encode_npy(a_f32)?.view_of())? == a_f32)")
            lines.append("    && (bml.array.decode_npy(bml.array.encode_npy(a_i64)?.view_of())? == a_i64)")
            lines.append("    && (bml.array.decode_npy(bml.array.encode_npy(a_bool)?.view_of())? == a_bool)")
            lines.append("    && (bml.array.decode_npz(bml.array.encode_npz(npz_e.view_of())?.view_of())? == npz_e)")
            lines.append("let roundtrip_ok: u64 = if rt_ok { 1u64 } else { 0u64 }")
            lines.append("let f64_c = a_f64.to_ndarray()?")
            lines.append("let f32_raw = a_f32.to_f32_ndarray()?")
            lines.append("let f32_as_f64: Vec<f64> = []")
            lines.append("for xv in f32_raw.to_f32_vec() { f32_as_f64.push(xv.to_f64()) }")
            lines.append("let f32_f = bml.array.NdArray.from_f64(f32_raw.shape(), f32_as_f64)?")
            lines.append("let i64_nd = a_i64.to_i64_ndarray()?")
            lines.append("let i64_as_f64: Vec<f64> = []")
            lines.append("for iv in i64_nd.to_vec() { i64_as_f64.push(iv.to_f64()) }")
            lines.append("let i64_1d = bml.array.Vector.from_f64(i64_as_f64)")
            lines.append("let bool_nd = a_bool.to_bool_ndarray()?")
            lines.append("let bool_as_f64: Vec<f64> = []")
            lines.append("for bv in bool_nd.to_vec() { bool_as_f64.push(if bv { 1.0f64 } else { 0.0f64 }) }")
            lines.append("let bool_1d = bml.array.Vector.from_f64(bool_as_f64)")
            lines.append("let npz_a_nd = bml.array.NdArray.from_f64([1u64], [0.0f64])?")
            lines.append("let npz_b_v: Vec<f64> = []")
            lines.append("for idx_e in 0..npz_e.len() {")
            lines.append("    if npz_e[idx_e].name == \"alpha\" { npz_a_nd = npz_e[idx_e].array.to_ndarray()? }")
            lines.append("    if npz_e[idx_e].name == \"beta\" {")
            lines.append("        let bi = npz_e[idx_e].array.to_i64_ndarray()?")
            lines.append("        for iv in bi.to_vec() { npz_b_v.push(iv.to_f64()) }")
            lines.append("    }")
            lines.append("}")
            lines.append("let npz_b = bml.array.Vector.from_f64(npz_b_v)")
            outputs += [
                ("f64_c", "f64_c", "jndarray"),
                ("f32_f", "f32_f", "jndarray"),
                ("i64_1d", "i64_1d", "jvec_i64"),
                ("bool_1d", "bool_1d", "jvec_i64"),
                ("npz_a", "npz_a_nd", "jndarray"),
                ("npz_b", "npz_b", "jvec_i64"),
                ("roundtrip_ok", "roundtrip_ok", "ju64"),
            ]
        else:
            a = v["a"]
            if op in ("add", "sub", "mul", "div"):
                b = v["b"]
                lines.append(f"let out = {a}.{op}({b})?")
                outputs.append(("out", "out", "jarray"))
            elif op == "matmul":
                lines.append(f"let out = {a}.matmul({v['b']})?")
                outputs.append(("out", "out", "jarray"))
            elif op == "matvec":
                lines.append(f"let out = {a}.matvec({v['x']})?")
                outputs.append(("out", "out", "jvec_f64"))
            elif op == "transpose":
                lines.append(f"let out = {a}.transpose()")
                outputs.append(("out", "out", "jarray"))
            elif op in ("sum", "mean"):
                axis = opts.get("axis")
                keepdims = bool(opts.get("keepdims", False))
                call = "sum" if op == "sum" else "mean"
                fail = "" if op == "sum" else "?"
                if axis is None and not keepdims:
                    lines.append(f"let out = {a}.{call}(){fail}")
                    outputs.append(("out", "out", "jf64"))
                elif axis is None and keepdims:
                    lines.append(f"let val = {a}.{call}(){fail}")
                    lines.append("let out = bml.array.Array.from_f64(1u64, 1u64, [val])?")
                    outputs.append(("out", "out", "jarray"))
                elif axis == 0 and not keepdims:
                    lines.append(f"let out = {a}.{call}_axis0(){fail}")
                    outputs.append(("out", "out", "jvec_f64"))
                elif axis == 1 and not keepdims:
                    lines.append(f"let out = {a}.{call}_axis1(){fail}")
                    outputs.append(("out", "out", "jvec_f64"))
                elif axis == 1 and keepdims:
                    lines.append(f"let out = {a}.{call}_axis1(){fail}")
                    outputs.append(("out", "out", "jcolumn_f64"))
                else:
                    raise ValueError(f"unsupported reduction options {opts} in {fid}")
            else:
                raise ValueError(f"unsupported array operation {op} in {fid}")
    elif module == "preprocessing":
        x = v["X"]
        wm = "true" if opts.get("with_mean", True) else "false"
        ws = "true" if opts.get("with_std", True) else "false"
        lines.append(f"let model = bml.ml.StandardScaler {{ with_mean: {wm}, with_std: {ws} }}")
        lines.append(f"let fitted = model.fit({x})?")
        lines.append(f"let transformed = fitted.transform({x})?")
        lines.append("let inv = fitted.inverse_transform(transformed)?")
        lines.append("let mean = fitted.mean()")
        lines.append("let scale = fitted.scale()")
        lines.append(f"let col_mean = {x}.mean_axis0()?")
        lines.append("let var_values: Vec<f64> = []")
        lines.append(f"for j in 0..{x}.cols() {{")
        lines.append("    let acc: f64 = 0.0")
        lines.append(f"    for i in 0..{x}.rows() {{")
        lines.append(f"        let d = ({x}.get(i, j)?) - col_mean.get(j)?")
        lines.append("        acc += d * d")
        lines.append("    }")
        lines.append(f"    var_values.push(acc / ({x}.rows().to_f64()))")
        lines.append("}")
        lines.append("let var = bml.array.Vector.from_f64(var_values)")
        outputs += [
            ("mean", "mean", "jvec_f64"),
            ("var", "var", "jvec_f64"),
            ("scale", "scale", "jvec_f64"),
            ("transform", "transformed", "jarray"),
            ("inverse_transform", "inv", "jarray"),
        ]
    elif module == "linear":
        x, y = v["X"], v["y"]
        fi = "true" if opts.get("fit_intercept", True) else "false"
        if op == "linear_regression":
            lines.append(f"let model = bml.ml.LinearRegression {{ fit_intercept: {fi} }}")
        elif op == "ridge":
            alpha = flit(float(opts["alpha"]), "f64")
            lines.append(f"let model = bml.ml.Ridge {{ alpha: {alpha}, fit_intercept: {fi} }}")
        else:
            raise ValueError(f"unsupported linear operation {op}")
        lines.append(f"let fitted = model.fit({x}, {y})?")
        lines.append("let coef = fitted.coefficients()")
        lines.append("let intercept = fitted.intercept()")
        lines.append(f"let predict = fitted.predict({x})?")
        lines.append(f"let score = fitted.score({x}, {y})?")
        outputs += [
            ("coef", "coef", "jvec_f64"),
            ("intercept", "intercept", "jf64"),
            ("predict", "predict", "jvec_f64"),
            ("score", "score", "jf64"),
        ]
    elif module == "logistic":
        x, y = v["X"], v["y"]
        c = flit(float(opts["C"]), "f64")
        fi = "true" if opts.get("fit_intercept", True) else "false"
        tol = flit(float(opts.get("tol", 1e-10)), "f64")
        max_iter = int(opts.get("max_iter", 1000))
        lines.append(
            f"let model = bml.ml.LogisticRegression {{ C: {c}, fit_intercept: {fi}, max_iter: {max_iter}u64, tol: {tol} }}"
        )
        lines.append(f"let fitted = model.fit({x}, {y})?")
        lines.append("let classes = fitted.classes()")
        lines.append("let coef = fitted.coefficients()")
        lines.append("let intercept = fitted.intercept()")
        lines.append(f"let decision = fitted.decision_function({x})?")
        lines.append(f"let proba = fitted.predict_proba({x})?")
        lines.append(f"let predict = fitted.predict({x})?")
        lines.append(f"let score = fitted.score({x}, {y})?")
        outputs += [
            ("classes", "classes", "jvec_i64"),
            ("coef", "coef", "jrow_matrix_f64"),
            ("intercept", "intercept", "jsingleton_f64"),
            ("decision_function", "decision", "jvec_f64"),
            ("predict_proba", "proba", "jarray"),
            ("predict", "predict", "jvec_i64"),
            ("score", "score", "jf64"),
        ]
    elif module == "metrics":
        yt, yp = v["y_true"], v["y_pred"]
        fn = {"accuracy_score": "accuracy_score", "mean_squared_error": "mean_squared_error", "r2_score": "r2_score"}[op]
        lines.append(f"let score = bml.ml.{fn}({yt}, {yp})?")
        outputs.append(("score", "score", "jf64"))
    elif module == "selection":
        x, y = v["X"], v["y"]
        ts = flit(float(opts.get("test_size", 0.25)), "f64")
        sh = "true" if opts.get("shuffle", False) else "false"
        lines.append(f"let split = bml.ml.train_test_split({x}, {y}, {ts}, {sh}, 0u64)?")
        outputs += [
            ("X_train", "split.x_train", "jarray"),
            ("X_test", "split.x_test", "jarray"),
            ("y_train", "split.y_train", "jvec_i64"),
            ("y_test", "split.y_test", "jvec_i64"),
        ]
    elif module == "pipeline":
        if op == "pipeline_scaler_transformer_only":
            xt, xe = v["X_train"], v["X_eval"]
            lines.append("let stages: Vec<bml.ml.Stage> = [bml.ml.Stage.Scaler(bml.ml.StandardScaler {})]")
            lines.append("let pipe = bml.ml.Pipeline.new(stages)")
            lines.append(f"let fp_before = pipe.fit_unsupervised({xt})?")
            lines.append(f"let before_eval = fp_before.transform({xe})?")
            lines.append("let bytes = fp_before.to_bytes()")
            lines.append("let fp = bml.ml.FittedPipeline.from_bytes(bytes)?")
            lines.append(f"let transform_train = fp.transform({xt})?")
            lines.append(f"let transform_eval = fp.transform({xe})?")
            lines.append("assert_arrays_bits_eq(before_eval, transform_eval)?")
            lines.append("let scaler_mean = fp.scaler_mean()?")
            lines.append("let scaler_scale = fp.scaler_scale()?")
            outputs += [
                ("scaler_mean", "scaler_mean", "jvec_f64"),
                ("scaler_scale", "scaler_scale", "jvec_f64"),
                ("transform_train", "transform_train", "jarray"),
                ("transform_eval", "transform_eval", "jarray"),
            ]
        else:
            xt, yt, xe, ye = v["X_train"], v["y_train"], v["X_eval"], v["y_eval"]
            lines.append("let stages: Vec<bml.ml.Stage> = []")
            lines.append("stages.push(bml.ml.Stage.Scaler(bml.ml.StandardScaler {}))")
            if op == "pipeline_scaler_logistic":
                c = flit(float(opts["model"]["C"]), "f64")
                tol = flit(float(opts["model"].get("tol", 1e-10)), "f64")
                mi = int(opts["model"].get("max_iter", 1000))
                lines.append(
                    f"stages.push(bml.ml.Stage.Logistic(bml.ml.LogisticRegression {{ C: {c}, fit_intercept: true, max_iter: {mi}u64, tol: {tol} }}))"
                )
                lines.append("let pipe = bml.ml.Pipeline.new(stages)")
                lines.append(f"let fp_before = pipe.fit({xt}, {yt})?")
                lines.append("let before_pred = fp_before.predict(" + xe + ")?")
                lines.append("let bytes = fp_before.to_bytes()")
                lines.append("let fp = bml.ml.FittedPipeline.from_bytes(bytes)?")
                lines.append(f"let predict = fp.predict({xe})?")
                lines.append("let identical = predict.len() == before_pred.len()")
                lines.append("for i in 0..predict.len() {")
                lines.append("    if std.f64.to_bits(predict.get(i)?) != std.f64.to_bits(before_pred.get(i)?) { identical = false }")
                lines.append("}")
                lines.append("if !identical { fail bml.core.Error.InvalidConfig { code: 900 } }")
                lines.append("let scaler_mean = fp.scaler_mean()?")
                lines.append("let scaler_scale = fp.scaler_scale()?")
                lines.append("let coef = fp.coefficients()?")
                lines.append("let intercept = fp.intercept()?")
                lines.append(f"let decision = fp.decision_function({xe})?")
                lines.append(f"let proba = fp.predict_proba({xe})?")
                lines.append(f"let score = fp.score({xe}, {ye})?")
                outputs += [
                    ("scaler_mean", "scaler_mean", "jvec_f64"),
                    ("scaler_scale", "scaler_scale", "jvec_f64"),
                    ("coef", "coef", "jrow_matrix_f64"),
                    ("intercept", "intercept", "jsingleton_f64"),
                    ("decision_function", "decision", "jvec_f64"),
                    ("predict_proba", "proba", "jarray"),
                    ("predict", "predict", "jvec_i64"),
                    ("score", "score", "jf64"),
                ]
            elif op == "pipeline_scaler_ridge":
                alpha = flit(float(opts["model"]["alpha"]), "f64")
                lines.append(f"stages.push(bml.ml.Stage.Ridge(bml.ml.Ridge {{ alpha: {alpha}, fit_intercept: true }}))")
                lines.append("let pipe = bml.ml.Pipeline.new(stages)")
                lines.append(f"let fp_before = pipe.fit({xt}, {yt})?")
                lines.append("let before_pred = fp_before.predict(" + xe + ")?")
                lines.append("let bytes = fp_before.to_bytes()")
                lines.append("let fp = bml.ml.FittedPipeline.from_bytes(bytes)?")
                lines.append(f"let predict = fp.predict({xe})?")
                lines.append("let identical = predict.len() == before_pred.len()")
                lines.append("for i in 0..predict.len() {")
                lines.append("    if std.f64.to_bits(predict.get(i)?) != std.f64.to_bits(before_pred.get(i)?) { identical = false }")
                lines.append("}")
                lines.append("if !identical { fail bml.core.Error.InvalidConfig { code: 900 } }")
                lines.append("let scaler_mean = fp.scaler_mean()?")
                lines.append("let scaler_scale = fp.scaler_scale()?")
                lines.append("let coef = fp.coefficients()?")
                lines.append("let intercept = fp.intercept()?")
                lines.append(f"let score = fp.score({xe}, {ye})?")
                outputs += [
                    ("scaler_mean", "scaler_mean", "jvec_f64"),
                    ("scaler_scale", "scaler_scale", "jvec_f64"),
                    ("coef", "coef", "jvec_f64"),
                    ("intercept", "intercept", "jf64"),
                    ("predict", "predict", "jvec_f64"),
                    ("score", "score", "jf64"),
                ]
            else:
                raise ValueError(f"unsupported pipeline operation {op}")
    elif module == "linalg":
        a = v.get("a", v.get("X"))
        if op == "solve":
            lines.append(f"let x = bml.linalg.solve({a}, {v['b']})?")
            outputs.append(("x", "x", "jvec_f64"))
        elif op == "solve_matrix":
            lines.append(f"let x = bml.linalg.solve_matrix({a}, {v['b']})?")
            outputs.append(("x", "x", "jarray"))
        elif op == "inv":
            lines.append(f"let inv = bml.linalg.inv({a})?")
            outputs.append(("inv", "inv", "jarray"))
        elif op == "det":
            lines.append(f"let det = bml.linalg.det({a})?")
            outputs.append(("det", "det", "jf64"))
        elif op == "cholesky":
            lines.append(f"let l = bml.linalg.cholesky({a})?")
            outputs.append(("l", "l", "jarray"))
        elif op == "svd_singular_values":
            lines.append(f"let fact = bml.linalg.svd({a})?")
            lines.append("let s = fact.s")
            outputs.append(("s", "s", "jvec_f64"))
        elif op == "eigh_values":
            lines.append(f"let fact = bml.linalg.eigh({a})?")
            lines.append("let values = fact.values")
            outputs.append(("values", "values", "jvec_f64"))
        elif op == "eigh_generalized":
            lines.append(f"let res = bml.linalg.eigh_generalized({v['a']}, {v['b']})?")
            outputs += [
                ("values", "res.values", "jvec_f64"),
                ("vectors", "res.vectors", "jarray"),
            ]
        elif op == "norms":
            lines.append(f"let frobenius = bml.linalg.frobenius_norm({a})?")
            lines.append(f"let one_norm = bml.linalg.matrix_1_norm({a})?")
            lines.append(f"let inf_norm = bml.linalg.matrix_inf_norm({a})?")
            lines.append(f"let cond_2 = bml.linalg.cond_2({a})?")
            outputs += [
                ("frobenius", "frobenius", "jf64"),
                ("one_norm", "one_norm", "jf64"),
                ("inf_norm", "inf_norm", "jf64"),
                ("cond_2", "cond_2", "jf64"),
            ]
        elif op == "lstsq_overdetermined":
            lines.append(f"let r1 = bml.linalg.lstsq({a}, {v['b']})?")
            lines.append(f"let r2 = bml.linalg.lstsq_matrix({a}, {v['b_mat']})?")
            outputs += [
                ("solution", "r1.solution", "jvec_f64"),
                ("residuals", "r1.residuals", "jvec_f64"),
                ("rank", "r1.rank", "ju64"),
                ("singular_values", "r1.singular_values", "jvec_f64"),
                ("mat_solution", "r2.solution", "jarray"),
                ("mat_residuals", "r2.residuals", "jvec_f64"),
                ("mat_rank", "r2.rank", "ju64"),
            ]
        elif op == "lstsq_pinv_rank":
            rc = flit(float(opts["rcond"]), "f64")
            tl = flit(float(opts["tol"]), "f64")
            lines.append(f"let rd = bml.linalg.lstsq_rcond({v['a_def']}, {v['b_def']}, {rc})?")
            lines.append("let res_len = rd.residuals.len()")
            lines.append(f"let p_def = bml.linalg.pinv({v['a_def']}, {rc})?")
            lines.append(f"let p_wide = bml.linalg.pinv({v['a_wide']}, {rc})?")
            lines.append(f"let rnk0 = bml.linalg.matrix_rank({v['a_def']}, 0.0f64)?")
            lines.append(f"let rnkt = bml.linalg.matrix_rank({v['a_def']}, {tl})?")
            outputs += [
                ("solution_def", "rd.solution", "jvec_f64"),
                ("residuals_len", "res_len", "ju64"),
                ("rank_def", "rd.rank", "ju64"),
                ("pinv_def", "p_def", "jarray"),
                ("pinv_wide", "p_wide", "jarray"),
                ("rank_default", "rnk0", "ju64"),
                ("rank_tol", "rnkt", "ju64"),
            ]
        elif op == "lu_factor":
            lines.append(f"let (perm_sq, l_sq, u_sq) = bml.linalg.lu({v['a_sq']})?")
            lines.append("let p_sq = bml.linalg.perm_matrix(perm_sq)?")
            lines.append(f"let (perm_tall, l_tall, u_tall) = bml.linalg.lu({v['a_tall']})?")
            lines.append("let p_tall = bml.linalg.perm_matrix(perm_tall)?")
            lines.append(f"let (perm_wide, l_wide, u_wide) = bml.linalg.lu({v['a_wide']})?")
            lines.append("let p_wide = bml.linalg.perm_matrix(perm_wide)?")
            outputs += [
                ("p_sq", "p_sq", "jarray"),
                ("l_sq", "l_sq", "jarray"),
                ("u_sq", "u_sq", "jarray"),
                ("p_tall", "p_tall", "jarray"),
                ("l_tall", "l_tall", "jarray"),
                ("u_tall", "u_tall", "jarray"),
                ("p_wide", "p_wide", "jarray"),
                ("l_wide", "l_wide", "jarray"),
                ("u_wide", "u_wide", "jarray"),
            ]
        elif op == "eig_values":
            lines.append(f"let pairs = bml.linalg.eig({a})?")
            lines.append("let re_v: Vec<f64> = []")
            lines.append("let im_v: Vec<f64> = []")
            lines.append("for p in pairs { re_v.push(p.0); im_v.push(p.1) }")
            lines.append("let eig_re = bml.array.Vector.from_f64(re_v)")
            lines.append("let eig_im = bml.array.Vector.from_f64(im_v)")
            outputs += [
                ("eig_re", "eig_re", "jvec_f64"),
                ("eig_im", "eig_im", "jvec_f64"),
            ]
        elif op == "expm":
            lines.append(f"let expm_small = bml.linalg.expm({v['a_small']})?")
            lines.append(f"let expm_large = bml.linalg.expm({v['a_large']})?")
            outputs += [
                ("expm_small", "expm_small", "jarray"),
                ("expm_large", "expm_large", "jarray"),
            ]
        elif op == "sqrtm_and_logm":
            lines.append(f"let sqrtm_spd = bml.linalg.sqrtm({v['a_spd']})?")
            lines.append(f"let logm_spd = bml.linalg.logm({v['a_spd']})?")
            lines.append(f"let sqrtm_nonsym = bml.linalg.sqrtm({v['a_nonsym']})?")
            lines.append(f"let logm_nonsym = bml.linalg.logm({v['a_nonsym']})?")
            outputs += [
                ("sqrtm_spd", "sqrtm_spd", "jarray"),
                ("logm_spd", "logm_spd", "jarray"),
                ("sqrtm_nonsym", "sqrtm_nonsym", "jarray"),
                ("logm_nonsym", "logm_nonsym", "jarray"),
            ]
        elif op == "solve_sylvester":
            lines.append(f"let x_tall = bml.linalg.solve_sylvester({v['a_3x3']}, {v['b_2x2']}, {v['q_3x2']})?")
            lines.append(f"let x_wide = bml.linalg.solve_sylvester({v['a_2x2']}, {v['b_4x4']}, {v['q_2x4']})?")
            outputs += [
                ("x_tall", "x_tall", "jarray"),
                ("x_wide", "x_wide", "jarray"),
            ]
        elif op == "qr_svd_tall_panel":
            sr0 = int(opts["seam_r0"])
            nn = int(opts["n"])
            lines.append(f"let a_tall = build_tall_qr_matrix({v['u_m']}, {v['v_n']})?")
            lines.append("let qr_res = bml.linalg.qr(a_tall)?")
            lines.append("let (q_canon, r_canon) = canonicalize_qr_pos_diag(qr_res.q, qr_res.r)?")
            lines.append(f"let q_seam_12x18 = submatrix_f64(q_canon, {sr0}u64, 0u64, 12u64, {nn}u64)?")
            lines.append("let svd_res = bml.linalg.svd(a_tall)?")
            lines.append(f"let ls_res = bml.linalg.lstsq(a_tall, {v['rhs']})?")
            outputs += [
                ("r_canon", "r_canon", "jarray"),
                ("q_seam_12x18", "q_seam_12x18", "jarray"),
                ("svd_s", "svd_res.s", "jvec_f64"),
                ("lstsq_sol", "ls_res.solution", "jvec_f64"),
                ("rank", "ls_res.rank", "ju64"),
            ]
        elif op == "sqrtm_psd_rank_deficient":
            lines.append(f"let sqrtm_psd = bml.linalg.sqrtm({v['a_psd']})?")
            lines.append(f"let sqrtm_zero = bml.linalg.sqrtm({v['a_zero']})?")
            lines.append(f"let sqrtm_nonsym_r3 = bml.linalg.sqrtm({v['a_nonsym_r3']})?")
            lines.append(f"let sr2 = bml.linalg.sqrtm({v['a_nonsym_r2']})?")
            lines.append("let sqrtm_nonsym_r2_sq = sr2.matmul(sr2)?")
            outputs += [
                ("sqrtm_psd", "sqrtm_psd", "jarray"),
                ("sqrtm_zero", "sqrtm_zero", "jarray"),
                ("sqrtm_nonsym_r3", "sqrtm_nonsym_r3", "jarray"),
                ("sqrtm_nonsym_r2_sq", "sqrtm_nonsym_r2_sq", "jarray"),
            ]
        elif op == "svd_tiny_spectrum":
            t_mid = flit(float(opts["tol_mid"]), "f64")
            t_tiny = flit(float(opts["tol_tiny"]), "f64")
            lines.append(f"let fact = bml.linalg.svd({a})?")
            lines.append(f"let fact_sub = bml.linalg.svd({v['a_sub']})?")
            lines.append("let s = fact.s")
            lines.append("let s_sub = fact_sub.s")
            lines.append("let log10_vals: Vec<f64> = []")
            lines.append("let ln10 = 10.0f64.ln()")
            lines.append("for i in 0..s.len() { log10_vals.push((s.get(i)?).ln() / ln10) }")
            lines.append("let log10_s = bml.array.Vector.from_f64(log10_vals)")
            lines.append(f"let rank_mid = bml.linalg.matrix_rank({a}, {t_mid})?")
            lines.append(f"let rank_tiny = bml.linalg.matrix_rank({a}, {t_tiny})?")
            outputs += [
                ("s", "s", "jvec_f64"),
                ("s_sub", "s_sub", "jvec_f64"),
                ("log10_s", "log10_s", "jvec_f64"),
                ("rank_mid", "rank_mid", "ju64"),
                ("rank_tiny", "rank_tiny", "ju64"),
            ]
        elif op == "qr_square_and_tall":
            lines.append(f"let f_sq = bml.linalg.qr({v['a_sq']})?")
            lines.append("let (q_sq, r_sq) = canonicalize_qr_pos_diag(f_sq.q, f_sq.r)?")
            lines.append("let qtq_sq = q_sq.transpose().matmul(q_sq)?")
            lines.append(f"let f_tl = bml.linalg.qr({v['a_tall']})?")
            lines.append("let (q_tall, r_tall) = canonicalize_qr_pos_diag(f_tl.q, f_tl.r)?")
            lines.append("let recon_tall = q_tall.matmul(r_tall)?")
            outputs += [
                ("q_sq", "q_sq", "jarray"),
                ("r_sq", "r_sq", "jarray"),
                ("qtq_sq", "qtq_sq", "jarray"),
                ("q_tall", "q_tall", "jarray"),
                ("r_tall", "r_tall", "jarray"),
                ("recon_tall", "recon_tall", "jarray"),
            ]
        elif op == "schur_real_6x6":
            lines.append(f"let sc = bml.linalg.schur({a})?")
            lines.append("let recon_a = sc.z.matmul(sc.t)?.matmul(sc.z.transpose())?")
            lines.append("let ztz_eye = sc.z.transpose().matmul(sc.z)?")
            lines.append("let trace_t = matrix_trace_f64(sc.t)?")
            lines.append("let frob_t = bml.linalg.frobenius_norm(sc.t)?")
            lines.append("let quasi_tri_ok = check_schur_quasi_tri(sc.t)?")
            outputs += [
                ("recon_a", "recon_a", "jarray"),
                ("ztz_eye", "ztz_eye", "jarray"),
                ("trace_t", "trace_t", "jf64"),
                ("frob_t", "frob_t", "jf64"),
                ("quasi_tri_ok", "quasi_tri_ok", "ju64"),
            ]
        elif op == "hilbert_ill_conditioned":
            lines.append(f"let sol = bml.linalg.solve({v['h']}, {v['b']})?")
            lines.append(f"let chol = bml.linalg.cholesky({v['h']})?")
            lines.append(f"let cond_2 = bml.linalg.cond_2({v['h']})?")
            outputs += [
                ("sol", "sol", "jvec_f64"),
                ("chol", "chol", "jarray"),
                ("cond_2", "cond_2", "jf64"),
            ]
        elif op == "vandermonde_lstsq":
            rc = flit(float(opts["rcond"]), "f64")
            lines.append(f"let res = bml.linalg.lstsq_rcond({v['v']}, {v['y']}, {rc})?")
            lines.append(f"let sv = bml.linalg.svd({v['v']})?")
            outputs += [
                ("solution", "res.solution", "jvec_f64"),
                ("singular_values", "sv.s", "jvec_f64"),
                ("rank", "res.rank", "ju64"),
            ]
        elif op == "error_cholesky_indefinite":
            lines.append(f"let _ = bml.linalg.cholesky({a})?")
        elif op == "error_inv_nonsquare":
            lines.append(f"let _ = bml.linalg.inv({a})?")
        elif op == "error_schur_nonsquare":
            lines.append(f"let _ = bml.linalg.schur({a})?")
        elif op == "error_qr_wide":
            lines.append(f"let _ = bml.linalg.qr({a})?")
        elif op == "logm_complex_schur_near_singular":
            lines.append(f"let logm_a = bml.linalg.logm({a})?")
            lines.append("let expm_logm_recon = bml.linalg.expm(logm_a)?")
            outputs += [
                ("logm_a", "logm_a", "jarray"),
                ("expm_logm_recon", "expm_logm_recon", "jarray"),
            ]
        elif op == "eigh_householder_10x10":
            lines.append(f"let eig_res = bml.linalg.eigh({a})?")
            lines.append("let recon_a = eigh_reconstruct_sym(eig_res.vectors, eig_res.values)?")
            lines.append("let vtv_eye = eig_res.vectors.transpose().matmul(eig_res.vectors)?")
            outputs += [
                ("values", "eig_res.values", "jvec_f64"),
                ("recon_a", "recon_a", "jarray"),
                ("vtv_eye", "vtv_eye", "jarray"),
            ]
        elif op == "eig_dgebal_vectors_5x5":
            lines.append(f"let bal = bml.linalg.balance({a})?")
            lines.append("let balance_recon = unbalance_similarity(bal.balanced, bal.scale)?")
            lines.append(f"let ge = bml.linalg.eig_vectors({a})?")
            lines.append(f"let (residual_frob, col_norms) = complex_eig_residual_and_norms({a}, ge)?")
            outputs += [
                ("balance_recon", "balance_recon", "jarray"),
                ("values_re", "ge.values_re", "jvec_f64"),
                ("values_im", "ge.values_im", "jvec_f64"),
                ("residual_frob", "residual_frob", "jf64"),
                ("col_norms", "col_norms", "jvec_f64"),
            ]
        else:
            raise ValueError(f"unsupported linalg operation {op}")
    elif module == "sci":
        if op == "sigmoid" or op == "softplus" or op == "gammaln" or op == "normal_pdf" or op == "normal_cdf" or op == "normal_ppf" or op == "normal_logcdf":
            src = v.get("x", v.get("p"))
            fn = {
                "sigmoid": "sigmoid",
                "softplus": "softplus",
                "gammaln": "lgamma",
                "normal_pdf": "normal_pdf",
                "normal_cdf": "normal_cdf",
                "normal_ppf": "normal_ppf",
                "normal_logcdf": "normal_logcdf",
            }[op]
            suffix = "?" if op == "normal_ppf" else ""
            lines.append("let values: Vec<f64> = []")
            lines.append(f"for i in 0..{src}.len() {{")
            lines.append(f"    values.push(bml.sci.{fn}({src}.get(i)?){suffix})")
            lines.append("}")
            lines.append("let out = bml.array.Vector.from_f64(values)")
            outputs.append(("out", "out", "jvec_f64"))
        elif op == "logsumexp":
            lines.append(f"let out = bml.sci.logsumexp({v['v']})")
            outputs.append(("out", "out", "jf64"))
        elif op == "softmax":
            lines.append(f"let out = bml.sci.softmax({v['v']})?")
            outputs.append(("out", "out", "jvec_f64"))
        elif op == "log_softmax":
            lines.append(f"let out = bml.sci.log_softmax({v['v']})?")
            outputs.append(("out", "out", "jvec_f64"))
        elif op == "special_nonfinite_poles":
            lines.append("let ppf_vals: Vec<f64> = []")
            lines.append(f"for i in 0..{v['p']}.len() {{ ppf_vals.push(bml.sci.normal_ppf({v['p']}.get(i)?)?) }}")
            lines.append("let ppf = bml.array.Vector.from_f64(ppf_vals)")
            lines.append("let lg_vals: Vec<f64> = []")
            lines.append(f"for i in 0..{v['x_gamma']}.len() {{ lg_vals.push(bml.sci.lgamma({v['x_gamma']}.get(i)?)) }}")
            lines.append("let lgamma = bml.array.Vector.from_f64(lg_vals)")
            lines.append("let empty_logsumexp = bml.sci.logsumexp(bml.array.Vector.from_f64([]))")
            outputs += [
                ("ppf", "ppf", "jvec_f64"),
                ("lgamma", "lgamma", "jvec_f64"),
                ("empty_logsumexp", "empty_logsumexp", "jf64"),
            ]
        elif op == "quantile":
            qs = opts.get("q", [])
            qlit = ", ".join(flit(float(q), "f64") for q in qs)
            lines.append(f"let qs = [{qlit}]")
            lines.append("let qout: Vec<f64> = []")
            lines.append(f"for q in qs {{ qout.push(bml.sci.quantile({v['v']}, q)?) }}")
            lines.append("let out = bml.array.Vector.from_f64(qout)")
            outputs.append(("out", "out", "jvec_f64"))
        elif op == "describe":
            lines.append(f"let d = bml.sci.describe({v['v']}, 0u64)?")
            outputs += [
                ("count", "d.count.to_i64()", "ji64"),
                ("mean", "d.mean", "jf64"),
                ("variance", "d.variance", "jf64"),
                ("std", "d.std", "jf64"),
                ("min", "d.min", "jf64"),
                ("q1", "d.q1", "jf64"),
                ("median", "d.median", "jf64"),
                ("q3", "d.q3", "jf64"),
                ("max", "d.max", "jf64"),
            ]
        elif op == "cov_corr":
            lines.append(f"let covariance = bml.sci.covariance({v['x']}, {v['y']}, 1u64)?")
            lines.append(f"let correlation = bml.sci.correlation({v['x']}, {v['y']})?")
            outputs += [("covariance", "covariance", "jf64"), ("correlation", "correlation", "jf64")]
        elif op == "csr_from_coo":
            rows = int(opts["rows"])
            cols = int(opts["cols"])
            r_lit = ", ".join(f"{int(x)}u64" for x in inputs["row_idx"]["data"])
            c_lit = ", ".join(f"{int(x)}u64" for x in inputs["col_idx"]["data"])
            v_lit = ", ".join(flit(float(x), "f64") for x in inputs["values"]["data"])
            lines.append(f"let csr = bml.sci.Csr.from_coo({rows}u64, {cols}u64, [{r_lit}], [{c_lit}], [{v_lit}])?")
            lines.append("let nnz = csr.nnz()")
            lines.append("let indptr = csr.indptr()")
            lines.append("let indices = csr.indices()")
            lines.append("let data_vec = bml.array.Vector.from_f64(csr.data())")
            lines.append("let dense = csr.to_dense()?")
            lines.append("let diagonal = csr.diagonal()?")
            lines.append("let data_sum = dense.sum()")
            outputs += [
                ("nnz", "nnz", "ju64"),
                ("indptr", "indptr", "jvec_u64"),
                ("indices", "indices", "jvec_u64"),
                ("data", "data_vec", "jvec_f64"),
                ("dense", "dense", "jarray"),
                ("diagonal", "diagonal", "jvec_f64"),
                ("data_sum", "data_sum", "jf64"),
            ]
        elif op == "csr_matvec_matmat":
            lines.append(f"let csr = bml.sci.Csr.from_dense({v['a']})")
            lines.append("let nnz = csr.nnz()")
            lines.append(f"let matvec = csr.matvec({v['x']})?")
            lines.append(f"let matmat = csr.matmat({v['b']})?")
            outputs += [
                ("nnz", "nnz", "ju64"),
                ("matvec", "matvec", "jvec_f64"),
                ("matmat", "matmat", "jarray"),
            ]
        elif op == "csr_transpose_arith":
            sc = flit(float(opts["scale"]), "f64")
            lines.append(f"let ca = bml.sci.Csr.from_dense({v['a']})")
            lines.append(f"let cb = bml.sci.Csr.from_dense({v['b']})")
            lines.append("let ct = ca.transpose()?")
            lines.append("let transpose_nnz = ct.nnz()")
            lines.append("let transpose_dense = ct.to_dense()?")
            lines.append("let csum = ca.add(cb)?")
            lines.append("let sum_nnz = csum.nnz()")
            lines.append("let sum_dense = csum.to_dense()?")
            lines.append("let cdiff = ca.sub(cb)?")
            lines.append("let diff_nnz = cdiff.nnz()")
            lines.append("let diff_dense = cdiff.to_dense()?")
            lines.append(f"let scaled_dense = ca.scale({sc})?.to_dense()?")
            lines.append("let total_sum = sum_dense.sum()")
            outputs += [
                ("transpose_nnz", "transpose_nnz", "ju64"),
                ("transpose_dense", "transpose_dense", "jarray"),
                ("sum_nnz", "sum_nnz", "ju64"),
                ("sum_dense", "sum_dense", "jarray"),
                ("diff_nnz", "diff_nnz", "ju64"),
                ("diff_dense", "diff_dense", "jarray"),
                ("scaled_dense", "scaled_dense", "jarray"),
                ("total_sum", "total_sum", "jf64"),
            ]
        elif op == "csr_solve_cg":
            tol = flit(float(opts["tol"]), "f64")
            mi = int(opts["max_iter"])
            lines.append(f"let csr = bml.sci.Csr.from_dense({v['a']})")
            lines.append(f"let cg_out = bml.sci.solve_cg(csr, {v['b']}, .None, {tol}, {mi}u64)?")
            lines.append("let x = cg_out.0")
            outputs.append(("x", "x", "jvec_f64"))
        elif op == "fft_real":
            n_sig = len(inputs["v"]["data"])
            n_rfft = n_sig // 2 + 1
            lines.append(f"let bins = bml.sci.fft({v['v']})?")
            lines.append("let re_vals: Vec<f64> = []")
            lines.append("let im_vals: Vec<f64> = []")
            lines.append("for z in bins { re_vals.push(z.re); im_vals.push(z.im) }")
            lines.append("let rre_vals: Vec<f64> = []")
            lines.append("let rim_vals: Vec<f64> = []")
            lines.append(f"for k in 0..{n_rfft}u64 {{ rre_vals.push(bins[k].re); rim_vals.push(bins[k].im) }}")
            lines.append("let fft_re = bml.array.Vector.from_f64(re_vals)")
            lines.append("let fft_im = bml.array.Vector.from_f64(im_vals)")
            lines.append("let rfft_re = bml.array.Vector.from_f64(rre_vals)")
            lines.append("let rfft_im = bml.array.Vector.from_f64(rim_vals)")
            lines.append(f"let magnitudes = bml.sci.fft_magnitudes({v['v']})?")
            lines.append("let ifft_roundtrip = bml.sci.ifft_real(bins)?")
            outputs += [
                ("fft_re", "fft_re", "jvec_f64"),
                ("fft_im", "fft_im", "jvec_f64"),
                ("rfft_re", "rfft_re", "jvec_f64"),
                ("rfft_im", "rfft_im", "jvec_f64"),
                ("magnitudes", "magnitudes", "jvec_f64"),
                ("ifft_roundtrip", "ifft_roundtrip", "jvec_f64"),
            ]
        elif op == "fft_complex":
            lines.append("let cz: Vec<bml.sci.Complex> = []")
            lines.append(f"for i in 0..{v['re']}.len() {{ cz.push(bml.sci.Complex.new({v['re']}.get(i)?, {v['im']}.get(i)?)) }}")
            lines.append("let fwd = bml.sci.fft_complex(cz)?")
            lines.append("let inv = bml.sci.ifft_complex(cz)?")
            lines.append("let fre: Vec<f64> = []")
            lines.append("let fim: Vec<f64> = []")
            lines.append("for z in fwd { fre.push(z.re); fim.push(z.im) }")
            lines.append("let ire: Vec<f64> = []")
            lines.append("let iim: Vec<f64> = []")
            lines.append("for z in inv { ire.push(z.re); iim.push(z.im) }")
            lines.append("let fft_re = bml.array.Vector.from_f64(fre)")
            lines.append("let fft_im = bml.array.Vector.from_f64(fim)")
            lines.append("let ifft_re = bml.array.Vector.from_f64(ire)")
            lines.append("let ifft_im = bml.array.Vector.from_f64(iim)")
            outputs += [
                ("fft_re", "fft_re", "jvec_f64"),
                ("fft_im", "fft_im", "jvec_f64"),
                ("ifft_re", "ifft_re", "jvec_f64"),
                ("ifft_im", "ifft_im", "jvec_f64"),
            ]
        elif op == "convolve":
            lines.append(f"let out = bml.sci.convolve({v['a']}, {v['b']})?")
            outputs.append(("out", "out", "jvec_f64"))
        elif op == "integrate_trapezoid":
            lines.append(f"let integral = bml.sci.integrate_trapezoid({v['x']}, {v['y']})?")
            lines.append(f"let cumulative = bml.sci.cumulative_trapezoid({v['x']}, {v['y']})?")
            outputs += [("integral", "integral", "jf64"), ("cumulative", "cumulative", "jvec_f64")]
        elif op == "integrate_simpson":
            lines.append(f"let integral = bml.sci.integrate_simpson({v['x']}, {v['y']})?")
            outputs.append(("integral", "integral", "jf64"))
        elif op == "interp_linear":
            lines.append(f"let y_new = bml.sci.interp_linear({v['x']}, {v['y']}, {v['x_new']})?")
            outputs.append(("y_new", "y_new", "jvec_f64"))
        elif op == "polyfit_eval":
            deg = int(opts["degree"])
            lines.append(f"let y_new = bml.sci.polyfit_eval({v['x']}, {v['y']}, {deg}u64, {v['x_new']})?")
            outputs.append(("y_new", "y_new", "jvec_f64"))
        elif op == "least_squares":
            lines.append(f"let x = bml.sci.least_squares({v['a']}, {v['b']})?")
            outputs.append(("x", "x", "jvec_f64"))
        elif op == "minimize_scalar_golden":
            obj_name = opts["objective"]
            a_val = flit(float(opts["a"]), "f64")
            b_val = flit(float(opts["b"]), "f64")
            tol = flit(float(opts["tol"]), "f64")
            mi = int(opts["max_iter"])
            if obj_name == "quartic_t4_minus_3t2_plus_t_plus_2":
                lines.append(
                    f"let res = bml.sci.minimize_scalar_golden({{ t => t * t * t * t - 3.0f64 * t * t + t + 2.0f64 }}, {a_val}, {b_val}, {tol}, {mi}u64)?"
                )
            else:
                raise ValueError(f"unsupported golden objective {obj_name}")
            lines.append("let x = res.0")
            lines.append("let fun = res.1")
            outputs += [("x", "x", "jf64"), ("fun", "fun", "jf64")]
        elif op == "nelder_mead":
            obj_name = opts["objective"]
            step = flit(float(opts["step"]), "f64")
            tol = flit(float(opts["tol"]), "f64")
            mi = int(opts["max_iter"])
            if obj_name == "coupled_quadratic_2d":
                lines.append(
                    f"let res = bml.sci.nelder_mead({{ p => let dx = (p.get(0u64) ?? 0.0f64) - 1.5f64; let dy = (p.get(1u64) ?? 0.0f64) + 0.5f64; dx * dx + 2.0f64 * dy * dy + 0.5f64 * dx * dy + 1.25f64 }}, {v['x0']}, {step}, {tol}, {mi}u64)?"
                )
            else:
                raise ValueError(f"unsupported nelder_mead objective {obj_name}")
            lines.append("let x = res.0")
            lines.append("let fun = res.1")
            outputs += [("x", "x", "jvec_f64"), ("fun", "fun", "jf64")]
        elif op == "incomplete_beta_gamma":
            ab = flit(float(opts["a_beta"]), "f64")
            bb = flit(float(opts["b_beta"]), "f64")
            ag = flit(float(opts["a_gamma"]), "f64")
            lines.append("let b_vals: Vec<f64> = []")
            lines.append(f"for i in 0..{v['beta_x']}.len() {{ b_vals.push(bml.sci.betainc({ab}, {bb}, {v['beta_x']}.get(i)?)?) }}")
            lines.append("let gp_vals: Vec<f64> = []")
            lines.append("let gq_vals: Vec<f64> = []")
            lines.append(f"for i in 0..{v['gamma_x']}.len() {{")
            lines.append(f"    let gx = {v['gamma_x']}.get(i)?")
            lines.append(f"    gp_vals.push(bml.sci.gammainc_p({ag}, gx)?)")
            lines.append(f"    gq_vals.push(bml.sci.gammainc_q({ag}, gx)?)")
            lines.append("}")
            lines.append("let betainc = bml.array.Vector.from_f64(b_vals)")
            lines.append("let gammainc_p = bml.array.Vector.from_f64(gp_vals)")
            lines.append("let gammainc_q = bml.array.Vector.from_f64(gq_vals)")
            outputs += [
                ("betainc", "betainc", "jvec_f64"),
                ("gammainc_p", "gammainc_p", "jvec_f64"),
                ("gammainc_q", "gammainc_q", "jvec_f64"),
            ]
        elif op == "student_t_chi2_f_dists":
            dft = flit(float(opts["df_t"]), "f64")
            dfc = flit(float(opts["df_chi2"]), "f64")
            d1 = flit(float(opts["d1"]), "f64")
            d2 = flit(float(opts["d2"]), "f64")
            lines.append("let tp_v: Vec<f64> = []")
            lines.append("let tc_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['t_x']}.len() {{ let tx = {v['t_x']}.get(i)?; tp_v.push(bml.sci.t_pdf(tx, {dft})?); tc_v.push(bml.sci.t_cdf(tx, {dft})?) }}")
            lines.append("let tq_v: Vec<f64> = []")
            lines.append("let cq_v: Vec<f64> = []")
            lines.append("let fq_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['p']}.len() {{ let pv = {v['p']}.get(i)?; tq_v.push(bml.sci.t_ppf(pv, {dft})?); cq_v.push(bml.sci.chi2_ppf(pv, {dfc})?); fq_v.push(bml.sci.f_ppf(pv, {d1}, {d2})?) }}")
            lines.append("let cc_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['chi2_x']}.len() {{ cc_v.push(bml.sci.chi2_cdf({v['chi2_x']}.get(i)?, {dfc})?) }}")
            lines.append("let fc_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['f_x']}.len() {{ fc_v.push(bml.sci.f_cdf({v['f_x']}.get(i)?, {d1}, {d2})?) }}")
            lines.append("let t_pdf = bml.array.Vector.from_f64(tp_v)")
            lines.append("let t_cdf = bml.array.Vector.from_f64(tc_v)")
            lines.append("let t_ppf = bml.array.Vector.from_f64(tq_v)")
            lines.append("let chi2_cdf = bml.array.Vector.from_f64(cc_v)")
            lines.append("let chi2_ppf = bml.array.Vector.from_f64(cq_v)")
            lines.append("let f_cdf = bml.array.Vector.from_f64(fc_v)")
            lines.append("let f_ppf = bml.array.Vector.from_f64(fq_v)")
            outputs += [
                ("t_pdf", "t_pdf", "jvec_f64"),
                ("t_cdf", "t_cdf", "jvec_f64"),
                ("t_ppf", "t_ppf", "jvec_f64"),
                ("chi2_cdf", "chi2_cdf", "jvec_f64"),
                ("chi2_ppf", "chi2_ppf", "jvec_f64"),
                ("f_cdf", "f_cdf", "jvec_f64"),
                ("f_ppf", "f_ppf", "jvec_f64"),
            ]
        elif op == "interp1d_linear_boundaries":
            fv = flit(float(opts["fill_value"]), "f64")
            lines.append(f"let clamp = bml.sci.interp1d_linear({v['x']}, {v['y']}, {v['x_new']}, .Clamp)?")
            lines.append(f"let extrapolate = bml.sci.interp1d_linear({v['x']}, {v['y']}, {v['x_new']}, .Extrapolate)?")
            lines.append(f"let fill = bml.sci.interp1d_linear({v['x']}, {v['y']}, {v['x_new']}, .Fill {{ value: {fv} }})?")
            outputs += [
                ("clamp", "clamp", "jvec_f64"),
                ("extrapolate", "extrapolate", "jvec_f64"),
                ("fill", "fill", "jvec_f64"),
            ]
        elif op == "cubic_spline":
            lines.append(f"let sp_nat = bml.sci.CubicSpline.natural({v['x']}, {v['y']})?")
            lines.append(f"let sp_nak = bml.sci.CubicSpline.not_a_knot({v['x']}, {v['y']})?")
            lines.append(f"let natural_val = sp_nat.eval_vec({v['x_new']})?")
            lines.append(f"let natural_d1 = sp_nat.derivative_vec({v['x_new']})?")
            lines.append("let nat_d2v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['x_new']}.len() {{ nat_d2v.push(sp_nat.second_derivative({v['x_new']}.get(i)?)?) }}")
            lines.append("let natural_d2 = bml.array.Vector.from_f64(nat_d2v)")
            lines.append(f"let not_a_knot_val = sp_nak.eval_vec({v['x_new']})?")
            lines.append(f"let not_a_knot_d1 = sp_nak.derivative_vec({v['x_new']})?")
            lines.append("let nak_d2v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['x_new']}.len() {{ nak_d2v.push(sp_nak.second_derivative({v['x_new']}.get(i)?)?) }}")
            lines.append("let not_a_knot_d2 = bml.array.Vector.from_f64(nak_d2v)")
            outputs += [
                ("natural_val", "natural_val", "jvec_f64"),
                ("natural_d1", "natural_d1", "jvec_f64"),
                ("natural_d2", "natural_d2", "jvec_f64"),
                ("not_a_knot_val", "not_a_knot_val", "jvec_f64"),
                ("not_a_knot_d1", "not_a_knot_d1", "jvec_f64"),
                ("not_a_knot_d2", "not_a_knot_d2", "jvec_f64"),
            ]
        elif op == "signal_conv_corr":
            lines.append(f"let conv_full = bml.sci.convolve_mode({v['a']}, {v['b']}, .Full)?")
            lines.append(f"let conv_same = bml.sci.convolve_mode({v['a']}, {v['b']}, .Same)?")
            lines.append(f"let conv_valid = bml.sci.convolve_mode({v['a']}, {v['b']}, .Valid)?")
            lines.append(f"let corr_full = bml.sci.correlate({v['a']}, {v['b']}, .Full)?")
            lines.append(f"let corr_same = bml.sci.correlate({v['a']}, {v['b']}, .Same)?")
            lines.append(f"let corr_valid = bml.sci.correlate({v['a']}, {v['b']}, .Valid)?")
            outputs += [
                ("conv_full", "conv_full", "jvec_f64"),
                ("conv_same", "conv_same", "jvec_f64"),
                ("conv_valid", "conv_valid", "jvec_f64"),
                ("corr_full", "corr_full", "jvec_f64"),
                ("corr_same", "corr_same", "jvec_f64"),
                ("corr_valid", "corr_valid", "jvec_f64"),
            ]
        elif op == "signal_windows":
            ne = int(opts["n_even"])
            no = int(opts["n_odd"])
            lines.append(f"let hann_8 = bml.sci.hann({ne}u64)")
            lines.append(f"let hamming_8 = bml.sci.hamming({ne}u64)")
            lines.append(f"let blackman_8 = bml.sci.blackman({ne}u64)")
            lines.append(f"let hann_7 = bml.sci.hann({no}u64)")
            lines.append(f"let hamming_7 = bml.sci.hamming({no}u64)")
            lines.append(f"let blackman_7 = bml.sci.blackman({no}u64)")
            outputs += [
                ("hann_8", "hann_8", "jvec_f64"),
                ("hamming_8", "hamming_8", "jvec_f64"),
                ("blackman_8", "blackman_8", "jvec_f64"),
                ("hann_7", "hann_7", "jvec_f64"),
                ("hamming_7", "hamming_7", "jvec_f64"),
                ("blackman_7", "blackman_7", "jvec_f64"),
            ]
        elif op == "signal_lfilter":
            lines.append(f"let y_iir = bml.sci.lfilter({v['b_iir']}, {v['a_iir']}, {v['x']})?")
            lines.append(f"let y_fir = bml.sci.lfilter({v['b_fir']}, {v['a_fir']}, {v['x']})?")
            outputs += [
                ("y_iir", "y_iir", "jvec_f64"),
                ("y_fir", "y_fir", "jvec_f64"),
            ]
        elif op == "signal_psd":
            fs = flit(float(opts["fs"]), "f64")
            nps = int(opts["nperseg"])
            nov = int(opts["noverlap"])
            lines.append(f"let (pf, pp) = bml.sci.periodogram({v['x']}, {fs})?")
            lines.append(f"let (wf, wp) = bml.sci.welch({v['x']}, {fs}, {nps}u64, {nov}u64)?")
            outputs += [
                ("periodogram_freqs", "pf", "jvec_f64"),
                ("periodogram_psd", "pp", "jvec_f64"),
                ("welch_freqs", "wf", "jvec_f64"),
                ("welch_psd", "wp", "jvec_f64"),
            ]
        elif op == "spatial_distances":
            lines.append(f"let pe = bml.sci.pdist({v['xa']}, .Euclidean)?")
            lines.append("let sqe = bml.sci.squareform(pe)?")
            lines.append(f"let psq = bml.sci.pdist({v['xa']}, .SqEuclidean)?")
            lines.append(f"let pman = bml.sci.pdist({v['xa']}, .Manhattan)?")
            lines.append(f"let pcos = bml.sci.pdist({v['xa']}, .Cosine)?")
            lines.append(f"let pcheb = bml.sci.pdist({v['xa']}, .Chebyshev)?")
            lines.append(f"let ce = bml.sci.cdist({v['xa']}, {v['xb']}, .Euclidean)?")
            lines.append(f"let cman = bml.sci.cdist({v['xa']}, {v['xb']}, .Manhattan)?")
            lines.append(f"let ccos = bml.sci.cdist({v['xa']}, {v['xb']}, .Cosine)?")
            lines.append(f"let ccheb = bml.sci.cdist({v['xa']}, {v['xb']}, .Chebyshev)?")
            outputs += [
                ("pdist_euclidean", "pe", "jvec_f64"),
                ("squareform_euclidean", "sqe", "jarray"),
                ("pdist_sqeuclidean", "psq", "jvec_f64"),
                ("pdist_manhattan", "pman", "jvec_f64"),
                ("pdist_cosine", "pcos", "jvec_f64"),
                ("pdist_chebyshev", "pcheb", "jvec_f64"),
                ("cdist_euclidean", "ce", "jarray"),
                ("cdist_manhattan", "cman", "jarray"),
                ("cdist_cosine", "ccos", "jarray"),
                ("cdist_chebyshev", "ccheb", "jarray"),
            ]
        elif op == "spatial_knn":
            kv = int(opts["k"])
            lines.append(f"let ke = bml.sci.spatial_knn({v['train']}, {v['queries']}, {kv}u64, .Euclidean)?")
            lines.append(f"let km = bml.sci.spatial_knn({v['train']}, {v['queries']}, {kv}u64, .Manhattan)?")
            outputs += [
                ("euc_indices", "ke.indices", "jmat_u64"),
                ("euc_distances", "ke.distances", "jarray"),
                ("man_indices", "km.indices", "jmat_u64"),
                ("man_distances", "km.distances", "jarray"),
            ]
        elif op == "dist_t_chi2":
            dft = flit(float(opts["df_t"]), "f64")
            dfc = flit(float(opts["df_chi2"]), "f64")
            lines.append(f"let dt = bml.sci.StudentT.new({dft})?")
            lines.append(f"let dc = bml.sci.ChiSquare.new({dfc})?")
            lines.append("let t_pdf_v: Vec<f64> = []")
            lines.append("let t_lpdf_v: Vec<f64> = []")
            lines.append("let t_cdf_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['t_x']}.len() {{ let x = {v['t_x']}.get(i)?; t_pdf_v.push(dt.pdf(x)); t_lpdf_v.push(dt.logpdf(x)); t_cdf_v.push(dt.cdf(x)) }}")
            lines.append("let c_pdf_v: Vec<f64> = []")
            lines.append("let c_lpdf_v: Vec<f64> = []")
            lines.append("let c_cdf_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['chi2_x']}.len() {{ let x = {v['chi2_x']}.get(i)?; c_pdf_v.push(dc.pdf(x)); c_lpdf_v.push(dc.logpdf(x)); c_cdf_v.push(dc.cdf(x)) }}")
            lines.append("let t_ppf_v: Vec<f64> = []")
            lines.append("let c_ppf_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['p']}.len() {{ let q = {v['p']}.get(i)?; t_ppf_v.push(dt.ppf(q)?); c_ppf_v.push(dc.ppf(q)?) }}")
            lines.append("let t_pdf = bml.array.Vector.from_f64(t_pdf_v)")
            lines.append("let t_logpdf = bml.array.Vector.from_f64(t_lpdf_v)")
            lines.append("let t_cdf = bml.array.Vector.from_f64(t_cdf_v)")
            lines.append("let t_ppf = bml.array.Vector.from_f64(t_ppf_v)")
            lines.append("let t_mean = dt.mean()")
            lines.append("let t_var = dt.var()")
            lines.append("let chi2_pdf = bml.array.Vector.from_f64(c_pdf_v)")
            lines.append("let chi2_logpdf = bml.array.Vector.from_f64(c_lpdf_v)")
            lines.append("let chi2_cdf = bml.array.Vector.from_f64(c_cdf_v)")
            lines.append("let chi2_ppf = bml.array.Vector.from_f64(c_ppf_v)")
            lines.append("let chi2_mean = dc.mean()")
            lines.append("let chi2_var = dc.var()")
            outputs += [
                ("t_pdf", "t_pdf", "jvec_f64"),
                ("t_logpdf", "t_logpdf", "jvec_f64"),
                ("t_cdf", "t_cdf", "jvec_f64"),
                ("t_ppf", "t_ppf", "jvec_f64"),
                ("t_mean", "t_mean", "jf64"),
                ("t_var", "t_var", "jf64"),
                ("chi2_pdf", "chi2_pdf", "jvec_f64"),
                ("chi2_logpdf", "chi2_logpdf", "jvec_f64"),
                ("chi2_cdf", "chi2_cdf", "jvec_f64"),
                ("chi2_ppf", "chi2_ppf", "jvec_f64"),
                ("chi2_mean", "chi2_mean", "jf64"),
                ("chi2_var", "chi2_var", "jf64"),
            ]
        elif op == "dist_expon_gamma_beta":
            esc = flit(float(opts["expon_scale"]), "f64")
            gsh = flit(float(opts["gamma_shape"]), "f64")
            gsc = flit(float(opts["gamma_scale"]), "f64")
            ba = flit(float(opts["beta_a"]), "f64")
            bb = flit(float(opts["beta_b"]), "f64")
            lines.append(f"let de = bml.sci.Exponential.from_scale({esc})?")
            lines.append(f"let dg = bml.sci.GammaDist.new({gsh}, {gsc})?")
            lines.append(f"let db = bml.sci.BetaDist.new({ba}, {bb})?")
            lines.append("let ep_v: Vec<f64> = []; let el_v: Vec<f64> = []; let ec_v: Vec<f64> = []")
            lines.append("let gp_v: Vec<f64> = []; let gl_v: Vec<f64> = []; let gc_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['pos_x']}.len() {{ let x = {v['pos_x']}.get(i)?; ep_v.push(de.pdf(x)); el_v.push(de.logpdf(x)); ec_v.push(de.cdf(x)); gp_v.push(dg.pdf(x)); gl_v.push(dg.logpdf(x)); gc_v.push(dg.cdf(x)) }}")
            lines.append("let bp_v: Vec<f64> = []; let bl_v: Vec<f64> = []; let bc_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['unit_x']}.len() {{ let u = {v['unit_x']}.get(i)?; bp_v.push(db.pdf(u)); bl_v.push(db.logpdf(u)); bc_v.push(db.cdf(u)) }}")
            lines.append("let eq_v: Vec<f64> = []; let gq_v: Vec<f64> = []; let bq_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['p']}.len() {{ let q = {v['p']}.get(i)?; eq_v.push(de.ppf(q)?); gq_v.push(dg.ppf(q)?); bq_v.push(db.ppf(q)?) }}")
            lines.append("let expon_pdf = bml.array.Vector.from_f64(ep_v); let expon_logpdf = bml.array.Vector.from_f64(el_v); let expon_cdf = bml.array.Vector.from_f64(ec_v); let expon_ppf = bml.array.Vector.from_f64(eq_v)")
            lines.append("let gamma_pdf = bml.array.Vector.from_f64(gp_v); let gamma_logpdf = bml.array.Vector.from_f64(gl_v); let gamma_cdf = bml.array.Vector.from_f64(gc_v); let gamma_ppf = bml.array.Vector.from_f64(gq_v)")
            lines.append("let beta_pdf = bml.array.Vector.from_f64(bp_v); let beta_logpdf = bml.array.Vector.from_f64(bl_v); let beta_cdf = bml.array.Vector.from_f64(bc_v); let beta_ppf = bml.array.Vector.from_f64(bq_v)")
            lines.append("let expon_mean = de.mean(); let expon_var = de.var()")
            lines.append("let gamma_mean = dg.mean(); let gamma_var = dg.var()")
            lines.append("let beta_mean = db.mean(); let beta_var = db.var()")
            outputs += [
                ("expon_pdf", "expon_pdf", "jvec_f64"),
                ("expon_logpdf", "expon_logpdf", "jvec_f64"),
                ("expon_cdf", "expon_cdf", "jvec_f64"),
                ("expon_ppf", "expon_ppf", "jvec_f64"),
                ("expon_mean", "expon_mean", "jf64"),
                ("expon_var", "expon_var", "jf64"),
                ("gamma_pdf", "gamma_pdf", "jvec_f64"),
                ("gamma_logpdf", "gamma_logpdf", "jvec_f64"),
                ("gamma_cdf", "gamma_cdf", "jvec_f64"),
                ("gamma_ppf", "gamma_ppf", "jvec_f64"),
                ("gamma_mean", "gamma_mean", "jf64"),
                ("gamma_var", "gamma_var", "jf64"),
                ("beta_pdf", "beta_pdf", "jvec_f64"),
                ("beta_logpdf", "beta_logpdf", "jvec_f64"),
                ("beta_cdf", "beta_cdf", "jvec_f64"),
                ("beta_ppf", "beta_ppf", "jvec_f64"),
                ("beta_mean", "beta_mean", "jf64"),
                ("beta_var", "beta_var", "jf64"),
            ]
        elif op == "dist_poisson_binom":
            pmu = flit(float(opts["poisson_mu"]), "f64")
            bn = int(opts["binom_n"])
            bp = flit(float(opts["binom_p"]), "f64")
            k_lit = ", ".join(f"{int(x)}u64" for x in inputs["k"]["data"])
            lines.append(f"let dpo = bml.sci.PoissonDist.new({pmu})?")
            lines.append(f"let dbi = bml.sci.BinomialDist.new({bn}u64, {bp})?")
            lines.append(f"let ks: Vec<u64> = [{k_lit}]")
            lines.append("let po_pmf_v: Vec<f64> = []; let po_lpmf_v: Vec<f64> = []")
            lines.append("let bi_pmf_v: Vec<f64> = []; let bi_lpmf_v: Vec<f64> = []")
            lines.append("for kv in ks { po_pmf_v.push(dpo.pmf(kv)); po_lpmf_v.push(dpo.logpmf(kv)); bi_pmf_v.push(dbi.pmf(kv)); bi_lpmf_v.push(dbi.logpmf(kv)) }")
            lines.append("let po_cdf_v: Vec<f64> = []; let bi_cdf_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['cdf_x']}.len() {{ let cx = {v['cdf_x']}.get(i)?; po_cdf_v.push(dpo.cdf(cx)); bi_cdf_v.push(dbi.cdf(cx)) }}")
            lines.append("let po_ppf_v: Vec<f64> = []; let bi_ppf_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['p']}.len() {{ let q = {v['p']}.get(i)?; po_ppf_v.push(dpo.ppf(q)?); bi_ppf_v.push(dbi.ppf(q)?) }}")
            lines.append("let poisson_pmf = bml.array.Vector.from_f64(po_pmf_v); let poisson_logpmf = bml.array.Vector.from_f64(po_lpmf_v); let poisson_cdf = bml.array.Vector.from_f64(po_cdf_v); let poisson_ppf = bml.array.Vector.from_f64(po_ppf_v)")
            lines.append("let binom_pmf = bml.array.Vector.from_f64(bi_pmf_v); let binom_logpmf = bml.array.Vector.from_f64(bi_lpmf_v); let binom_cdf = bml.array.Vector.from_f64(bi_cdf_v); let binom_ppf = bml.array.Vector.from_f64(bi_ppf_v)")
            lines.append("let poisson_mean = dpo.mean(); let poisson_var = dpo.var()")
            lines.append("let binom_mean = dbi.mean(); let binom_var = dbi.var()")
            outputs += [
                ("poisson_pmf", "poisson_pmf", "jvec_f64"),
                ("poisson_logpmf", "poisson_logpmf", "jvec_f64"),
                ("poisson_cdf", "poisson_cdf", "jvec_f64"),
                ("poisson_ppf", "poisson_ppf", "jvec_f64"),
                ("poisson_mean", "poisson_mean", "jf64"),
                ("poisson_var", "poisson_var", "jf64"),
                ("binom_pmf", "binom_pmf", "jvec_f64"),
                ("binom_logpmf", "binom_logpmf", "jvec_f64"),
                ("binom_cdf", "binom_cdf", "jvec_f64"),
                ("binom_ppf", "binom_ppf", "jvec_f64"),
                ("binom_mean", "binom_mean", "jf64"),
                ("binom_var", "binom_var", "jf64"),
            ]
        elif op == "hypothesis_ttest":
            pm = flit(float(opts["popmean"]), "f64")
            lines.append(f"let r1 = bml.sci.ttest_1samp({v['x1']}, {pm})?")
            lines.append(f"let req = bml.sci.ttest_ind({v['a']}, {v['b']}, true)?")
            lines.append(f"let rwe = bml.sci.ttest_ind({v['a']}, {v['b']}, false)?")
            outputs += [
                ("t1_stat", "r1.statistic", "jf64"),
                ("t1_pval", "r1.pvalue", "jf64"),
                ("t1_df", "r1.df", "jf64"),
                ("ind_eq_stat", "req.statistic", "jf64"),
                ("ind_eq_pval", "req.pvalue", "jf64"),
                ("ind_eq_df", "req.df", "jf64"),
                ("ind_welch_stat", "rwe.statistic", "jf64"),
                ("ind_welch_pval", "rwe.pvalue", "jf64"),
                ("ind_welch_df", "rwe.df", "jf64"),
            ]
        elif op == "hypothesis_chi2":
            lines.append(f"let cy = bml.sci.chi2_contingency({v['obs_2x2']}, true)?")
            lines.append(f"let cn = bml.sci.chi2_contingency({v['obs_2x2']}, false)?")
            lines.append(f"let cr = bml.sci.chi2_contingency({v['obs_2x3']}, false)?")
            outputs += [
                ("yates_stat", "cy.statistic", "jf64"),
                ("yates_pval", "cy.pvalue", "jf64"),
                ("yates_df", "cy.df", "jf64"),
                ("yates_expected", "cy.expected", "jarray"),
                ("noyates_stat", "cn.statistic", "jf64"),
                ("noyates_pval", "cn.pvalue", "jf64"),
                ("rect_stat", "cr.statistic", "jf64"),
                ("rect_pval", "cr.pvalue", "jf64"),
                ("rect_df", "cr.df", "jf64"),
                ("rect_expected", "cr.expected", "jarray"),
            ]
        elif op == "hypothesis_ks_mwu":
            nm = flit(float(opts["norm_mean"]), "f64")
            ns = flit(float(opts["norm_std"]), "f64")
            lines.append(f"let nd = bml.sci.Normal.new({nm}, {ns})?")
            lines.append(f"let rks = bml.sci.ks_1samp({v['ks_x']}, nd)?")
            lines.append(f"let mwc = bml.sci.mannwhitneyu({v['mw_x']}, {v['mw_y']}, true)?")
            lines.append(f"let mwnc = bml.sci.mannwhitneyu({v['mw_x']}, {v['mw_y']}, false)?")
            outputs += [
                ("ks_stat", "rks.statistic", "jf64"),
                ("ks_pval", "rks.pvalue", "jf64"),
                ("mwu_cont_u", "mwc.u_statistic", "jf64"),
                ("mwu_cont_pval", "mwc.pvalue", "jf64"),
                ("mwu_nocont_u", "mwnc.u_statistic", "jf64"),
                ("mwu_nocont_pval", "mwnc.pvalue", "jf64"),
            ]
        elif op == "brentq_roots":
            p_lit = ", ".join(flit(float(c), "f64") for c in opts["poly_coeffs"])
            ec = flit(float(opts["exp_c"]), "f64")
            xt = flit(float(opts["xtol"]), "f64")
            mi = int(opts["max_iter"])
            lines.append(f"let (root_poly, _, _) = bml.sci.brentq_fn(bml.sci.ScalarFn.Polynomial {{ coeffs: [{p_lit}] }}, {v['brackets']}.get(0u64, 0u64)?, {v['brackets']}.get(0u64, 1u64)?, {xt}, {mi}u64)?")
            lines.append(f"let (root_dottie, _, _) = bml.sci.brentq_fn(bml.sci.ScalarFn.CosMinusX, {v['brackets']}.get(1u64, 0u64)?, {v['brackets']}.get(1u64, 1u64)?, {xt}, {mi}u64)?")
            lines.append(f"let (root_exp, _, _) = bml.sci.brentq_fn(bml.sci.ScalarFn.ExpMinusConstant {{ c: {ec} }}, {v['brackets']}.get(2u64, 0u64)?, {v['brackets']}.get(2u64, 1u64)?, {xt}, {mi}u64)?")
            lines.append(f"let (root_closure, _, _) = bml.sci.brentq({{ t => t * t * t - 2.0f64 * t - 5.0f64 }}, {v['brackets']}.get(3u64, 0u64)?, {v['brackets']}.get(3u64, 1u64)?, {xt}, {mi}u64)?")
            outputs += [
                ("root_poly", "root_poly", "jf64"),
                ("root_dottie", "root_dottie", "jf64"),
                ("root_exp", "root_exp", "jf64"),
                ("root_closure", "root_closure", "jf64"),
            ]
        elif op == "quad_adaptive":
            gm = flit(float(opts["gauss_mean"]), "f64")
            gs = flit(float(opts["gauss_std"]), "f64")
            sf = flit(float(opts["sin_freq"]), "f64")
            sp = flit(float(opts["sin_phase"]), "f64")
            sb = flit(float(opts["sin_bias"]), "f64")
            tl = flit(float(opts["tol"]), "f64")
            ms = int(opts["max_subdivisions"])
            lines.append(f"let (val_gauss, _) = bml.sci.quad_fn(bml.sci.ScalarFn.GaussianBell {{ mean: {gm}, std: {gs} }}, {v['intervals']}.get(0u64, 0u64)?, {v['intervals']}.get(0u64, 1u64)?, {tl}, {ms}u64)?")
            lines.append(f"let (val_sin, _) = bml.sci.quad_fn(bml.sci.ScalarFn.SinWave {{ freq: {sf}, phase: {sp}, bias: {sb} }}, {v['intervals']}.get(1u64, 0u64)?, {v['intervals']}.get(1u64, 1u64)?, {tl}, {ms}u64)?")
            lines.append(f"let (val_atan_closure, _) = bml.sci.quad({{ t => 1.0f64 / (1.0f64 + t * t) }}, {v['intervals']}.get(2u64, 0u64)?, {v['intervals']}.get(2u64, 1u64)?, {tl}, {ms}u64)?")
            outputs += [
                ("val_gauss", "val_gauss", "jf64"),
                ("val_sin", "val_sin", "jf64"),
                ("val_atan_closure", "val_atan_closure", "jf64"),
            ]
        elif op == "solve_ivp_rk4":
            ho_w = flit(float(opts["ho_omega"]), "f64")
            ho_d = flit(float(opts["ho_damping"]), "f64")
            ho_t1 = flit(float(opts["ho_t1"]), "f64")
            ho_st = int(opts["ho_steps"])
            ho_mid_idx = ho_st // 2
            lv_a = flit(float(opts["lv_alpha"]), "f64")
            lv_b = flit(float(opts["lv_beta"]), "f64")
            lv_d = flit(float(opts["lv_delta"]), "f64")
            lv_g = flit(float(opts["lv_gamma"]), "f64")
            lv_t1 = flit(float(opts["lv_t1"]), "f64")
            lv_st = int(opts["lv_steps"])
            lv_mid_idx = lv_st // 2
            lines.append(f"let sol_ho = bml.sci.solve_ivp_rk4(bml.sci.OdeSystem.HarmonicOscillator {{ omega: {ho_w}, damping: {ho_d} }}, 0.0f64, {ho_t1}, {v['ho_y0']}, {ho_st}u64)?")
            lines.append(f"let sol_lv = bml.sci.solve_ivp_rk4(bml.sci.OdeSystem.LotkaVolterra {{ alpha: {lv_a}, beta: {lv_b}, delta: {lv_d}, gamma: {lv_g} }}, 0.0f64, {lv_t1}, {v['lv_y0']}, {lv_st}u64)?")
            lines.append(f"let ho_mid = bml.array.Vector.from_f64([sol_ho.y.get({ho_mid_idx}u64, 0u64)?, sol_ho.y.get({ho_mid_idx}u64, 1u64)?])")
            lines.append(f"let ho_final = bml.array.Vector.from_f64([sol_ho.y.get({ho_st}u64, 0u64)?, sol_ho.y.get({ho_st}u64, 1u64)?])")
            lines.append(f"let lv_mid = bml.array.Vector.from_f64([sol_lv.y.get({lv_mid_idx}u64, 0u64)?, sol_lv.y.get({lv_mid_idx}u64, 1u64)?])")
            lines.append(f"let lv_final = bml.array.Vector.from_f64([sol_lv.y.get({lv_st}u64, 0u64)?, sol_lv.y.get({lv_st}u64, 1u64)?])")
            outputs += [
                ("ho_mid", "ho_mid", "jvec_f64"),
                ("ho_final", "ho_final", "jvec_f64"),
                ("lv_mid", "lv_mid", "jvec_f64"),
                ("lv_final", "lv_final", "jvec_f64"),
            ]
        elif op == "ndimage_filters_2d":
            sr = flit(float(opts["sigma_r"]), "f64")
            sc = flit(float(opts["sigma_c"]), "f64")
            tr = flit(float(opts["truncate"]), "f64")
            ur = int(opts["uniform_r"])
            uc = int(opts["uniform_c"])
            mr = int(opts["median_r"])
            mc = int(opts["median_c"])
            cv = flit(float(opts["cval"]), "f64")
            lines.append(f"let gauss_reflect = bml.sci.gaussian_filter_2d({v['img']}, {sr}, {sc}, {tr}, .Reflect)?")
            lines.append(f"let gauss_constant = bml.sci.gaussian_filter_2d({v['img']}, {sr}, {sc}, {tr}, .Constant {{ cval: {cv} }})?")
            lines.append(f"let uniform_nearest = bml.sci.uniform_filter_2d({v['img']}, {ur}u64, {uc}u64, .Nearest)?")
            lines.append(f"let uniform_wrap = bml.sci.uniform_filter_2d({v['img']}, {ur}u64, {uc}u64, .Wrap)?")
            lines.append(f"let sobel_axis0_reflect = bml.sci.sobel_2d({v['img']}, 0u64, .Reflect)?")
            lines.append(f"let sobel_axis1_constant = bml.sci.sobel_2d({v['img']}, 1u64, .Constant {{ cval: {cv} }})?")
            lines.append(f"let median_reflect = bml.sci.median_filter_2d({v['img']}, {mr}u64, {mc}u64, .Reflect)?")
            lines.append(f"let median_nearest = bml.sci.median_filter_2d({v['img']}, {mr}u64, {mc}u64, .Nearest)?")
            outputs += [
                ("gauss_reflect", "gauss_reflect", "jarray"),
                ("gauss_constant", "gauss_constant", "jarray"),
                ("uniform_nearest", "uniform_nearest", "jarray"),
                ("uniform_wrap", "uniform_wrap", "jarray"),
                ("sobel_axis0_reflect", "sobel_axis0_reflect", "jarray"),
                ("sobel_axis1_constant", "sobel_axis1_constant", "jarray"),
                ("median_reflect", "median_reflect", "jarray"),
                ("median_nearest", "median_nearest", "jarray"),
            ]
        elif op == "linprog_ub_eq_bounds":
            mi = int(opts["max_iter"])
            mn = int(opts["max_nodes"])
            is_int = "[" + ", ".join("true" if b else "false" for b in opts["mip_is_integer"]) + "]"
            lines.append(
                f"let r_lp = bml.sci.linprog({v['lp_c']}, .Some({v['lp_a_ub']}), .Some({v['lp_b_ub']}), .Some({v['lp_a_eq']}), .Some({v['lp_b_eq']}), .Some({v['lp_lb']}), .Some({v['lp_ub']}), {mi}u64)?"
            )
            lines.append(
                f"let r_def = bml.sci.linprog({v['def_c']}, .Some({v['def_a_ub']}), .Some({v['def_b_ub']}), .Some({v['def_a_eq']}), .Some({v['def_b_eq']}), .None, .None, {mi}u64)?"
            )
            lines.append(
                f"let r_mip = bml.sci.linprog_mip({v['mip_c']}, .Some({v['mip_a_ub']}), .Some({v['mip_b_ub']}), .None, .None, .Some({v['mip_lb']}), .Some({v['mip_ub']}), {is_int}, {mn}u64, {mi}u64)?"
            )
            outputs += [
                ("lp_x", "r_lp.x", "jvec_f64"),
                ("lp_fun", "r_lp.fun", "jf64"),
                ("def_x", "r_def.x", "jvec_f64"),
                ("def_fun", "r_def.fun", "jf64"),
                ("mip_x", "r_mip.x", "jvec_f64"),
                ("mip_fun", "r_mip.fun", "jf64"),
            ]
        elif op == "solve_ivp_bdf":
            rt = flit(float(opts["rtol"]), "f64")
            at = flit(float(opts["atol"]), "f64")
            ms = int(opts["max_steps"])
            k1 = flit(float(opts["rob_k1"]), "f64")
            k2 = flit(float(opts["rob_k2"]), "f64")
            k3 = flit(float(opts["rob_k3"]), "f64")
            mu = flit(float(opts["vdp_mu"]), "f64")
            lines.append(
                f"let s_lin = bml.sci.solve_ivp_bdf_eval(bml.sci.OdeSystem.LinearMatrix {{ a: {v['lin_a']} }}, 0.0f64, {v['lin_t_eval']}, {v['lin_y0']}, {rt}, {at}, {ms}u64)?"
            )
            lines.append(
                f"let s_rob = bml.sci.solve_ivp_bdf_eval(bml.sci.OdeSystem.Robertson {{ k1: {k1}, k2: {k2}, k3: {k3} }}, 0.0f64, {v['rob_t_eval']}, {v['rob_y0']}, {rt}, {at}, {ms}u64)?"
            )
            lines.append(
                f"let s_vdp = bml.sci.solve_ivp_bdf_eval(bml.sci.OdeSystem.VanDerPol {{ mu: {mu} }}, 0.0f64, {v['vdp_t_eval']}, {v['vdp_y0']}, {rt}, {at}, {ms}u64)?"
            )
            outputs += [
                ("lin_y", "s_lin.y", "jarray"),
                ("rob_y", "s_rob.y", "jarray"),
                ("vdp_y", "s_vdp.y", "jarray"),
            ]
        elif op == "minimize_lbfgsb_box":
            lines.append(
                f"let rq = bml.sci.minimize_lbfgsb({{ x => lbfgsb_coupled_quad_fg(x, {v['target_q']}) }}, {v['x0_q']}, .Some({v['lb_q']}.clone()), .Some({v['ub_q']}.clone()), 1.0e-9f64, 200u64, 10u64)?"
            )
            lines.append(
                f"let rfd = bml.sci.minimize_lbfgsb_fd({{ x => lbfgsb_coupled_quad_fg(x, {v['target_q']}).0 }}, {v['x0_q']}, .Some({v['lb_q']}), .Some({v['ub_q']}), 1.0e-8f64, 200u64, 10u64)?"
            )
            lines.append(
                f"let rr = bml.sci.minimize_lbfgsb(lbfgsb_rosen2_fg, {v['x0_r']}, .Some({v['lb_r']}), .Some({v['ub_r']}), 1.0e-9f64, 200u64, 10u64)?"
            )
            outputs += [
                ("quad_x", "rq.x", "jvec_f64"),
                ("quad_fun", "rq.fun", "jf64"),
                ("quad_fd_x", "rfd.x", "jvec_f64"),
                ("rosen_x", "rr.x", "jvec_f64"),
                ("rosen_fun", "rr.fun", "jf64"),
            ]
        elif op == "kdtree_balltree_queries":
            k_nn = int(opts["k"])
            ls = int(opts["leaf_size"])
            rad = flit(float(opts["radius"]), "f64")
            lines.append(f"let kd = bml.sci.KDTree.build({v['data']}, {ls}u64)?")
            lines.append(f"let bt = bml.sci.BallTree.build({v['data']}, {ls}u64, bml.sci.Metric.Euclidean)?")
            lines.append(f"let kd_e = kd.query_k({v['queries']}, {k_nn}u64, bml.sci.Metric.Euclidean)?")
            lines.append(f"let kd_m = kd.query_k({v['queries']}, {k_nn}u64, bml.sci.Metric.Manhattan)?")
            lines.append(f"let bt_e = bt.query_k({v['queries']}, {k_nn}u64)?")
            lines.append(f"let kd_r = kd.query_radius({v['queries']}, {rad}, bml.sci.Metric.Euclidean)?")
            lines.append(f"let bt_r = bt.query_radius({v['queries']}, {rad})?")
            lines.append("let kd_rc = radius_hit_counts(kd_r.indices)")
            lines.append("let bt_rc = radius_hit_counts(bt_r.indices)")
            outputs += [
                ("kd_euc_idx", "jmat_u64(kd_e.indices)", "jraw"),
                ("kd_euc_dist", "kd_e.distances", "jarray"),
                ("kd_l1_idx", "jmat_u64(kd_m.indices)", "jraw"),
                ("kd_l1_dist", "kd_m.distances", "jarray"),
                ("ball_euc_idx", "jmat_u64(bt_e.indices)", "jraw"),
                ("ball_euc_dist", "bt_e.distances", "jarray"),
                ("kd_radius_counts", "kd_rc", "jvec_u64"),
                ("ball_radius_counts", "bt_rc", "jvec_u64"),
            ]
        elif op == "linprog_ipm_dual":
            lines.append(
                f"let r_ipm = bml.sci.linprog_ipm({v['c']}, .Some({v['a_ub']}.clone()), .Some({v['b_ub']}.clone()), .Some({v['a_eq']}.clone()), .Some({v['b_eq']}.clone()), .Some({v['lb']}.clone()), .Some({v['ub']}.clone()), 200u64, 1.0e-9f64)?"
            )
            lines.append(
                f"let r_dual = bml.sci.linprog_dual_simplex({v['c']}, .Some({v['a_ub']}), .Some({v['b_ub']}), .Some({v['a_eq']}), .Some({v['b_eq']}), .Some({v['lb']}), .Some({v['ub']}), 1000u64)?"
            )
            outputs += [
                ("ipm_x", "r_ipm.x", "jvec_f64"),
                ("ipm_fun", "r_ipm.fun", "jf64"),
                ("dual_x", "r_dual.x", "jvec_f64"),
                ("dual_fun", "r_dual.fun", "jf64"),
            ]
        elif op in ("bdf_stiff_linear3", "error_bdf_rtol"):
            rt = flit(float(opts["rtol"]), "f64")
            at = flit(float(opts["atol"]), "f64")
            ms = int(opts["max_steps"])
            lines.append(
                f"let sol = bml.sci.solve_ivp_bdf_eval(bml.sci.OdeSystem.LinearMatrix {{ a: {v['a']} }}, 0.0f64, {v['t_eval']}, {v['y0']}, {rt}, {at}, {ms}u64)?"
            )
            outputs.append(("y", "sol.y", "jarray"))
        elif op == "linprog_infeasible":
            lines.append(
                f"let rs = bml.sci.linprog({v['c']}, .Some({v['a_ub']}.clone()), .Some({v['b_ub']}.clone()), .None, .None, .Some({v['lb']}.clone()), .Some({v['ub']}.clone()), 500u64)?"
            )
            lines.append(
                f"let ri = bml.sci.linprog_ipm({v['c']}, .Some({v['a_ub']}), .Some({v['b_ub']}), .None, .None, .Some({v['lb']}), .Some({v['ub']}), 200u64, 1.0e-9f64)?"
            )
            lines.append("let sc_code = linprog_status_code(rs.status)")
            lines.append("let ic_code = linprog_status_code(ri.status)")
            outputs += [
                ("simplex_status", "sc_code", "ju64"),
                ("simplex_fun", "rs.fun", "jf64"),
                ("ipm_status", "ic_code", "ju64"),
                ("ipm_fun", "ri.fun", "jf64"),
            ]
        elif op == "error_lbfgsb_bounds":
            lines.append(
                f"let _ = bml.sci.minimize_lbfgsb(lbfgsb_rosen2_fg, {v['x0']}, .Some({v['lb']}), .Some({v['ub']}), 1.0e-6f64, 50u64, 5u64)?"
            )
        elif op == "error_kdtree_dim":
            k_nn = int(opts["k"])
            lines.append(f"let kd = bml.sci.KDTree.build({v['data']}, 4u64)?")
            lines.append(f"let _ = kd.query_k({v['queries']}, {k_nn}u64, bml.sci.Metric.Euclidean)?")
        elif op == "error_linprog_ipm_bounds":
            tol_ipm = flit(float(opts.get("tol", -1.0e-9)), "f64")
            lines.append(
                f"let _ = bml.sci.linprog_ipm({v['c']}, .None, .None, .None, .None, .Some({v['lb']}), .Some({v['ub']}), 100u64, {tol_ipm})?"
            )
        elif op == "ndimage_uniform_gaussian_3d":
            cv = flit(float(opts["cval"]), "f64")
            lines.append(f"let vol = {ndarray_expr(inputs['vol'])}")
            lines.append("let uniform_reflect = bml.sci.uniform_filter_nd(vol.clone(), [2u64, 3u64, 2u64], .Reflect)?")
            lines.append("let uniform_wrap = bml.sci.uniform_filter_nd(vol.clone(), [3u64, 2u64, 3u64], .Wrap)?")
            lines.append("let gauss_reflect = bml.sci.gaussian_filter_nd(vol.clone(), [0.8f64, 1.1f64, 0.6f64], 4.0f64, .Reflect)?")
            lines.append(f"let gauss_constant = bml.sci.gaussian_filter_nd(vol, [0.7f64, 0.0f64, 1.2f64], 3.5f64, .Constant {{ cval: {cv} }})?")
            outputs += [
                ("uniform_reflect", "uniform_reflect", "jndarray"),
                ("uniform_wrap", "uniform_wrap", "jndarray"),
                ("gauss_reflect", "gauss_reflect", "jndarray"),
                ("gauss_constant", "gauss_constant", "jndarray"),
            ]
        elif op == "ndimage_morphology_3d":
            lines.append(f"let gvol = {ndarray_expr(inputs['gvol'])}")
            lines.append(f"let bmask = {ndarray_expr(inputs['bmask'])}")
            lines.append("let grey_erosion = bml.sci.grey_erosion_nd(gvol.clone(), [2u64, 3u64, 2u64], .Reflect)?")
            lines.append("let grey_dilation = bml.sci.grey_dilation_nd(gvol, [2u64, 3u64, 2u64], .Reflect)?")
            lines.append("let binary_erosion = bml.sci.binary_erosion_nd(bmask.clone(), [3u64, 3u64, 3u64], .Constant { cval: 0.0f64 })?")
            lines.append("let binary_dilation = bml.sci.binary_dilation_nd(bmask.clone(), [3u64, 3u64, 3u64], .Constant { cval: 0.0f64 })?")
            lines.append("let binary_opening = bml.sci.binary_opening_nd(bmask.clone(), [3u64, 3u64, 3u64], .Constant { cval: 0.0f64 })?")
            lines.append("let binary_closing = bml.sci.binary_closing_nd(bmask, [3u64, 3u64, 3u64], .Constant { cval: 0.0f64 })?")
            outputs += [
                ("grey_erosion", "grey_erosion", "jndarray"),
                ("grey_dilation", "grey_dilation", "jndarray"),
                ("binary_erosion", "binary_erosion", "jndarray"),
                ("binary_dilation", "binary_dilation", "jndarray"),
                ("binary_opening", "binary_opening", "jndarray"),
                ("binary_closing", "binary_closing", "jndarray"),
            ]
        elif op == "ndimage_edt_anisotropic":
            sp_lit = ", ".join(flit(float(s), "f64") for s in opts["sampling"])
            lines.append(f"let mask3d = {ndarray_expr(inputs['mask3d'])}")
            lines.append(f"let edt2d_iso = bml.sci.distance_transform_edt_2d({v['mask2d']})?")
            lines.append(f"let edt3d_aniso = bml.sci.distance_transform_edt(mask3d, .Some([{sp_lit}]))?")
            outputs += [
                ("edt2d_iso", "edt2d_iso", "jarray"),
                ("edt3d_aniso", "edt3d_aniso", "jndarray"),
            ]
        elif op == "csr_scale_add_sub_transpose":
            alpha_s = flit(float(opts["alpha"]), "f64")
            lines.append(f"let ca = bml.sci.Csr.from_dense({v['a_dense']})")
            lines.append(f"let cb = bml.sci.Csr.from_dense({v['b_dense']})")
            lines.append(f"let c_sc = bml.sci.Csr.scale(ca, {alpha_s})?")
            lines.append("let c_add = bml.sci.Csr.add(ca, cb)?")
            lines.append("let c_sub = bml.sci.Csr.sub(ca, cb)?")
            lines.append("let c_tr = bml.sci.Csr.transpose(c_add)?")
            lines.append("let scaled_dense = c_sc.to_dense()?")
            lines.append("let add_dense = c_add.to_dense()?")
            lines.append("let sub_dense = c_sub.to_dense()?")
            lines.append("let trans_dense = c_tr.to_dense()?")
            outputs += [
                ("scaled_nnz", "c_sc.nnz()", "ju64"),
                ("scaled_dense", "scaled_dense", "jarray"),
                ("add_nnz", "c_add.nnz()", "ju64"),
                ("add_dense", "add_dense", "jarray"),
                ("sub_nnz", "c_sub.nnz()", "ju64"),
                ("sub_dense", "sub_dense", "jarray"),
                ("trans_indptr", "c_tr.indptr()", "jvec_u64"),
                ("trans_indices", "c_tr.indices()", "jvec_u64"),
                ("trans_dense", "trans_dense", "jarray"),
            ]
        elif op == "polyfit_centered_deg8":
            deg = int(opts["degree"])
            lines.append(f"let fit = bml.sci.polyfit_centered({v['x']}, {v['y']}, {deg}u64)?")
            lines.append(f"let y_centered_eval = fit.eval({v['x_eval']})?")
            lines.append(f"let y_polyfit_eval = bml.sci.polyfit_eval({v['x']}, {v['y']}, {deg}u64, {v['x_eval']})?")
            lines.append("assert_vectors_bits_eq(y_centered_eval, y_polyfit_eval)?")
            outputs += [
                ("mean_x", "fit.mean_x", "jf64"),
                ("scale_x", "fit.scale_x", "jf64"),
                ("coeffs_u", "fit.coeffs", "jvec_f64"),
                ("y_centered_eval", "y_centered_eval", "jvec_f64"),
                ("y_polyfit_eval", "y_polyfit_eval", "jvec_f64"),
            ]
        elif op == "solve_ivp_rk45_dopri5":
            t1_ho = flit(float(opts["t1_ho"]), "f64")
            mu = flit(float(opts["mu"]), "f64")
            rt = flit(float(opts["rtol"]), "f64")
            at = flit(float(opts["atol"]), "f64")
            lines.append(
                f"let sol_ho = bml.sci.solve_ivp_rk45_rhs(rk45_harmonic_rhs, 0.0f64, {t1_ho}, {v['y0_ho']}, {rt}, {at}, 10000u64)?"
            )
            lines.append("let ho_y_end = last_row_as_vec(sol_ho.y)?")
            lines.append(
                f"let sol_vdp = bml.sci.solve_ivp_rk45_eval({{ t, y => rk45_vdp_rhs(t, y, {mu}) }}, 0.0f64, {v['t_eval_vdp']}, {v['y0_vdp']}, {rt}, {at}, 10000u64)?"
            )
            lines.append(
                f"let sol_lv = bml.sci.solve_ivp_rk45_eval(rk45_lotka_volterra_rhs, 0.0f64, {v['t_eval_lv']}, {v['y0_lv']}, {rt}, {at}, 10000u64)?"
            )
            outputs += [
                ("ho_y_end", "ho_y_end", "jvec_f64"),
                ("vdp_y_dense", "sol_vdp.y", "jarray"),
                ("lv_y_dense", "sol_lv.y", "jarray"),
            ]
        elif op == "error_rk45_try_rhs":
            t0_v = flit(float(opts["t0"]), "f64")
            t1_v = flit(float(opts["t1"]), "f64")
            tf_v = flit(float(opts["fail_after_t"]), "f64")
            lines.append(
                f"let _ = bml.sci.solve_ivp_rk45_try_rhs({{ t, y => rk45_failing_rhs(t, y, {tf_v}) }}, {t0_v}, {t1_v}, {v['y0']}, 1.0e-6f64, 1.0e-9f64, 2000u64)?"
            )
        elif op == "linprog_ipm_large":
            mi = int(opts.get("max_iter", 200))
            lines.append(
                f"let res = bml.sci.linprog_ipm({v['c']}, .Some({v['A_ub']}.clone()), .Some({v['b_ub']}.clone()), .None, .None, .Some({v['lb']}.clone()), .Some({v['ub']}.clone()), {mi}u64)?"
            )
            lines.append("let status: u64 = if res.status == .Optimal { 0u64 } else { 1u64 }")
            lines.append(f"let ax = {v['A_ub']}.matvec(res.x)?")
            lines.append("let max_ub_violation: f64 = 0.0f64")
            lines.append(f"for i in 0..{v['b_ub']}.len() {{ let viol = ax.get(i)? - {v['b_ub']}.get(i)?; if viol > max_ub_violation {{ max_ub_violation = viol }} }}")
            lines.append("let max_bound_violation: f64 = 0.0f64")
            lines.append(f"for j in 0..res.x.len() {{ let xj = res.x.get(j)?; let vlo = {v['lb']}.get(j)? - xj; if vlo > max_bound_violation {{ max_bound_violation = vlo }}; let vhi = xj - {v['ub']}.get(j)?; if vhi > max_bound_violation {{ max_bound_violation = vhi }} }}")
            outputs += [
                ("fun", "res.fun", "jf64"),
                ("status", "status", "ju64"),
                ("max_ub_violation", "max_ub_violation", "jf64"),
                ("max_bound_violation", "max_bound_violation", "jf64"),
            ]
        elif op == "linprog_ipm_eq_bounds":
            mi = int(opts.get("max_iter", 200))
            lines.append(
                f"let res = bml.sci.linprog_ipm({v['c']}, .Some({v['A_ub']}.clone()), .Some({v['b_ub']}.clone()), .Some({v['A_eq']}.clone()), .Some({v['b_eq']}.clone()), .Some({v['lb']}.clone()), .Some({v['ub']}.clone()), {mi}u64)?"
            )
            lines.append("let status: u64 = if res.status == .Optimal { 0u64 } else { 1u64 }")
            lines.append(f"let ax_ub = {v['A_ub']}.matvec(res.x)?")
            lines.append("let max_ub_violation: f64 = 0.0f64")
            lines.append(f"for i in 0..{v['b_ub']}.len() {{ let viol = ax_ub.get(i)? - {v['b_ub']}.get(i)?; if viol > max_ub_violation {{ max_ub_violation = viol }} }}")
            lines.append(f"let ax_eq = {v['A_eq']}.matvec(res.x)?")
            lines.append("let max_eq_violation: f64 = 0.0f64")
            lines.append(f"for i in 0..{v['b_eq']}.len() {{ let viol = (ax_eq.get(i)? - {v['b_eq']}.get(i)?).abs(); if viol > max_eq_violation {{ max_eq_violation = viol }} }}")
            lines.append("let max_bound_violation: f64 = 0.0f64")
            lines.append(f"for j in 0..res.x.len() {{ let xj = res.x.get(j)?; let vlo = {v['lb']}.get(j)? - xj; if vlo > max_bound_violation {{ max_bound_violation = vlo }}; let vhi = xj - {v['ub']}.get(j)?; if vhi > max_bound_violation {{ max_bound_violation = vhi }} }}")
            outputs += [
                ("fun", "res.fun", "jf64"),
                ("status", "status", "ju64"),
                ("max_ub_violation", "max_ub_violation", "jf64"),
                ("max_eq_violation", "max_eq_violation", "jf64"),
                ("max_bound_violation", "max_bound_violation", "jf64"),
            ]
        else:
            raise ValueError(f"unsupported sci operation {op}")
    elif module == "torch":
        lines.append("let s = bml.torch.Session.new()")
        if op in ("add", "sub", "mul", "matmul"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['b']})?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id, b_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("relu", "sigmoid", "tanh", "softmax_rows"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("mse", "bce_with_logits"):
            k1, k2 = ("pred", "target") if op == "mse" else ("logits", "target")
            lines.append(f"let p_id = bml.torch.Session.leaf(mut s, {v[k1]})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v[k2]})?")
            lines.append(f"let loss_id = bml.torch.{op}(mut s, p_id, t_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            outputs.append(("loss", "loss", "jf64"))
        elif op == "backward_chain":
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['b']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
            lines.append("let mul_id = bml.torch.mul(mut s, a_id, b_id)?")
            lines.append("let z_id = bml.torch.add(mut s, mul_id, a_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, z_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_a = bml.torch.Session.grad(s, a_id)?")
            lines.append("let grad_b = bml.torch.Session.grad(s, b_id)?")
            outputs += [("loss", "loss", "jf64"), ("grad_a", "grad_a", "jarray"), ("grad_b", "grad_b", "jarray")]
        elif op == "backward_matmul_relu":
            lines.append(f"let A_id = bml.torch.Session.leaf(mut s, {v['A']})?")
            lines.append(f"let W_id = bml.torch.Session.leaf(mut s, {v['W']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['bias']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
            lines.append("let prod_id = bml.torch.matmul(mut s, A_id, W_id)?")
            lines.append("let shift_id = bml.torch.add(mut s, prod_id, b_id)?")
            lines.append("let out_id = bml.torch.relu(mut s, shift_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_A = bml.torch.Session.grad(s, A_id)?")
            lines.append("let grad_W = bml.torch.Session.grad(s, W_id)?")
            lines.append("let grad_bias = bml.torch.Session.grad(s, b_id)?")
            outputs += [("loss", "loss", "jf64"), ("grad_A", "grad_A", "jarray"), ("grad_W", "grad_W", "jarray"), ("grad_bias", "grad_bias", "jarray")]
        elif op == "backward_softmax_mse":
            lines.append(f"let logits_id = bml.torch.Session.leaf(mut s, {v['logits']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
            lines.append("let sm_id = bml.torch.softmax_rows(mut s, logits_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, sm_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_logits = bml.torch.Session.grad(s, logits_id)?")
            outputs += [("loss", "loss", "jf64"), ("grad_logits", "grad_logits", "jarray")]
        elif op == "mlp_forward_backward":
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
            lines.append(f"let w1_id = bml.torch.Session.param(mut s, {v['W1']})?")
            lines.append(f"let b1_id = bml.torch.Session.param(mut s, {v['B1']})?")
            lines.append(f"let w2_id = bml.torch.Session.param(mut s, {v['W2']})?")
            lines.append(f"let b2_id = bml.torch.Session.param(mut s, {v['B2']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
            lines.append("let layers: Vec<bml.torch.Linear> = []")
            lines.append("layers.push(bml.torch.Linear { weight: w1_id, bias: b1_id, in_features: 2u64, out_features: 3u64 })")
            lines.append("layers.push(bml.torch.Linear { weight: w2_id, bias: b2_id, in_features: 3u64, out_features: 2u64 })")
            lines.append("let mlp = bml.torch.Mlp { layers }")
            lines.append("let out_id = bml.torch.Mlp.forward(mlp, mut s, x_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_X = bml.torch.Session.grad(s, x_id)?")
            lines.append("let grad_W1 = bml.torch.Session.grad(s, w1_id)?")
            lines.append("let grad_B1 = bml.torch.Session.grad(s, b1_id)?")
            lines.append("let grad_W2 = bml.torch.Session.grad(s, w2_id)?")
            lines.append("let grad_B2 = bml.torch.Session.grad(s, b2_id)?")
            outputs += [
                ("loss", "loss", "jf64"),
                ("grad_X", "grad_X", "jarray"),
                ("grad_W1", "grad_W1", "jarray"),
                ("grad_B1", "grad_B1", "jarray"),
                ("grad_W2", "grad_W2", "jarray"),
                ("grad_B2", "grad_B2", "jarray"),
            ]
        elif op == "linear_forward":
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
            lines.append(f"let w_id = bml.torch.Session.param(mut s, {v['W']})?")
            lines.append(f"let b_id = bml.torch.Session.param(mut s, {v['bias']})?")
            lines.append("let layer = bml.torch.Linear { weight: w_id, bias: b_id, in_features: 3u64, out_features: 2u64 }")
            lines.append("let out_id = bml.torch.Linear.forward(layer, mut s, x_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("sgd_two_steps", "adam_two_steps", "rmsprop_two_steps", "adagrad_two_steps", "adamw_two_steps"):
            lines.append(f"let w_id = bml.torch.Session.param(mut s, {v['W0']})?")
            lines.append(f"let b_id = bml.torch.Session.param(mut s, {v['b0']})?")
            lines.append("let params: Vec<u64> = []")
            lines.append("params.push(w_id)")
            lines.append("params.push(b_id)")
            if op == "sgd_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                mom = flit(float(opts["momentum"]), "f64")
                wd = flit(float(opts["weight_decay"]), "f64")
                lines.append(f"let opt = bml.torch.Sgd {{ lr: {lr}, momentum: {mom}, weight_decay: {wd} }}")
                lines.append("let state = bml.torch.Sgd.init(opt, s, params)")
            elif op == "adam_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                b1 = flit(float(opts["beta1"]), "f64")
                b2 = flit(float(opts["beta2"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                wd = flit(float(opts["weight_decay"]), "f64")
                lines.append(f"let opt = bml.torch.Adam {{ lr: {lr}, beta1: {b1}, beta2: {b2}, eps: {eps}, weight_decay: {wd} }}")
                lines.append("let state = bml.torch.Adam.init(opt, s, params)")
            elif op == "adamw_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                b1 = flit(float(opts["beta1"]), "f64")
                b2 = flit(float(opts["beta2"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                wd = flit(float(opts["weight_decay"]), "f64")
                lines.append(f"let opt = bml.torch.AdamW {{ lr: {lr}, beta1: {b1}, beta2: {b2}, eps: {eps}, weight_decay: {wd} }}")
                lines.append("let state = bml.torch.AdamW.init(opt, s, params)")
            elif op == "rmsprop_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                alpha = flit(float(opts["alpha"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                lines.append(f"let opt = bml.torch.Rmsprop {{ lr: {lr}, alpha: {alpha}, eps: {eps}, weight_decay: 0.0f64 }}")
                lines.append("let state = bml.torch.Rmsprop.init(opt, s, params)")
            else:
                lr = flit(float(opts["lr"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                lines.append(f"let opt = bml.torch.Adagrad {{ lr: {lr}, eps: {eps}, weight_decay: 0.0f64 }}")
                lines.append("let state = bml.torch.Adagrad.init(opt, s, params)")
            lines.append("for _ in 0..2u64 {")
            lines.append(f"    let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
            lines.append(f"    let y_id = bml.torch.Session.leaf(mut s, {v['y']})?")
            lines.append("    let prod_id = bml.torch.matmul(mut s, x_id, w_id)?")
            lines.append("    let pred_id = bml.torch.add(mut s, prod_id, b_id)?")
            lines.append("    let loss_id = bml.torch.mse(mut s, pred_id, y_id)?")
            lines.append("    bml.torch.Session.backward(mut s, loss_id)?")
            if op == "sgd_two_steps":
                lines.append("    bml.torch.Sgd.step(opt, mut s, params, mut state)?")
            elif op == "adam_two_steps":
                lines.append("    bml.torch.Adam.step(opt, mut s, params, mut state)?")
            elif op == "adamw_two_steps":
                lines.append("    bml.torch.AdamW.step(opt, mut s, params, mut state)?")
            elif op == "rmsprop_two_steps":
                lines.append("    bml.torch.Rmsprop.step(opt, mut s, params, mut state)?")
            else:
                lines.append("    bml.torch.Adagrad.step(opt, mut s, params, mut state)?")
            lines.append("    bml.torch.Session.zero_grad(mut s)")
            lines.append("}")
            lines.append("let W_final = bml.torch.Session.tensor(s, w_id)?")
            lines.append("let b_final = bml.torch.Session.tensor(s, b_id)?")
            lines.append("let x_final = bml.torch.Session.leaf(mut s, " + v["X"] + ")?")
            lines.append("let y_final = bml.torch.Session.leaf(mut s, " + v["y"] + ")?")
            lines.append("let prod_final = bml.torch.matmul(mut s, x_final, w_id)?")
            lines.append("let pred_final = bml.torch.add(mut s, prod_final, b_id)?")
            lines.append("let loss_final_id = bml.torch.mse(mut s, pred_final, y_final)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_final_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            outputs += [("W", "W_final", "jarray"), ("b", "b_final", "jarray"), ("loss", "loss", "jf64")]
        elif op in ("exp", "log", "sqrt", "neg", "abs"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "power":
            exponent = flit(float(opts["exponent"]), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.power(mut s, a_id, {exponent})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "clamp":
            lo = flit(float(opts["lo"]), "f64")
            hi = flit(float(opts["hi"]), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.clamp(mut s, a_id, {lo}, {hi})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "div":
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['b']})?")
            lines.append("let out_id = bml.torch.div(mut s, a_id, b_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("sum_all", "mean_all", "sum_axis0", "mean_axis0", "sum_axis1", "mean_axis1", "transpose"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "reshape":
            r = int(opts["rows"]); c = int(opts["cols"])
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.reshape(mut s, a_id, {r}u64, {c}u64)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("slice_rows", "slice_cols"):
            st = int(opts["start"]); en = int(opts["end"])
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id, {st}u64, {en}u64)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "get_elem":
            r = int(opts["row"]); c = int(opts["col"])
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.get_elem(mut s, a_id, {r}u64, {c}u64)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "set_elem":
            r = int(opts["row"]); c = int(opts["col"]); val = flit(float(opts["value"]), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let v_id = bml.torch.Session.leaf(mut s, bml.array.Array.from_f64(1u64, 1u64, [{val}])?)?")
            lines.append(f"let out_id = bml.torch.set_elem(mut s, a_id, {r}u64, {c}u64, v_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "cross_entropy_logits":
            lines.append(f"let z_id = bml.torch.Session.param(mut s, {v['logits']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['targets']})?")
            lines.append("let loss_id = bml.torch.cross_entropy_logits(mut s, z_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_logits = bml.torch.Session.grad(s, z_id)?")
            outputs += [("loss", "loss", "jf64"), ("grad_logits", "grad_logits", "jarray")]
        elif op == "layer_norm":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let out_id = bml.torch.layer_norm(mut s, a_id, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "layer_norm_affine":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let g_id = bml.torch.Session.leaf(mut s, {v['gamma']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['beta']})?")
            lines.append(f"let out_id = bml.torch.layer_norm_affine(mut s, a_id, g_id, b_id, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "batch_norm_train":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let g_id = bml.torch.Session.leaf(mut s, {v['gamma']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['beta']})?")
            lines.append(f"let out_id = bml.torch.batch_norm_train(mut s, a_id, g_id, b_id, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "batch_norm_infer":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let g_id = bml.torch.Session.leaf(mut s, {v['gamma']})?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['beta']})?")
            lines.append(f"let m_id = bml.torch.Session.leaf(mut s, {v['mean']})?")
            lines.append(f"let v_id2 = bml.torch.Session.leaf(mut s, {v['var']})?")
            lines.append(f"let out_id = bml.torch.batch_norm_infer(mut s, a_id, g_id, b_id, m_id, v_id2, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "dropout_with_mask":
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']})?")
            lines.append(f"let m_id = bml.torch.Session.leaf(mut s, {v['mask']})?")
            lines.append("let out_id = bml.torch.dropout_with_mask(mut s, a_id, m_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "scheduler_step_lr":
            base = flit(float(opts["base_lr"]), "f64"); gamma = flit(float(opts["gamma"]), "f64"); ss = int(opts["step_size"]); ep = int(opts["epoch"])
            lines.append(f"let cfg = bml.torch.StepLr {{ base_lr: {base}, step_size: {ss}u64, gamma: {gamma} }}")
            lines.append(f"let lr = bml.torch.StepLr.lr_at(cfg, {ep}u64)?")
            lines.append("let out = bml.array.Array.from_f64(1u64, 1u64, [lr])?")
            outputs.append(("out", "out", "jarray"))
        elif op == "scheduler_cosine_lr":
            base = flit(float(opts["base_lr"]), "f64"); eta = flit(float(opts["eta_min"]), "f64"); tm = int(opts["t_max"]); st = int(opts["step"])
            lines.append(f"let cfg = bml.torch.CosineAnnealingLr {{ base_lr: {base}, t_max: {tm}u64, eta_min: {eta} }}")
            lines.append(f"let lr = bml.torch.CosineAnnealingLr.lr_at(cfg, {st}u64)?")
            lines.append("let out = bml.array.Array.from_f64(1u64, 1u64, [lr])?")
            outputs.append(("out", "out", "jarray"))
        elif op == "conv2d_backward":
            sh = int(opts["stride_h"]); sw = int(opts["stride_w"])
            ph = int(opts["pad_h"]); pw = int(opts["pad_w"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.conv2d(mut s, x_id, w_id, .Some(b_id), {sh}u64, {sw}u64, {ph}u64, {pw}u64)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_W", "jgrad_nd(s, w_id)", "jraw"),
                ("grad_bias", "jgrad_nd(s, b_id)", "jraw"),
            ]
        elif op == "conv1d":
            stride = int(opts["stride"]); pad = int(opts["padding"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let out_id = bml.torch.conv1d(mut s, x_id, w_id, .Some(b_id), {stride}u64, {pad}u64)?")
            outputs.append(("out", "jtensor_nd(s, out_id)", "jraw"))
        elif op == "conv1d_backward":
            stride = int(opts["stride"]); pad = int(opts["padding"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], True)}")
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.conv1d(mut s, x_id, w_id, .Some(b_id), {stride}u64, {pad}u64)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_W", "jgrad_nd(s, w_id)", "jraw"),
                ("grad_bias", "jgrad_nd(s, b_id)", "jraw"),
            ]
        elif op == "conv_transpose1d_backward":
            stride = int(opts["stride"]); pad = int(opts["pad"]); output_pad = int(opts["output_pad"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.conv_transpose1d(mut s, x_id, w_id, .Some(b_id), {stride}u64, {pad}u64, {output_pad}u64)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_W", "jgrad_nd(s, w_id)", "jraw"),
                ("grad_bias", "jgrad_nd(s, b_id)", "jraw"),
            ]
        elif op == "conv_transpose2d_backward":
            sh = int(opts["stride_h"]); sw = int(opts["stride_w"])
            ph = int(opts["pad_h"]); pw = int(opts["pad_w"])
            oph = int(opts["out_pad_h"]); opw = int(opts["out_pad_w"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.conv_transpose2d(mut s, x_id, w_id, .Some(b_id), {sh}u64, {sw}u64, {ph}u64, {pw}u64, {oph}u64, {opw}u64)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_W", "jgrad_nd(s, w_id)", "jraw"),
                ("grad_bias", "jgrad_nd(s, b_id)", "jraw"),
            ]
        elif op == "conv3d_backward":
            sd = int(opts["stride_d"]); sh = int(opts["stride_h"]); sw = int(opts["stride_w"])
            pd = int(opts["pad_d"]); ph = int(opts["pad_h"]); pw = int(opts["pad_w"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.conv3d(mut s, x_id, w_id, .Some(b_id), {sd}u64, {sh}u64, {sw}u64, {pd}u64, {ph}u64, {pw}u64)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_W", "jgrad_nd(s, w_id)", "jraw"),
                ("grad_bias", "jgrad_nd(s, b_id)", "jraw"),
            ]
        elif op == "max_pool2d_backward":
            k = int(opts["kernel"]); st = int(opts["stride"]); pd = int(opts["pad"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.max_pool2d(mut s, x_id, {k}u64, {k}u64, {st}u64, {st}u64, {pd}u64, {pd}u64)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
            ]
        elif op == "avg_pool2d_backward":
            k = int(opts["kernel"]); st = int(opts["stride"]); pd = int(opts["pad"])
            cip = "true" if opts.get("count_include_pad", True) else "false"
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.avg_pool2d_ex(mut s, x_id, {k}u64, {k}u64, {st}u64, {st}u64, {pd}u64, {pd}u64, {cip})?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
            ]
        elif op == "adaptive_pool_flatten_backward":
            oh = int(opts["out_h"]); ow = int(opts["out_w"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let p_id = bml.torch.adaptive_avg_pool2d(mut s, x_id, {oh}u64, {ow}u64)?")
            lines.append("let f_id = bml.torch.flatten(mut s, p_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, f_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("pooled", "jtensor_nd(s, p_id)", "jraw"),
                ("flat", "jtensor_nd(s, f_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
            ]
        elif op == "embedding_backward":
            bsz = int(opts["batch_size"]); slen = int(opts["seq_len"])
            idx_lit = ", ".join(f"{int(i)}u64" for i in opts["indices"])
            lines.append(f"let w_id = {torch_nd_push(inputs['W'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append("let emb = bml.torch.Embedding.from_param(s, w_id)?")
            lines.append(f"let out_id = bml.torch.Embedding.forward_batch(emb, mut s, {bsz}u64, {slen}u64, [{idx_lit}])?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_W", "jgrad_nd(s, w_id)", "jraw"),
            ]
        elif op == "rnn_backward":
            d_in = int(inputs["Wx"]["shape"][0]); h_dim = int(inputs["Wx"]["shape"][1])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let h0_id = {torch_nd_push(inputs['h0'], False)}")
            lines.append(f"let wx_id = {torch_nd_push(inputs['Wx'], True)}")
            lines.append(f"let wh_id = {torch_nd_push(inputs['Wh'], True)}")
            lines.append(f"let b_id = {torch_nd_push(inputs['bias'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(
                f"let rnn = bml.torch.Rnn {{ cell: bml.torch.RnnCell {{ weight_input: wx_id, weight_hidden: wh_id, bias: b_id, input_features: {d_in}u64, hidden_features: {h_dim}u64, nonlinearity: bml.torch.RnnNonlinearity.Tanh }} }}"
            )
            lines.append("let r_out = bml.torch.Rnn.forward(rnn, mut s, x_id, .Some(h0_id))?")
            lines.append("let seq_id = r_out.0")
            lines.append("let h_last_id = r_out.1")
            lines.append("let loss_id = bml.torch.mse(mut s, seq_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("seq_out", "jtensor_nd(s, seq_id)", "jraw"),
                ("h_last", "jtensor_nd(s, h_last_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_h0", "jgrad_nd(s, h0_id)", "jraw"),
                ("grad_Wx", "jgrad_nd(s, wx_id)", "jraw"),
                ("grad_Wh", "jgrad_nd(s, wh_id)", "jraw"),
                ("grad_bias", "jgrad_nd(s, b_id)", "jraw"),
            ]
        elif op == "gru_backward":
            d_in = int(inputs["W_ih"]["shape"][0]); h_dim = int(inputs["h0"]["shape"][1])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let h0_id = {torch_nd_push(inputs['h0'], False)}")
            lines.append(f"let wih_id = {torch_nd_push(inputs['W_ih'], True)}")
            lines.append(f"let whh_id = {torch_nd_push(inputs['W_hh'], True)}")
            lines.append(f"let bih_id = {torch_nd_push(inputs['b_ih'], True)}")
            lines.append(f"let bhh_id = {torch_nd_push(inputs['b_hh'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(
                f"let gru = bml.torch.Gru {{ cell: bml.torch.GruCell {{ weight_ih: wih_id, weight_hh: whh_id, bias_ih: bih_id, bias_hh: bhh_id, input_features: {d_in}u64, hidden_features: {h_dim}u64 }} }}"
            )
            lines.append("let g_out = bml.torch.Gru.forward(gru, mut s, x_id, .Some(h0_id))?")
            lines.append("let seq_id = g_out.0")
            lines.append("let h_last_id = g_out.1")
            lines.append("let loss_id = bml.torch.mse(mut s, seq_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("seq_out", "jtensor_nd(s, seq_id)", "jraw"),
                ("h_last", "jtensor_nd(s, h_last_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_h0", "jgrad_nd(s, h0_id)", "jraw"),
                ("grad_W_ih", "jgrad_nd(s, wih_id)", "jraw"),
                ("grad_W_hh", "jgrad_nd(s, whh_id)", "jraw"),
                ("grad_b_ih", "jgrad_nd(s, bih_id)", "jraw"),
                ("grad_b_hh", "jgrad_nd(s, bhh_id)", "jraw"),
            ]
        elif op == "lstm_backward":
            d_in = int(inputs["W_ih"]["shape"][0]); h_dim = int(inputs["h0"]["shape"][1])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let h0_id = {torch_nd_push(inputs['h0'], False)}")
            lines.append(f"let c0_id = {torch_nd_push(inputs['c0'], False)}")
            lines.append(f"let wih_id = {torch_nd_push(inputs['W_ih'], True)}")
            lines.append(f"let whh_id = {torch_nd_push(inputs['W_hh'], True)}")
            lines.append(f"let bih_id = {torch_nd_push(inputs['b_ih'], True)}")
            lines.append(f"let bhh_id = {torch_nd_push(inputs['b_hh'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(
                f"let lstm = bml.torch.Lstm {{ cell: bml.torch.LstmCell {{ weight_ih: wih_id, weight_hh: whh_id, bias_ih: bih_id, bias_hh: bhh_id, input_features: {d_in}u64, hidden_features: {h_dim}u64 }} }}"
            )
            lines.append("let l_out = bml.torch.Lstm.forward(lstm, mut s, x_id, .Some((h0_id, c0_id)))?")
            lines.append("let seq_id = l_out.0")
            lines.append("let h_last_id = l_out.1")
            lines.append("let c_last_id = l_out.2")
            lines.append("let loss_id = bml.torch.mse(mut s, seq_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("seq_out", "jtensor_nd(s, seq_id)", "jraw"),
                ("h_last", "jtensor_nd(s, h_last_id)", "jraw"),
                ("c_last", "jtensor_nd(s, c_last_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_h0", "jgrad_nd(s, h0_id)", "jraw"),
                ("grad_c0", "jgrad_nd(s, c0_id)", "jraw"),
                ("grad_W_ih", "jgrad_nd(s, wih_id)", "jraw"),
                ("grad_W_hh", "jgrad_nd(s, whh_id)", "jraw"),
                ("grad_b_ih", "jgrad_nd(s, bih_id)", "jraw"),
                ("grad_b_hh", "jgrad_nd(s, bhh_id)", "jraw"),
            ]
        elif op == "sdpa_backward":
            mask_expr = "bml.torch.AttentionMask.Causal" if opts.get("causal", False) else "bml.torch.AttentionMask.Unmasked"
            lines.append(f"let q_id = {torch_nd_push(inputs['Q'], False)}")
            lines.append(f"let k_id = {torch_nd_push(inputs['K'], False)}")
            lines.append(f"let v_id = {torch_nd_push(inputs['V'], False)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let out_id = bml.torch.scaled_dot_product_attention(mut s, q_id, k_id, v_id, {mask_expr})?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_Q", "jgrad_nd(s, q_id)", "jraw"),
                ("grad_K", "jgrad_nd(s, k_id)", "jraw"),
                ("grad_V", "jgrad_nd(s, v_id)", "jraw"),
            ]
        elif op == "sdpa_additive_backward":
            lines.append(f"let q_id = {torch_nd_push(inputs['Q'], False)}")
            lines.append(f"let k_id = {torch_nd_push(inputs['K'], False)}")
            lines.append(f"let v_id = {torch_nd_push(inputs['V'], False)}")
            lines.append(f"let m_id = {torch_nd_push(inputs['mask'], False)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append("let out_id = bml.torch.scaled_dot_product_attention(mut s, q_id, k_id, v_id, bml.torch.AttentionMask.Additive(m_id))?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_Q", "jgrad_nd(s, q_id)", "jraw"),
                ("grad_K", "jgrad_nd(s, k_id)", "jraw"),
                ("grad_V", "jgrad_nd(s, v_id)", "jraw"),
                ("grad_mask", "jgrad_nd(s, m_id)", "jraw"),
            ]
        elif op == "mha_backward":
            ed = int(opts["embed_dim"]); nh = int(opts["num_heads"]); hd = ed // nh
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let qw = {torch_nd_push(inputs['q_w'], True)}; let qb = {torch_nd_push(inputs['q_b'], True)}")
            lines.append(f"let kw = {torch_nd_push(inputs['k_w'], True)}; let kb = {torch_nd_push(inputs['k_b'], True)}")
            lines.append(f"let vw = {torch_nd_push(inputs['v_w'], True)}; let vb = {torch_nd_push(inputs['v_b'], True)}")
            lines.append(f"let ow = {torch_nd_push(inputs['out_w'], True)}; let ob = {torch_nd_push(inputs['out_b'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(
                f"let mha = bml.torch.MultiHeadAttention {{ q_proj: bml.torch.Linear {{ weight: qw, bias: qb, in_features: {ed}u64, out_features: {ed}u64 }}, k_proj: bml.torch.Linear {{ weight: kw, bias: kb, in_features: {ed}u64, out_features: {ed}u64 }}, v_proj: bml.torch.Linear {{ weight: vw, bias: vb, in_features: {ed}u64, out_features: {ed}u64 }}, out_proj: bml.torch.Linear {{ weight: ow, bias: ob, in_features: {ed}u64, out_features: {ed}u64 }}, embed_dim: {ed}u64, num_heads: {nh}u64, head_dim: {hd}u64 }}"
            )
            lines.append("let out_id = bml.torch.MultiHeadAttention.forward_self(mha, mut s, x_id, bml.torch.AttentionMask.Causal)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_q_w", "jgrad_nd(s, qw)", "jraw"),
                ("grad_k_w", "jgrad_nd(s, kw)", "jraw"),
                ("grad_v_w", "jgrad_nd(s, vw)", "jraw"),
                ("grad_out_w", "jgrad_nd(s, ow)", "jraw"),
                ("grad_out_b", "jgrad_nd(s, ob)", "jraw"),
            ]
        elif op == "transformer_encoder_backward":
            dm = int(opts["d_model"]); nh = int(opts["num_heads"]); dff = int(opts["dim_ff"]); hd = dm // nh
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let qw = {torch_nd_push(inputs['q_w'], True)}; let qb = {torch_nd_push(inputs['q_b'], True)}")
            lines.append(f"let kw = {torch_nd_push(inputs['k_w'], True)}; let kb = {torch_nd_push(inputs['k_b'], True)}")
            lines.append(f"let vw = {torch_nd_push(inputs['v_w'], True)}; let vb = {torch_nd_push(inputs['v_b'], True)}")
            lines.append(f"let ow = {torch_nd_push(inputs['out_w'], True)}; let ob = {torch_nd_push(inputs['out_b'], True)}")
            lines.append(f"let ln1_g = {torch_nd_push(inputs['ln1_g'], True)}; let ln1_b = {torch_nd_push(inputs['ln1_b'], True)}")
            lines.append(f"let f1w = {torch_nd_push(inputs['ffn1_w'], True)}; let f1b = {torch_nd_push(inputs['ffn1_b'], True)}")
            lines.append(f"let f2w = {torch_nd_push(inputs['ffn2_w'], True)}; let f2b = {torch_nd_push(inputs['ffn2_b'], True)}")
            lines.append(f"let ln2_g = {torch_nd_push(inputs['ln2_g'], True)}; let ln2_b = {torch_nd_push(inputs['ln2_b'], True)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(
                f"let mha = bml.torch.MultiHeadAttention {{ q_proj: bml.torch.Linear {{ weight: qw, bias: qb, in_features: {dm}u64, out_features: {dm}u64 }}, k_proj: bml.torch.Linear {{ weight: kw, bias: kb, in_features: {dm}u64, out_features: {dm}u64 }}, v_proj: bml.torch.Linear {{ weight: vw, bias: vb, in_features: {dm}u64, out_features: {dm}u64 }}, out_proj: bml.torch.Linear {{ weight: ow, bias: ob, in_features: {dm}u64, out_features: {dm}u64 }}, embed_dim: {dm}u64, num_heads: {nh}u64, head_dim: {hd}u64 }}"
            )
            lines.append(
                f"let enc = bml.torch.TransformerEncoderLayer {{ self_attn: mha, norm1_gamma: ln1_g, norm1_beta: ln1_b, ffn1: bml.torch.Linear {{ weight: f1w, bias: f1b, in_features: {dm}u64, out_features: {dff}u64 }}, ffn2: bml.torch.Linear {{ weight: f2w, bias: f2b, in_features: {dff}u64, out_features: {dm}u64 }}, norm2_gamma: ln2_g, norm2_beta: ln2_b, d_model: {dm}u64, num_heads: {nh}u64, dim_feedforward: {dff}u64, eps: {eps} }}"
            )
            lines.append("let out_id = bml.torch.TransformerEncoderLayer.forward(enc, mut s, x_id, bml.torch.AttentionMask.Causal)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            outputs += [
                ("out", "jtensor_nd(s, out_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_q_w", "jgrad_nd(s, qw)", "jraw"),
                ("grad_ffn1_w", "jgrad_nd(s, f1w)", "jraw"),
                ("grad_ffn2_w", "jgrad_nd(s, f2w)", "jraw"),
                ("grad_ln1_g", "jgrad_nd(s, ln1_g)", "jraw"),
                ("grad_ln2_b", "jgrad_nd(s, ln2_b)", "jraw"),
            ]
        elif op == "clip_grad_norm":
            mn = flit(float(opts["max_norm"]), "f64")
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
            lines.append(f"let y_id = bml.torch.Session.leaf(mut s, {v['y']})?")
            lines.append(f"let w_id = bml.torch.Session.param(mut s, {v['W0']})?")
            lines.append(f"let b_id = bml.torch.Session.param(mut s, {v['b0']})?")
            lines.append("let prod_id = bml.torch.matmul(mut s, x_id, w_id)?")
            lines.append("let pred_id = bml.torch.add(mut s, prod_id, b_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, pred_id, y_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append(f"let total_norm = bml.torch.clip_grad_norm(mut s, [w_id, b_id], {mn})?")
            lines.append("let grad_W = bml.torch.Session.grad(s, w_id)?")
            lines.append("let grad_b = bml.torch.Session.grad(s, b_id)?")
            outputs += [
                ("total_norm", "total_norm", "jf64"),
                ("grad_W", "grad_W", "jarray"),
                ("grad_b", "grad_b", "jarray"),
            ]
        elif op == "batch_norm2d_full":
            ch = int(opts["channels"])
            lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
            lines.append(f"let xe_id = {torch_nd_push(inputs['X_eval'], False)}")
            lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
            lines.append(f"let bn = bml.vision.BatchNorm2d.new(mut s, {ch}u64)?")
            lines.append(set_torch_param_line("bn.gamma", inputs["gamma"]))
            lines.append(set_torch_param_line("bn.beta", inputs["beta"]))
            lines.append("let out_tr_id = bml.vision.BatchNorm2d.forward_train(mut bn, mut s, x_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_tr_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            lines.append("let out_ev_id = bml.vision.BatchNorm2d.forward_infer(bn, mut s, xe_id)?")
            lines.append("let rm_vec = bml.array.Vector.from_f64(bn.running_mean.clone())")
            lines.append("let rv_vec = bml.array.Vector.from_f64(bn.running_var.clone())")
            outputs += [
                ("out_train", "jtensor_nd(s, out_tr_id)", "jraw"),
                ("running_mean", "rm_vec", "jvec_f64"),
                ("running_var", "rv_vec", "jvec_f64"),
                ("out_eval", "jtensor_nd(s, out_ev_id)", "jraw"),
                ("loss", "loss", "jf64"),
                ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                ("grad_gamma", "jgrad_nd(s, bn.gamma)", "jraw"),
                ("grad_beta", "jgrad_nd(s, bn.beta)", "jraw"),
            ]
        elif op == "error_leaf_nan":
            lines.append(f"let _ = bml.torch.Session.leaf(mut s, {v['a']})?")
        elif op == "gguf_quantized_decode":
            gguf_hex_lit = json.dumps(str(inputs["gguf_hex"]))
            lines.append(f"let raw = hex_to_bytes({gguf_hex_lit})?")
            lines.append("let q8_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q8_0\", true)?")
            lines.append("let q40_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q4_0\", true)?")
            lines.append("let q41_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q4_1\", false)?")
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
            lines.append(f"let xh_id = bml.torch.Session.leaf(mut s, {v['X_half']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
            lines.append("let y8 = bml.torch.matmul(mut s, q8_id, x_id)?")
            lines.append("let y40 = bml.torch.matmul(mut s, q40_id, x_id)?")
            lines.append("let y41 = bml.torch.matmul(mut s, q41_id, xh_id)?")
            lines.append("let out_id = bml.torch.add(mut s, bml.torch.add(mut s, y8, y40)?, y41)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            lines.append("let w_q8_0 = bml.torch.Session.tensor(s, q8_id)?")
            lines.append("let w_q4_0 = bml.torch.Session.tensor(s, q40_id)?")
            lines.append("let w_q4_1 = bml.torch.Session.tensor(s, q41_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            lines.append("let grad_q8_0 = bml.torch.Session.grad(s, q8_id)?")
            lines.append("let grad_q4_0 = bml.torch.Session.grad(s, q40_id)?")
            outputs += [
                ("w_q8_0", "w_q8_0", "jarray"),
                ("w_q4_0", "w_q4_0", "jarray"),
                ("w_q4_1", "w_q4_1", "jarray"),
                ("out", "out", "jarray"),
                ("loss", "loss", "jf64"),
                ("grad_q8_0", "grad_q8_0", "jarray"),
                ("grad_q4_0", "grad_q4_0", "jarray"),
            ]
        elif op == "error_gguf_truncated":
            raw_hex_lit = json.dumps(str(inputs["raw_hex"]))
            nel = int(opts["numel"])
            lines.append(f"let raw = hex_to_bytes({raw_hex_lit})?")
            lines.append(f"let _ = bml.torch.dequantize_q4_0(raw.view_of(), {nel}u64)?")
        elif op == "tensor_backend_parity":
            t_lit = ", ".join(f"{int(t)}u64" for t in opts["targets"])
            lr_v = flit(float(opts["lr"]), "f64")
            wd_v = flit(float(opts["weight_decay"]), "f64")
            x_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["X"]["data"]))
            cw_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["conv_w"]["data"]))
            lines.append(f"let x_vals: Vec<f64> = [{x_flat}]")
            lines.append(f"let cw_vals: Vec<f64> = [{cw_flat}]")
            lines.append(
                f"let (logits, loss, grad_cw, grad_lw, upd_lw, rm_vec, rv_vec, pci_cnt, scaler_ok) = run_tensor_backend_parity_case(x_vals.view_of(), cw_vals.view_of(), {v['conv_b']}, {v['bn_g']}, {v['bn_b']}, {v['lin_w']}, {v['lin_b']}, [{t_lit}], {lr_v}, {wd_v})?"
            )
            outputs += [
                ("logits", "logits", "jarray"),
                ("loss", "loss", "jf64"),
                ("grad_conv_w", "grad_cw", "jndarray"),
                ("grad_lin_w", "grad_lw", "jarray"),
                ("updated_lin_w", "upd_lw", "jarray"),
                ("running_mean", "rm_vec", "jvec_f64"),
                ("running_var", "rv_vec", "jvec_f64"),
                ("pci_transfers", "pci_cnt", "ju64"),
                ("fp16_scaler_skipped_and_recovered", "scaler_ok", "ju64"),
            ]
        elif op == "gguf_kquants_decode":
            gguf_hex_lit = json.dumps(str(inputs["gguf_hex"]))
            lines.append(f"let raw = hex_to_bytes({gguf_hex_lit})?")
            lines.append("let q4k_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q4_k\", true)?")
            lines.append("let q5k_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q5_k\", false)?")
            lines.append("let q6k_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q6_k\", false)?")
            lines.append("let q8k_id = bml.torch.load_gguf_tensor(mut s, raw.view_of(), \"w_q8_k\", false)?")
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
            lines.append("let y4 = bml.torch.matmul(mut s, q4k_id, x_id)?")
            lines.append("let y5 = bml.torch.matmul(mut s, q5k_id, x_id)?")
            lines.append("let y6 = bml.torch.matmul(mut s, q6k_id, x_id)?")
            lines.append("let y8 = bml.torch.matmul(mut s, q8k_id, x_id)?")
            lines.append("let sum45 = bml.torch.add(mut s, y4, y5)?")
            lines.append("let sum68 = bml.torch.add(mut s, y6, y8)?")
            lines.append("let out_id = bml.torch.add(mut s, sum45, sum68)?")
            lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
            lines.append("let w_q4_k = bml.torch.Session.tensor(s, q4k_id)?")
            lines.append("let w_q5_k = bml.torch.Session.tensor(s, q5k_id)?")
            lines.append("let w_q6_k = bml.torch.Session.tensor(s, q6k_id)?")
            lines.append("let w_q8_k = bml.torch.Session.tensor(s, q8k_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            lines.append("let grad_q4_k = bml.torch.Session.grad(s, q4k_id)?")
            outputs += [
                ("w_q4_k", "w_q4_k", "jarray"),
                ("w_q5_k", "w_q5_k", "jarray"),
                ("w_q6_k", "w_q6_k", "jarray"),
                ("w_q8_k", "w_q8_k", "jarray"),
                ("out", "out", "jarray"),
                ("loss", "loss", "jf64"),
                ("grad_q4_k", "grad_q4_k", "jarray"),
            ]
        elif op == "safetensors_roundtrip":
            st_hex_lit = json.dumps(str(inputs["st_hex"]))
            lines.append(f"let raw = hex_to_bytes({st_hex_lit})?")
            lines.append("let st0 = bml.torch.decode_safetensors(raw.view_of())?")
            lines.append("let re = bml.torch.encode_safetensors(st0)?")
            lines.append("let st = bml.torch.decode_safetensors(re.view_of())?")
            lines.append("let roundtrip_ok: u64 = if st == st0 { 1u64 } else { 0u64 }")
            lines.append("let meta_format = \"\"")
            lines.append("let meta_source = \"\"")
            lines.append("for m in st.metadata {")
            lines.append("    if m.key == \"format\" { meta_format = m.value.clone() }")
            lines.append("    if m.key == \"source\" { meta_source = m.value.clone() }")
            lines.append("}")
            lines.append("let t_f64 = bml.array.NdArray.from_f64([1u64], [0.0f64])?")
            lines.append("let t_f32 = bml.array.NdArray.from_f64([1u64], [0.0f64])?")
            lines.append("let t_f16 = bml.array.Vector.from_f64([])")
            lines.append("let t_bf16 = bml.array.Vector.from_f64([])")
            lines.append("let t_i64 = bml.array.Vector.from_f64([])")
            lines.append("let t_u8 = bml.array.Vector.from_f64([])")
            lines.append("for te in st.tensors {")
            lines.append("    if te.name == \"t_f64\" { t_f64 = bml.array.NdArray.from_f64(te.shape, te.to_f64_vec()?)? }")
            lines.append("    if te.name == \"t_f32\" { t_f32 = bml.array.NdArray.from_f64(te.shape, te.to_f64_vec()?)? }")
            lines.append("    if te.name == \"t_f16\" { t_f16 = bml.array.Vector.from_f64(te.to_f64_vec()?) }")
            lines.append("    if te.name == \"t_bf16\" { t_bf16 = bml.array.Vector.from_f64(te.to_f64_vec()?) }")
            lines.append("    if te.name == \"t_i64\" { let vs: Vec<f64> = []; for iv in te.to_i64_vec()? { vs.push(iv.to_f64()) }; t_i64 = bml.array.Vector.from_f64(vs) }")
            lines.append("    if te.name == \"t_u8\" { let vs: Vec<f64> = []; for uv in te.to_u8_vec()? { vs.push(uv.to_u64().to_f64()) }; t_u8 = bml.array.Vector.from_f64(vs) }")
            lines.append("}")
            outputs += [
                ("t_f64", "t_f64", "jndarray"),
                ("t_f32", "t_f32", "jndarray"),
                ("t_f16", "t_f16", "jvec_f64"),
                ("t_bf16", "t_bf16", "jvec_f64"),
                ("t_i64", "t_i64", "jvec_i64"),
                ("t_u8", "t_u8", "jvec_i64"),
                ("meta_format", "meta_format", "jstr"),
                ("meta_source", "meta_source", "jstr"),
                ("roundtrip_ok", "roundtrip_ok", "ju64"),
            ]
        elif op == "rmsnorm_rope_swiglu_gqa":
            eps_v = flit(float(opts["eps"]), "f64")
            theta_v = flit(float(opts["rope_theta"]), "f64")
            x_rope_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["x_rope"]["data"]))
            lines.append(f"let rms = bml.llm.RmsNorm.from_weights({v['w_rms']}.to_f64_vec(), {eps_v})?")
            lines.append(f"let x_rms_v = {v['x_rms']}.to_f64_vec()")
            lines.append(f"let dy_rms_v = {v['dy_rms']}.to_f64_vec()")
            lines.append("let rms_y_v = bml.llm.RmsNorm.forward(rms, x_rms_v.view_of(), 2u64)?")
            lines.append("let (rms_dx_v, rms_dw_v) = bml.llm.RmsNorm.backward(rms, x_rms_v.view_of(), dy_rms_v.view_of(), 2u64)?")
            lines.append("let rms_y = bml.array.Array.from_f64(2u64, 8u64, rms_y_v)?")
            lines.append("let rms_dx = bml.array.Array.from_f64(2u64, 8u64, rms_dx_v)?")
            lines.append("let rms_dw = bml.array.Vector.from_f64(rms_dw_v)")
            lines.append(f"let xr_neox: Vec<f64> = [{x_rope_flat}]")
            lines.append("let xr_inter = xr_neox.clone()")
            lines.append(f"let rope_n = bml.llm.RotaryEmbedding.new(4u64, 8u64, {theta_v}, .NeoX)?")
            lines.append(f"let rope_i = bml.llm.RotaryEmbedding.new(4u64, 8u64, {theta_v}, .Interleaved)?")
            lines.append("bml.llm.RotaryEmbedding.apply_in_place(rope_n, mut xr_neox.view_of_mut(), 3u64, 2u64, 0u64)?")
            lines.append("bml.llm.RotaryEmbedding.apply_in_place(rope_i, mut xr_inter.view_of_mut(), 3u64, 2u64, 0u64)?")
            lines.append("let rope_neox = bml.array.NdArray.from_f64([3u64, 2u64, 4u64], xr_neox)?")
            lines.append("let rope_interleaved = bml.array.NdArray.from_f64([3u64, 2u64, 4u64], xr_inter)?")
            lines.append(f"let mlp = bml.llm.SwiGluMlp.from_weights(8u64, 12u64, {v['w_gate']}.to_f64_vec(), {v['w_up']}.to_f64_vec(), {v['w_down']}.to_f64_vec())?")
            lines.append("let swiglu_v = bml.llm.SwiGluMlp.forward(mlp, x_rms_v.view_of(), 2u64)?")
            lines.append("let swiglu_y = bml.array.Array.from_f64(2u64, 8u64, swiglu_v)?")
            lines.append(f"let gqa = bml.llm.GroupedQueryAttention.from_weights(16u64, 4u64, 2u64, 4u64, {v['w_q']}.to_f64_vec(), {v['w_k']}.to_f64_vec(), {v['w_v']}.to_f64_vec(), {v['w_o']}.to_f64_vec(), .None, .None, .None, .None)?")
            lines.append(f"let x_gqa_v = {v['x_gqa']}.to_f64_vec()")
            lines.append("let gqa_pf_v = bml.llm.GroupedQueryAttention.forward_prefill(gqa, x_gqa_v.view_of(), 3u64, rope_n, 0u64, true)?")
            lines.append("let gqa_prefill = bml.array.Array.from_f64(3u64, 16u64, gqa_pf_v)?")
            lines.append("let kv = bml.llm.KvCache.new(8u64, 2u64, 4u64)?")
            lines.append("let gqa_c_all: Vec<f64> = []")
            lines.append("for t in 0..3u64 {")
            lines.append("    let step_v = bml.llm.GroupedQueryAttention.forward_cached(gqa, x_gqa_v[(t * 16u64)..((t + 1u64) * 16u64)], 1u64, rope_n, mut kv)?")
            lines.append("    for sv in step_v { gqa_c_all.push(sv) }")
            lines.append("}")
            lines.append("let gqa_cached = bml.array.Array.from_f64(3u64, 16u64, gqa_c_all)?")
            outputs += [
                ("rms_y", "rms_y", "jarray"),
                ("rms_dx", "rms_dx", "jarray"),
                ("rms_dw", "rms_dw", "jvec_f64"),
                ("rope_neox", "rope_neox", "jndarray"),
                ("rope_interleaved", "rope_interleaved", "jndarray"),
                ("swiglu_y", "swiglu_y", "jarray"),
                ("gqa_prefill", "gqa_prefill", "jarray"),
                ("gqa_cached", "gqa_cached", "jarray"),
            ]
        elif op == "tokenizer_bpe_utf8_and_specials":
            lines.append("let vocab: Vec<str> = []")
            lines.append("for b in 0..256u64 { vocab.push(bml.tokenizer.gpt2_byte_str(b.to_u8())) }")
            for tok_str in opts["extra_vocab"]:
                hx = tok_str.encode("utf-8").hex()
                lines.append(f'vocab.push(utf8_from_hex("{hx}")?)')
            lines.append("let merges: Vec<(str, str)> = []")
            for lhs, rhs in opts["merges"]:
                lhx = lhs.encode("utf-8").hex()
                rhx = rhs.encode("utf-8").hex()
                lines.append(f'merges.push((utf8_from_hex("{lhx}")?, utf8_from_hex("{rhx}")?))')
            lines.append("let specials: Vec<bml.tokenizer.SpecialToken> = []")
            for sid, sp_str in opts["specials"]:
                shx = sp_str.encode("utf-8").hex()
                lines.append(f'specials.push(bml.tokenizer.SpecialToken {{ id: {int(sid)}u32, content: utf8_from_hex("{shx}")? }})')
            bos_id = int(opts["bos_id"])
            eos_id = int(opts["eos_id"])
            unk_id = int(opts["unk_id"])
            lines.append(
                f"let tok = bml.tokenizer.BpeTokenizer.new(vocab, merges, specials, .Some({bos_id}u32), .Some({eos_id}u32), .Some({unk_id}u32), .None, true, true)?"
            )
            a_hx = str(inputs["ascii_text"]).encode("utf-8").hex()
            u_hx = str(inputs["utf8_text"]).encode("utf-8").hex()
            p_hx = str(inputs["special_text"]).encode("utf-8").hex()
            lines.append(f'let ascii_text = utf8_from_hex("{a_hx}")?')
            lines.append(f'let utf8_text = utf8_from_hex("{u_hx}")?')
            lines.append(f'let special_text = utf8_from_hex("{p_hx}")?')
            lines.append("let ascii_ids = tok.encode(ascii_text, false)?")
            lines.append("let ascii_ids_special = tok.encode(ascii_text, true)?")
            lines.append("let ascii_dec_skip = tok.decode(ascii_ids_special, true)?")
            lines.append("let ascii_dec_keep = tok.decode(ascii_ids_special, false)?")
            lines.append("let utf8_ids = tok.encode(utf8_text, false)?")
            lines.append("let utf8_roundtrip = tok.decode(utf8_ids, false)?")
            lines.append("let special_ids = tok.encode(special_text, true)?")
            lines.append("let special_dec_skip = tok.decode(special_ids, true)?")
            lines.append("let special_dec_keep = tok.decode(special_ids, false)?")
            outputs += [
                ("ascii_ids", "ascii_ids", "jvec_u32"),
                ("ascii_ids_special", "ascii_ids_special", "jvec_u32"),
                ("ascii_dec_skip", "ascii_dec_skip", "jstr"),
                ("ascii_dec_keep", "ascii_dec_keep", "jstr"),
                ("utf8_ids", "utf8_ids", "jvec_u32"),
                ("utf8_roundtrip", "utf8_roundtrip", "jstr"),
                ("special_ids", "special_ids", "jvec_u32"),
                ("special_dec_skip", "special_dec_skip", "jstr"),
                ("special_dec_keep", "special_dec_keep", "jstr"),
            ]
        elif op == "tokenizer_unigram_viterbi_dp":
            lines.append("let vocab: Vec<str> = []")
            for tok_str in opts["vocab"]:
                hx = tok_str.encode("utf-8").hex()
                lines.append(f'vocab.push(utf8_from_hex("{hx}")?)')
            sc_lit = ", ".join(flit(float(val), "f64") for val in opts["scores"])
            lines.append(f"let scores: Vec<f64> = [{sc_lit}]")
            bos_id = int(opts["bos_id"])
            eos_id = int(opts["eos_id"])
            unk_id = int(opts["unk_id"])
            dp_lit = "true" if opts["add_dummy_prefix"] else "false"
            lines.append(
                f"let tok = bml.tokenizer.UnigramTokenizer.new(vocab, scores, [], .Some({bos_id}u32), .Some({eos_id}u32), .Some({unk_id}u32), .None, {dp_lit})?"
            )
            vt_hx = str(inputs["viterbi_text"]).encode("utf-8").hex()
            ut_hx = str(inputs["unk_text"]).encode("utf-8").hex()
            lines.append(f'let viterbi_text = utf8_from_hex("{vt_hx}")?')
            lines.append(f'let unk_text = utf8_from_hex("{ut_hx}")?')
            lines.append("let viterbi_ids = tok.encode(viterbi_text, false)?")
            lines.append("let viterbi_ids_special = tok.encode(viterbi_text, true)?")
            lines.append("let viterbi_roundtrip = tok.decode(viterbi_ids, false)?")
            lines.append("let viterbi_dec_skip = tok.decode(viterbi_ids_special, true)?")
            lines.append("let viterbi_dec_keep = tok.decode(viterbi_ids_special, false)?")
            lines.append("let unk_ids = tok.encode(unk_text, false)?")
            lines.append("let unk_decoded = tok.decode(unk_ids, false)?")
            outputs += [
                ("viterbi_ids", "viterbi_ids", "jvec_u32"),
                ("viterbi_ids_special", "viterbi_ids_special", "jvec_u32"),
                ("viterbi_roundtrip", "viterbi_roundtrip", "jstr"),
                ("viterbi_dec_skip", "viterbi_dec_skip", "jstr"),
                ("viterbi_dec_keep", "viterbi_dec_keep", "jstr"),
                ("unk_ids", "unk_ids", "jvec_u32"),
                ("unk_decoded", "unk_decoded", "jstr"),
            ]
        elif op == "tokenizer_hf_json_and_gguf_vocab":
            hf_hx = str(inputs["hf_json"]).encode("utf-8").hex()
            gguf_hx = str(inputs["gguf_hex"])
            txt_hx = str(inputs["text"]).encode("utf-8").hex()
            lines.append(f'let hf_raw = hex_to_bytes("{hf_hx}")?')
            lines.append(f'let gguf_raw = hex_to_bytes("{gguf_hx}")?')
            lines.append(f'let text = utf8_from_hex("{txt_hx}")?')
            lines.append("let hf_tok = bml.tokenizer.load_hf_tokenizer_json(hf_raw.view_of())?")
            lines.append("let gguf_tok = bml.tokenizer.load_gguf_tokenizer(gguf_raw.view_of())?")
            lines.append("let hf_ids = hf_tok.encode(text, false)?")
            lines.append("let gguf_ids = gguf_tok.encode(text, false)?")
            lines.append("let hf_ids_special = hf_tok.encode(text, true)?")
            lines.append("let gguf_ids_special = gguf_tok.encode(text, true)?")
            lines.append("let hf_decoded = hf_tok.decode(hf_ids_special, true)?")
            lines.append("let gguf_decoded = gguf_tok.decode(gguf_ids_special, true)?")
            lines.append("let hf_decoded_keep = hf_tok.decode(hf_ids_special, false)?")
            lines.append("let gguf_decoded_keep = gguf_tok.decode(gguf_ids_special, false)?")
            lines.append(
                "let parity_ok: u64 = if hf_ids == gguf_ids && hf_ids_special == gguf_ids_special && hf_tok.vocab_size() == gguf_tok.vocab_size() { 1u64 } else { 0u64 }"
            )
            outputs += [
                ("hf_ids", "hf_ids", "jvec_u32"),
                ("gguf_ids", "gguf_ids", "jvec_u32"),
                ("hf_ids_special", "hf_ids_special", "jvec_u32"),
                ("gguf_ids_special", "gguf_ids_special", "jvec_u32"),
                ("hf_decoded", "hf_decoded", "jstr"),
                ("gguf_decoded", "gguf_decoded", "jstr"),
                ("hf_decoded_keep", "hf_decoded_keep", "jstr"),
                ("gguf_decoded_keep", "gguf_decoded_keep", "jstr"),
                ("parity_ok", "parity_ok", "ju64"),
            ]
        elif op == "llm_rope_interleaved_vs_neox":
            seq_len = int(opts["seq_len"])
            n_heads = int(opts["n_heads"])
            head_dim = int(opts["head_dim"])
            max_seq = int(opts["max_seq_len"])
            start_pos = int(opts["start_pos"])
            theta_v = flit(float(opts["rope_theta"]), "f64")
            x_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["x"]["data"]))
            lines.append(f"let x_raw: Vec<f64> = [{x_flat}]")
            lines.append(f"let rope_n = bml.llm.RotaryEmbedding.new({head_dim}u64, {max_seq}u64, {theta_v}, .NeoX)?")
            lines.append(f"let rope_i = bml.llm.RotaryEmbedding.new({head_dim}u64, {max_seq}u64, {theta_v}, .Interleaved)?")
            lines.append(
                f"let y_neox = bml.llm.RotaryEmbedding.apply(rope_n, x_raw.view_of(), {seq_len}u64, {n_heads}u64, {start_pos}u64)?"
            )
            lines.append(
                f"let y_inter = bml.llm.RotaryEmbedding.apply(rope_i, x_raw.view_of(), {seq_len}u64, {n_heads}u64, {start_pos}u64)?"
            )
            lines.append(f"let rope_neox = bml.array.NdArray.from_vec_f64([{seq_len}u64, {n_heads}u64, {head_dim}u64], move y_neox)?")
            lines.append(f"let rope_interleaved = bml.array.NdArray.from_vec_f64([{seq_len}u64, {n_heads}u64, {head_dim}u64], move y_inter)?")
            outputs += [
                ("rope_neox", "rope_neox", "jndarray"),
                ("rope_interleaved", "rope_interleaved", "jndarray"),
            ]
        elif op == "llm_gqa_kv_cache_prefill_step_parity":
            arch = json.dumps(str(opts["architecture"]))
            vocab_sz = int(opts["vocab_size"])
            hid = int(opts["hidden_size"])
            inter = int(opts["intermediate_size"])
            n_lay = int(opts["n_layers"])
            n_h = int(opts["n_heads"])
            n_kv = int(opts["n_kv_heads"])
            hd = int(opts["head_dim"])
            max_seq = int(opts["max_seq_len"])
            eps_v = flit(float(opts["rms_norm_eps"]), "f64")
            theta_v = flit(float(opts["rope_theta"]), "f64")
            seed_v = int(opts["seed"])
            p_toks = [int(x) for x in inputs["prompt_tokens"]["data"]]
            s_toks = [int(x) for x in inputs["step_tokens"]["data"]]
            all_toks = p_toks + s_toks
            all_lit = ", ".join(f"{t}u64" for t in all_toks)
            p_lit = ", ".join(f"{t}u64" for t in p_toks)
            lines.append("let cfg = bml.llm.LlamaConfig {")
            lines.append(f"    architecture: {arch},")
            lines.append(f"    vocab_size: {vocab_sz}u64,")
            lines.append(f"    hidden_size: {hid}u64,")
            lines.append(f"    intermediate_size: {inter}u64,")
            lines.append(f"    n_layers: {n_lay}u64,")
            lines.append(f"    n_heads: {n_h}u64,")
            lines.append(f"    n_kv_heads: {n_kv}u64,")
            lines.append(f"    head_dim: {hd}u64,")
            lines.append(f"    max_seq_len: {max_seq}u64,")
            lines.append(f"    rms_norm_eps: {eps_v},")
            lines.append(f"    rope_theta: {theta_v},")
            lines.append("    rope_mode: .Interleaved,")
            lines.append("    tie_word_embeddings: true,")
            lines.append("    attention_bias: true,")
            lines.append("}")
            lines.append(f"let model = bml.llm.LlamaModel.new(cfg, {seed_v}u64)?")
            lines.append(f"let pf_v = bml.llm.LlamaModel.forward_prefill(model, [{all_lit}])?")
            lines.append(f"let prefill_logits = bml.array.Array.from_vec_f64({len(all_toks)}u64, {vocab_sz}u64, move pf_v)?")
            lines.append("let cache = bml.llm.LlamaModel.new_kv_cache(model)?")
            lines.append(f"let pfc_v = bml.llm.LlamaModel.forward_prefill_cached(model, [{p_lit}], mut cache)?")
            lines.append(f"let prefill_cached_logits = bml.array.Array.from_vec_f64({len(p_toks)}u64, {vocab_sz}u64, move pfc_v)?")
            lines.append(f"let st1_v = bml.llm.LlamaModel.forward_step(model, {s_toks[0]}u64, mut cache)?")
            lines.append(f"let st2_v = bml.llm.LlamaModel.forward_step(model, {s_toks[1]}u64, mut cache)?")
            lines.append("let step1_logits = bml.array.Vector.from_vec_f64(move st1_v)")
            lines.append("let step2_logits = bml.array.Vector.from_vec_f64(move st2_v)")
            outputs += [
                ("prefill_logits", "prefill_logits", "jarray"),
                ("prefill_cached_logits", "prefill_cached_logits", "jarray"),
                ("step1_logits", "step1_logits", "jvec_f64"),
                ("step2_logits", "step2_logits", "jvec_f64"),
            ]
        elif op == "llm_untied_head_and_rmsnorm":
            arch = json.dumps(str(opts["architecture"]))
            vocab_sz = int(opts["vocab_size"])
            hid = int(opts["hidden_size"])
            inter = int(opts["intermediate_size"])
            n_lay = int(opts["n_layers"])
            n_h = int(opts["n_heads"])
            n_kv = int(opts["n_kv_heads"])
            hd = int(opts["head_dim"])
            max_seq = int(opts["max_seq_len"])
            eps_v = flit(float(opts["rms_norm_eps"]), "f64")
            theta_v = flit(float(opts["rope_theta"]), "f64")
            seed_v = int(opts["seed"])
            toks = [int(x) for x in inputs["tokens"]["data"]]
            tok_lit = ", ".join(f"{t}u64" for t in toks)
            rms_rows, rms_dim = [int(d) for d in inputs["x_rms"]["shape"]]
            lines.append("let cfg = bml.llm.LlamaConfig {")
            lines.append(f"    architecture: {arch},")
            lines.append(f"    vocab_size: {vocab_sz}u64,")
            lines.append(f"    hidden_size: {hid}u64,")
            lines.append(f"    intermediate_size: {inter}u64,")
            lines.append(f"    n_layers: {n_lay}u64,")
            lines.append(f"    n_heads: {n_h}u64,")
            lines.append(f"    n_kv_heads: {n_kv}u64,")
            lines.append(f"    head_dim: {hd}u64,")
            lines.append(f"    max_seq_len: {max_seq}u64,")
            lines.append(f"    rms_norm_eps: {eps_v},")
            lines.append(f"    rope_theta: {theta_v},")
            lines.append("    rope_mode: .NeoX,")
            lines.append("    tie_word_embeddings: false,")
            lines.append("    attention_bias: false,")
            lines.append("}")
            lines.append(f"let model = bml.llm.LlamaModel.new(cfg, {seed_v}u64)?")
            lines.append(f"let pf_v = bml.llm.LlamaModel.forward_prefill(model, [{tok_lit}])?")
            lines.append(f"let prefill_logits = bml.array.Array.from_vec_f64({len(toks)}u64, {vocab_sz}u64, move pf_v)?")
            lines.append(f"let rms = bml.llm.RmsNorm.from_weights({v['w_rms']}.to_f64_vec(), {eps_v})?")
            lines.append(f"let x_rms_v = {v['x_rms']}.to_f64_vec()")
            lines.append(f"let dy_rms_v = {v['dy_rms']}.to_f64_vec()")
            lines.append(f"let rms_y_v = bml.llm.RmsNorm.forward(rms, x_rms_v.view_of(), {rms_rows}u64)?")
            lines.append(f"let (rms_dx_v, rms_dw_v) = bml.llm.RmsNorm.backward(rms, x_rms_v.view_of(), dy_rms_v.view_of(), {rms_rows}u64)?")
            lines.append(f"let rms_y = bml.array.Array.from_vec_f64({rms_rows}u64, {rms_dim}u64, move rms_y_v)?")
            lines.append(f"let rms_dx = bml.array.Array.from_vec_f64({rms_rows}u64, {rms_dim}u64, move rms_dx_v)?")
            lines.append("let rms_dw = bml.array.Vector.from_vec_f64(move rms_dw_v)")
            outputs += [
                ("prefill_logits", "prefill_logits", "jarray"),
                ("rms_y", "rms_y", "jarray"),
                ("rms_dx", "rms_dx", "jarray"),
                ("rms_dw", "rms_dw", "jvec_f64"),
            ]
        elif op == "llm_gguf_q8_0_and_q4_0_model_parity":
            gguf_hx = str(inputs["gguf_hex"])
            p_toks = [int(x) for x in inputs["prompt_tokens"]["data"]]
            st_tok = int(inputs["step_token"])
            all_toks = p_toks + [st_tok]
            all_lit = ", ".join(f"{t}u64" for t in all_toks)
            p_lit = ", ".join(f"{t}u64" for t in p_toks)
            lines.append(f'let raw = hex_to_bytes("{gguf_hx}")?')
            lines.append("let model = bml.llm.LlamaModel.from_gguf(raw.view_of())?")
            lines.append("let vocab_sz = model.config.vocab_size")
            lines.append(f"let pf_v = bml.llm.LlamaModel.forward_prefill(model, [{all_lit}])?")
            lines.append(f"let prefill_logits = bml.array.Array.from_vec_f64({len(all_toks)}u64, vocab_sz, move pf_v)?")
            lines.append("let cache = bml.llm.LlamaModel.new_kv_cache(model)?")
            lines.append(f"let pfc_v = bml.llm.LlamaModel.forward_prefill_cached(model, [{p_lit}], mut cache)?")
            lines.append(f"let prefill_cached_logits = bml.array.Array.from_vec_f64({len(p_toks)}u64, vocab_sz, move pfc_v)?")
            lines.append(f"let st_v = bml.llm.LlamaModel.forward_step(model, {st_tok}u64, mut cache)?")
            lines.append("let step_logits = bml.array.Vector.from_vec_f64(move st_v)")
            outputs += [
                ("prefill_logits", "prefill_logits", "jarray"),
                ("prefill_cached_logits", "prefill_cached_logits", "jarray"),
                ("step_logits", "step_logits", "jvec_f64"),
            ]
        elif op == "llm_lora_adapter_forward_backward_merge":
            rank = int(opts["rank"])
            alpha_v = flit(float(opts["alpha"]), "f64")
            lr_v = flit(float(opts["lr"]), "f64")
            wd_v = flit(float(opts["weight_decay"]), "f64")
            seed0 = int(opts["seed0"])
            seed1 = int(opts["seed1"])
            lines.append(
                f"let (initial_out, loss_step0, loss_step1, unmerged_out, merged_out, lora_a0, lora_b0, base_frozen_ok) = run_lora_adapter_parity_case({v['X']}, {v['Y']}, {v['w0']}, {v['b0']}, {v['w1']}, {rank}u64, {alpha_v}, {lr_v}, {wd_v}, {seed0}u64, {seed1}u64)?"
            )
            outputs += [
                ("initial_out", "initial_out", "jarray"),
                ("loss_step0", "loss_step0", "jf64"),
                ("loss_step1", "loss_step1", "jf64"),
                ("unmerged_out", "unmerged_out", "jarray"),
                ("merged_out", "merged_out", "jarray"),
                ("lora_a0", "lora_a0", "jarray"),
                ("lora_b0", "lora_b0", "jarray"),
                ("base_frozen_ok", "base_frozen_ok", "ju64"),
            ]
        elif op == "llm_error_token_out_of_vocab":
            vocab_sz = int(opts["vocab_size"])
            toks = [int(x) for x in inputs["tokens"]["data"]]
            tok_lit = ", ".join(f"{t}u64" for t in toks)
            lines.append("let cfg = bml.llm.LlamaConfig {")
            lines.append("    architecture: \"llama\",")
            lines.append(f"    vocab_size: {vocab_sz}u64,")
            lines.append("    hidden_size: 8u64,")
            lines.append("    intermediate_size: 16u64,")
            lines.append("    n_layers: 1u64,")
            lines.append("    n_heads: 2u64,")
            lines.append("    n_kv_heads: 2u64,")
            lines.append("    head_dim: 4u64,")
            lines.append("    max_seq_len: 8u64,")
            lines.append("    rms_norm_eps: 1.0e-5f64,")
            lines.append("    rope_theta: 10000.0f64,")
            lines.append("    rope_mode: .NeoX,")
            lines.append("    tie_word_embeddings: true,")
            lines.append("    attention_bias: false,")
            lines.append("}")
            lines.append("let model = bml.llm.LlamaModel.new(cfg, 123u64)?")
            lines.append(f"let _ = bml.llm.LlamaModel.forward_prefill(model, [{tok_lit}])?")
        elif op == "tokenizer_error_malformed_hf_json":
            bad_hx = str(inputs["malformed_json"]).encode("utf-8").hex()
            lines.append(f'let bad_raw = hex_to_bytes("{bad_hx}")?')
            lines.append("let _ = bml.tokenizer.load_hf_tokenizer_json(bad_raw.view_of())?")
        elif op == "llm_kquant_q4k_q6k_forward":
            gguf_hx = str(inputs["gguf_hex"])
            p_toks = [int(x) for x in inputs["prompt_tokens"]["data"]]
            st_tok = int(inputs["step_token"])
            all_toks = p_toks + [st_tok]
            all_lit = ", ".join(f"{t}u64" for t in all_toks)
            p_lit = ", ".join(f"{t}u64" for t in p_toks)
            lines.append(f'let raw = hex_to_bytes("{gguf_hx}")?')
            lines.append("let model = bml.llm.QuantLlamaModel.from_gguf(raw.view_of())?")
            lines.append("let vocab_sz = model.config.vocab_size")
            lines.append(f"let pf_v = bml.llm.QuantLlamaModel.forward_prefill(model, [{all_lit}])?")
            lines.append(f"let prefill_logits = bml.array.Array.from_vec_f64({len(all_toks)}u64, vocab_sz, move pf_v)?")
            lines.append("let cache = bml.llm.QuantLlamaModel.new_kv_cache(model)?")
            lines.append(f"let pfc_v = bml.llm.QuantLlamaModel.forward_prefill_cached(model, [{p_lit}], mut cache)?")
            lines.append(f"let prefill_cached_logits = bml.array.Array.from_vec_f64({len(p_toks)}u64, vocab_sz, move pfc_v)?")
            lines.append(f"let st_v = bml.llm.QuantLlamaModel.forward_step(model, {st_tok}u64, mut cache)?")
            lines.append("let step_logits = bml.array.Vector.from_vec_f64(move st_v)")
            lines.append(f"let emb_v = bml.llm.QuantLlamaModel.embed_tokens(model, [{all_lit}], .L2)?")
            lines.append("let embed_l2 = bml.array.Vector.from_vec_f64(move emb_v)")
            outputs += [
                ("prefill_logits", "prefill_logits", "jarray"),
                ("prefill_cached_logits", "prefill_cached_logits", "jarray"),
                ("step_logits", "step_logits", "jvec_f64"),
                ("embed_l2", "embed_l2", "jvec_f64"),
            ]
        elif op == "llm_lora_bmlr_merge_parity":
            gguf_hx = str(inputs["gguf_hex"])
            bmlr_hx = str(inputs["bmlr_hex"])
            p_toks = [int(x) for x in inputs["prompt_tokens"]["data"]]
            st_tok = int(inputs["step_token"])
            all_toks = p_toks + [st_tok]
            all_lit = ", ".join(f"{t}u64" for t in all_toks)
            p_lit = ", ".join(f"{t}u64" for t in p_toks)
            lines.append(f'let gguf_raw = hex_to_bytes("{gguf_hx}")?')
            lines.append(f'let bmlr_raw = hex_to_bytes("{bmlr_hx}")?')
            lines.append("let dmodel = bml.llm.LlamaModel.from_gguf(gguf_raw.view_of())?")
            lines.append("let qmodel = bml.llm.QuantLlamaModel.from_gguf(gguf_raw.view_of())?")
            lines.append("let dense_applied = bml.llm.LlamaModel.apply_lora_bytes(mut dmodel, bmlr_raw.view_of())?")
            lines.append("let quant_applied = bml.llm.QuantLlamaModel.apply_lora_bytes(mut qmodel, bmlr_raw.view_of())?")
            lines.append("let vocab_sz = dmodel.config.vocab_size")
            lines.append(f"let d_pf_v = bml.llm.LlamaModel.forward_prefill(dmodel, [{all_lit}])?")
            lines.append(f"let dense_prefill_logits = bml.array.Array.from_vec_f64({len(all_toks)}u64, vocab_sz, move d_pf_v)?")
            lines.append(f"let q_pf_v = bml.llm.QuantLlamaModel.forward_prefill(qmodel, [{all_lit}])?")
            lines.append(f"let quant_prefill_logits = bml.array.Array.from_vec_f64({len(all_toks)}u64, vocab_sz, move q_pf_v)?")
            lines.append("let dcache = bml.llm.LlamaModel.new_kv_cache(dmodel)?")
            lines.append(f"let _ = bml.llm.LlamaModel.forward_prefill_cached(dmodel, [{p_lit}], mut dcache)?")
            lines.append(f"let d_st_v = bml.llm.LlamaModel.forward_step(dmodel, {st_tok}u64, mut dcache)?")
            lines.append("let dense_step_logits = bml.array.Vector.from_vec_f64(move d_st_v)")
            lines.append("let qcache = bml.llm.QuantLlamaModel.new_kv_cache(qmodel)?")
            lines.append(f"let _ = bml.llm.QuantLlamaModel.forward_prefill_cached(qmodel, [{p_lit}], mut qcache)?")
            lines.append(f"let q_st_v = bml.llm.QuantLlamaModel.forward_step(qmodel, {st_tok}u64, mut qcache)?")
            lines.append("let quant_step_logits = bml.array.Vector.from_vec_f64(move q_st_v)")
            outputs += [
                ("dense_applied", "dense_applied", "ju64"),
                ("quant_applied", "quant_applied", "ju64"),
                ("dense_prefill_logits", "dense_prefill_logits", "jarray"),
                ("quant_prefill_logits", "quant_prefill_logits", "jarray"),
                ("dense_step_logits", "dense_step_logits", "jvec_f64"),
                ("quant_step_logits", "quant_step_logits", "jvec_f64"),
            ]
        elif op == "llm_stream_utf8_stop_chunks":
            gguf_hx = str(inputs["gguf_hex"])
            prompt_hx = str(inputs["prompt"]).encode("utf-8").hex()
            stop_hx = str(inputs["stop_string"]).encode("utf-8").hex()
            max_toks = int(opts["max_new_tokens"])
            lines.append(f'let gguf_raw = hex_to_bytes("{gguf_hx}")?')
            lines.append(f'let prompt = utf8_from_hex("{prompt_hx}")?')
            lines.append(f'let stop_s = utf8_from_hex("{stop_hx}")?')
            lines.append("let dgen = bml.llm.TextGenerator.from_gguf(gguf_raw.view_of())?")
            lines.append("let qgen = bml.llm.QuantTextGenerator.from_gguf(gguf_raw.view_of())?")
            lines.append(
                f"let opts_full = bml.llm.GenerateOptions {{ max_new_tokens: {max_toks}u64, sampling: bml.llm.SamplingConfig.greedy(), seed: 0u64 }}"
            )
            lines.append("let d_full = dgen.generate_streamed(prompt, opts_full)?")
            lines.append("let q_full = qgen.generate_streamed(prompt, opts_full)?")
            lines.append(
                f"let opts_stop_d = bml.llm.GenerateOptions {{ max_new_tokens: {max_toks}u64, sampling: bml.llm.SamplingConfig.greedy(), seed: 0u64, stop_strings: [stop_s.clone()] }}"
            )
            lines.append(
                f"let opts_stop_q = bml.llm.GenerateOptions {{ max_new_tokens: {max_toks}u64, sampling: bml.llm.SamplingConfig.greedy(), seed: 0u64, stop_strings: [stop_s] }}"
            )
            lines.append("let d_stop = dgen.generate_streamed(prompt, opts_stop_d)?")
            lines.append("let q_stop = qgen.generate_streamed(prompt, opts_stop_q)?")
            lines.append("let dense_full_deltas = std.text.join(d_full.deltas, \"|\")")
            lines.append("let quant_full_deltas = std.text.join(q_full.deltas, \"|\")")
            lines.append("let dense_stop_deltas = std.text.join(d_stop.deltas, \"|\")")
            lines.append("let quant_stop_deltas = std.text.join(q_stop.deltas, \"|\")")
            lines.append("let df_hit: u64 = if d_full.detail.hit_stop { 1u64 } else { 0u64 }")
            lines.append("let qf_hit: u64 = if q_full.detail.hit_stop { 1u64 } else { 0u64 }")
            lines.append("let ds_hit: u64 = if d_stop.detail.hit_stop { 1u64 } else { 0u64 }")
            lines.append("let qs_hit: u64 = if q_stop.detail.hit_stop { 1u64 } else { 0u64 }")
            lines.append(
                "let concat_and_utf8_ok: u64 = if concat_str_vec(d_full.deltas.view_of()) == d_full.detail.output.text && concat_str_vec(q_full.deltas.view_of()) == q_full.detail.output.text && concat_str_vec(d_stop.deltas.view_of()) == d_stop.detail.output.text && concat_str_vec(q_stop.deltas.view_of()) == q_stop.detail.output.text && has_no_fffd_in_chunks(d_full.deltas.view_of()) && has_no_fffd_in_chunks(q_full.deltas.view_of()) && has_no_fffd_in_chunks(d_stop.deltas.view_of()) && has_no_fffd_in_chunks(q_stop.deltas.view_of()) { 1u64 } else { 0u64 }"
            )
            outputs += [
                ("dense_full_text", "d_full.detail.output.text", "jstr"),
                ("quant_full_text", "q_full.detail.output.text", "jstr"),
                ("dense_full_deltas", "dense_full_deltas", "jstr"),
                ("quant_full_deltas", "quant_full_deltas", "jstr"),
                ("dense_full_hit_stop", "df_hit", "ju64"),
                ("quant_full_hit_stop", "qf_hit", "ju64"),
                ("dense_stop_text", "d_stop.detail.output.text", "jstr"),
                ("quant_stop_text", "q_stop.detail.output.text", "jstr"),
                ("dense_stop_deltas", "dense_stop_deltas", "jstr"),
                ("quant_stop_deltas", "quant_stop_deltas", "jstr"),
                ("dense_stop_hit_stop", "ds_hit", "ju64"),
                ("quant_stop_hit_stop", "qs_hit", "ju64"),
                ("concat_and_utf8_ok", "concat_and_utf8_ok", "ju64"),
            ]
        elif op == "flash_sdpa_causal_and_noncausal_lse":
            b_sz = int(opts["B"])
            h_sz = int(opts["H"])
            sq = int(opts["S_q"])
            sk = int(opts["S_k"])
            d_sz = int(opts["D"])
            sc_lit = flit(float(opts["scale"]), "f64")
            sds = [int(x) for x in inputs["seeds"]["data"]]
            numel = b_sz * h_sz * sq * d_sz
            lines.append(f"let q_v = gen_splitmix_vec_f64({numel}u64, {sds[0]}u64, {sc_lit})")
            lines.append(f"let k_v = gen_splitmix_vec_f64({numel}u64, {sds[1]}u64, {sc_lit})")
            lines.append(f"let v_v = gen_splitmix_vec_f64({numel}u64, {sds[2]}u64, {sc_lit})")
            lines.append(f"let t_v = gen_splitmix_vec_f64({numel}u64, {sds[3]}u64, {sc_lit})")
            lines.append(f"let qc_id = bml.torch.Session.leaf_4d(mut s, {b_sz}u64, {h_sz}u64, {sq}u64, {d_sz}u64, q_v.view_of())?")
            lines.append(f"let kc_id = bml.torch.Session.leaf_4d(mut s, {b_sz}u64, {h_sz}u64, {sk}u64, {d_sz}u64, k_v.view_of())?")
            lines.append(f"let vc_id = bml.torch.Session.leaf_4d(mut s, {b_sz}u64, {h_sz}u64, {sk}u64, {d_sz}u64, v_v.view_of())?")
            lines.append(f"let tc_id = bml.torch.Session.leaf_4d(mut s, {b_sz}u64, {h_sz}u64, {sq}u64, {d_sz}u64, t_v.view_of())?")
            lines.append("let oc_id = bml.torch.scaled_dot_product_attention(mut s, qc_id, kc_id, vc_id, bml.torch.AttentionMask.Causal)?")
            lines.append("let lc_id = bml.torch.mse(mut s, oc_id, tc_id)?")
            lines.append("bml.torch.Session.backward(mut s, lc_id)?")
            lines.append("let causal_loss = bml.torch.Session.tensor(s, lc_id)?.get(0u64, 0u64)?")
            lines.append("let su = bml.torch.Session.new()")
            lines.append(f"let qu_id = bml.torch.Session.leaf_4d(mut su, {b_sz}u64, {h_sz}u64, {sq}u64, {d_sz}u64, q_v.view_of())?")
            lines.append(f"let ku_id = bml.torch.Session.leaf_4d(mut su, {b_sz}u64, {h_sz}u64, {sk}u64, {d_sz}u64, k_v.view_of())?")
            lines.append(f"let vu_id = bml.torch.Session.leaf_4d(mut su, {b_sz}u64, {h_sz}u64, {sk}u64, {d_sz}u64, v_v.view_of())?")
            lines.append(f"let tu_id = bml.torch.Session.leaf_4d(mut su, {b_sz}u64, {h_sz}u64, {sq}u64, {d_sz}u64, t_v.view_of())?")
            lines.append("let ou_id = bml.torch.scaled_dot_product_attention(mut su, qu_id, ku_id, vu_id, bml.torch.AttentionMask.Unmasked)?")
            lines.append("let lu_id = bml.torch.mse(mut su, ou_id, tu_id)?")
            lines.append("bml.torch.Session.backward(mut su, lu_id)?")
            lines.append("let noncausal_loss = bml.torch.Session.tensor(su, lu_id)?.get(0u64, 0u64)?")
            outputs += [
                ("causal_out", "jtensor_nd(s, oc_id)", "jraw"),
                ("causal_loss", "causal_loss", "jf64"),
                ("causal_dQ", "jgrad_nd(s, qc_id)", "jraw"),
                ("causal_dK", "jgrad_nd(s, kc_id)", "jraw"),
                ("causal_dV", "jgrad_nd(s, vc_id)", "jraw"),
                ("noncausal_out", "jtensor_nd(su, ou_id)", "jraw"),
                ("noncausal_loss", "noncausal_loss", "jf64"),
                ("noncausal_dQ", "jgrad_nd(su, qu_id)", "jraw"),
                ("noncausal_dK", "jgrad_nd(su, ku_id)", "jraw"),
                ("noncausal_dV", "jgrad_nd(su, vu_id)", "jraw"),
            ]
        else:
            raise ValueError(f"unsupported torch operation {op}")
    elif module == "statsmodels":
        ai = "true" if opts.get("add_intercept", True) else "false"
        if op == "diagnostics_influence":
            lines.append(f"let ols = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}, {v['y']})?")
            lines.append(f"let diag = ols.diagnostics({v['X']})?")
            lines.append("let leverage = diag.leverage()")
            lines.append("let standardized_residuals = diag.standardized_residuals()")
            lines.append("let studentized_residuals = diag.studentized_residuals()")
            lines.append("let cooks_distance = diag.cooks_distance()")
            outputs += [
                ("leverage", "leverage", "jvec_f64"),
                ("standardized_residuals", "standardized_residuals", "jvec_f64"),
                ("studentized_residuals", "studentized_residuals", "jvec_f64"),
                ("cooks_distance", "cooks_distance", "jvec_f64"),
            ]
        elif op == "diagnostics_dw_jb_bp_vif":
            lines.append(f"let ols = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}, {v['y']})?")
            lines.append("let resid = ols.residuals()")
            lines.append("let dw = bml.statsmodels.durbin_watson(resid)?")
            lines.append("let jb = bml.statsmodels.jarque_bera(resid)?")
            lines.append(f"let bp = bml.statsmodels.breusch_pagan(resid, {v['X']}, {ai})?")
            lines.append(f"let vif = bml.statsmodels.variance_inflation_factors({v['X']})?")
            outputs += [
                ("durbin_watson", "dw", "jf64"),
                ("jb_stat", "jb.statistic()", "jf64"),
                ("jb_pvalue", "jb.pvalue()", "jf64"),
                ("jb_skew", "jb.skewness()", "jf64"),
                ("jb_kurtosis", "jb.kurtosis()", "jf64"),
                ("bp_lm", "bp.lm()", "jf64"),
                ("bp_lm_pvalue", "bp.lm_pvalue()", "jf64"),
                ("bp_fvalue", "bp.fvalue()", "jf64"),
                ("bp_f_pvalue", "bp.f_pvalue()", "jf64"),
                ("vif", "vif", "jvec_f64"),
            ]
        elif op == "diagnostics_hc":
            lines.append(f"let ols = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}, {v['y']})?")
            lines.append("let resid = ols.residuals()")
            lines.append(f"let n_r = {v['X']}.rows()")
            lines.append(f"let p_c = {v['X']}.cols()")
            lines.append("let d_vals: Vec<f64> = []")
            lines.append("for i in 0..n_r {")
            lines.append("    d_vals.push(1.0f64)")
            lines.append(f"    for j in 0..p_c {{ d_vals.push({v['X']}.get(i, j)?) }}")
            lines.append("}")
            lines.append("let design = bml.array.Array.from_f64(n_r, p_c + 1u64, d_vals)?")
            lines.append("let hc0_cov = bml.statsmodels.hc_covariance(resid, design, bml.statsmodels.HcKind.Hc0)?")
            lines.append("let hc3_cov = bml.statsmodels.hc_covariance(resid, design, bml.statsmodels.HcKind.Hc3)?")
            lines.append("let hc0_bse = bml.statsmodels.hc_bse(resid, design, bml.statsmodels.HcKind.Hc0)?")
            lines.append("let hc1_bse = bml.statsmodels.hc_bse(resid, design, bml.statsmodels.HcKind.Hc1)?")
            lines.append("let hc2_bse = bml.statsmodels.hc_bse(resid, design, bml.statsmodels.HcKind.Hc2)?")
            lines.append("let hc3_bse = bml.statsmodels.hc_bse(resid, design, bml.statsmodels.HcKind.Hc3)?")
            outputs += [
                ("hc0_cov", "hc0_cov", "jarray"),
                ("hc3_cov", "hc3_cov", "jarray"),
                ("hc0_bse", "hc0_bse", "jvec_f64"),
                ("hc1_bse", "hc1_bse", "jvec_f64"),
                ("hc2_bse", "hc2_bse", "jvec_f64"),
                ("hc3_bse", "hc3_bse", "jvec_f64"),
            ]
        elif op == "rlm_huber":
            ht = flit(float(opts["huber_t"]), "f64")
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            lines.append(
                f"let fitted = bml.statsmodels.Rlm.fit(bml.statsmodels.Rlm {{ add_intercept: {ai}, huber_t: {ht}, max_iter: {mi}u64, tol: {tol}, strict_convergence: true }}, {v['X']}, {v['y']})?"
            )
            outputs += [
                ("params", "fitted.params()", "jvec_f64"),
                ("bse", "fitted.bse()", "jvec_f64"),
                ("zvalues", "fitted.zvalues()", "jvec_f64"),
                ("pvalues", "fitted.pvalues()", "jvec_f64"),
                ("fitted", "fitted.fitted()", "jvec_f64"),
                ("residuals", "fitted.residuals()", "jvec_f64"),
                ("weights", "fitted.weights()", "jvec_f64"),
                ("scale", "fitted.scale()", "jf64"),
                ("nobs", "fitted.nobs()", "ju64"),
                ("df_resid", "fitted.df_resid()", "ju64"),
            ]
        elif op == "autoreg":
            lags = int(opts["lags"])
            steps = int(opts["steps"])
            lines.append(f"let fitted = bml.statsmodels.AutoReg.fit(bml.statsmodels.AutoReg {{ lags: {lags}u64, trend: bml.statsmodels.ArTrend.Constant }}, {v['y']})?")
            lines.append(f"let fc = fitted.forecast({steps}u64)?")
            outputs += [
                ("params", "fitted.params()", "jvec_f64"),
                ("bse", "fitted.bse()", "jvec_f64"),
                ("tvalues", "fitted.tvalues()", "jvec_f64"),
                ("pvalues", "fitted.pvalues()", "jvec_f64"),
                ("fitted", "fitted.fitted()", "jvec_f64"),
                ("residuals", "fitted.residuals()", "jvec_f64"),
                ("nobs", "fitted.nobs()", "ju64"),
                ("df_resid", "fitted.df_resid()", "ju64"),
                ("loglik", "fitted.loglik()", "jf64"),
                ("aic", "fitted.aic()", "jf64"),
                ("bic", "fitted.bic()", "jf64"),
                ("forecast", "fc", "jvec_f64"),
            ]
        elif op == "exp_smoothing":
            sa = flit(float(opts["ses_alpha"]), "f64")
            ha = flit(float(opts["holt_alpha"]), "f64")
            hb = flit(float(opts["holt_beta"]), "f64")
            st = int(opts["steps"])
            lines.append(f"let ses = bml.statsmodels.SimpleExpSmoothing.fit_fixed(bml.statsmodels.SimpleExpSmoothing {{}}, {v['y']}, {sa})?")
            lines.append(f"let ses_fc = ses.forecast({st}u64)?")
            lines.append(f"let holt = bml.statsmodels.Holt.fit_fixed(bml.statsmodels.Holt {{}}, {v['y']}, {ha}, {hb})?")
            lines.append(f"let holt_fc = holt.forecast({st}u64)?")
            outputs += [
                ("ses_fitted", "ses.fitted()", "jvec_f64"),
                ("ses_sse", "ses.sse()", "jf64"),
                ("ses_forecast", "ses_fc", "jvec_f64"),
                ("holt_fitted", "holt.fitted()", "jvec_f64"),
                ("holt_sse", "holt.sse()", "jf64"),
                ("holt_forecast", "holt_fc", "jvec_f64"),
            ]
        elif op == "seasonal_decompose":
            per = int(opts["period"])
            ist = int(opts["inner_start"])
            ien = int(opts["inner_end"])
            lines.append(f"let sda = bml.statsmodels.seasonal_decompose({v['y_add']}, {per}u64, bml.statsmodels.DecomposeMode.Additive)?")
            lines.append(f"let sdm = bml.statsmodels.seasonal_decompose({v['y_mul']}, {per}u64, bml.statsmodels.DecomposeMode.Multiplicative)?")
            lines.append("let ati: Vec<f64> = []")
            lines.append("let ari: Vec<f64> = []")
            lines.append("let mti: Vec<f64> = []")
            lines.append("let mri: Vec<f64> = []")
            lines.append("let at_full = sda.trend()")
            lines.append("let ar_full = sda.resid()")
            lines.append("let mt_full = sdm.trend()")
            lines.append("let mr_full = sdm.resid()")
            lines.append(f"for i in {ist}u64..{ien}u64 {{")
            lines.append("    ati.push(at_full.get(i)?)")
            lines.append("    ari.push(ar_full.get(i)?)")
            lines.append("    mti.push(mt_full.get(i)?)")
            lines.append("    mri.push(mr_full.get(i)?)")
            lines.append("}")
            lines.append("let add_trend_inner = bml.array.Vector.from_f64(ati)")
            lines.append("let add_seasonal = sda.seasonal()")
            lines.append("let add_resid_inner = bml.array.Vector.from_f64(ari)")
            lines.append("let mul_trend_inner = bml.array.Vector.from_f64(mti)")
            lines.append("let mul_seasonal = sdm.seasonal()")
            lines.append("let mul_resid_inner = bml.array.Vector.from_f64(mri)")
            outputs += [
                ("add_trend_inner", "add_trend_inner", "jvec_f64"),
                ("add_seasonal", "add_seasonal", "jvec_f64"),
                ("add_resid_inner", "add_resid_inner", "jvec_f64"),
                ("mul_trend_inner", "mul_trend_inner", "jvec_f64"),
                ("mul_seasonal", "mul_seasonal", "jvec_f64"),
                ("mul_resid_inner", "mul_resid_inner", "jvec_f64"),
            ]
        elif op == "acf_pacf_ljung_box":
            nl = int(opts["nlags"])
            lbl = int(opts["lb_lags"])
            lines.append(f"let acf_v = bml.statsmodels.acf({v['y']}, {nl}u64)?")
            lines.append(f"let pacf_v = bml.statsmodels.pacf({v['y']}, {nl}u64)?")
            lines.append(f"let lb = bml.statsmodels.ljung_box({v['y']}, {lbl}u64)?")
            outputs += [
                ("acf", "acf_v", "jvec_f64"),
                ("pacf", "pacf_v", "jvec_f64"),
                ("lb_stat", "lb.statistics()", "jvec_f64"),
                ("lb_pvalue", "lb.pvalues()", "jvec_f64"),
            ]
        elif op == "adfuller":
            lg = int(opts["lags"])
            lines.append(f"let adf_c = bml.statsmodels.adfuller({v['y']}, {lg}u64, bml.statsmodels.ArTrend.Constant)?")
            lines.append(f"let adf_ct = bml.statsmodels.adfuller({v['y']}, {lg}u64, bml.statsmodels.ArTrend.ConstantTrend)?")
            outputs += [
                ("c_stat", "adf_c.statistic()", "jf64"),
                ("c_used_lag", "adf_c.used_lag()", "ju64"),
                ("c_nobs", "adf_c.nobs()", "ju64"),
                ("ct_stat", "adf_ct.statistic()", "jf64"),
                ("ct_used_lag", "adf_ct.used_lag()", "ju64"),
                ("ct_nobs", "adf_ct.nobs()", "ju64"),
            ]
        elif op == "kaplan_meier":
            lines.append(f"let km = bml.statsmodels.KaplanMeier.fit(bml.statsmodels.KaplanMeier {{}}, {v['durations']}, {v['events']})?")
            lines.append("let all_t = km.times()")
            lines.append("let all_s = km.survival()")
            lines.append("let all_se = km.bse()")
            lines.append("let all_r = km.at_risk()")
            lines.append("let all_e = km.events()")
            lines.append("let et: Vec<f64> = []")
            lines.append("let es: Vec<f64> = []")
            lines.append("let ese: Vec<f64> = []")
            lines.append("let er: Vec<f64> = []")
            lines.append("let ee: Vec<f64> = []")
            lines.append("for i in 0..all_e.len() {")
            lines.append("    if (all_e.get(i)?) > 0.0f64 {")
            lines.append("        et.push(all_t.get(i)?)")
            lines.append("        es.push(all_s.get(i)?)")
            lines.append("        ese.push(all_se.get(i)?)")
            lines.append("        er.push(all_r.get(i)?)")
            lines.append("        ee.push(all_e.get(i)?)")
            lines.append("    }")
            lines.append("}")
            lines.append("let step_v: Vec<f64> = []")
            lines.append(f"for i in 0..{v['queries']}.len() {{ step_v.push(km.predict({v['queries']}.get(i)?)) }}")
            lines.append("let event_times = bml.array.Vector.from_f64(et)")
            lines.append("let event_survival = bml.array.Vector.from_f64(es)")
            lines.append("let event_bse = bml.array.Vector.from_f64(ese)")
            lines.append("let event_at_risk = bml.array.Vector.from_f64(er)")
            lines.append("let event_counts = bml.array.Vector.from_f64(ee)")
            lines.append("let step_curve = bml.array.Vector.from_f64(step_v)")
            lines.append("let median_survival = km.median_survival()")
            outputs += [
                ("event_times", "event_times", "jvec_f64"),
                ("event_survival", "event_survival", "jvec_f64"),
                ("event_bse", "event_bse", "jvec_f64"),
                ("event_at_risk", "event_at_risk", "jvec_f64"),
                ("event_counts", "event_counts", "jvec_f64"),
                ("step_curve", "step_curve", "jvec_f64"),
                ("median_survival", "median_survival", "jf64"),
            ]
        elif op == "coxph_breslow":
            alpha_v = flit(float(opts["alpha"]), "f64")
            lines.append(f"let cox = bml.statsmodels.CoxPH.fit(bml.statsmodels.CoxPH {{}}, {v['durations']}, {v['events']}, {v['exog']})?")
            lines.append(f"let (cox_lo, cox_hi) = cox.conf_int({alpha_v})?")
            lines.append(f"let cox_rr = cox.predict_relative_risk({v['exog_new']})?")
            lines.append(f"let cox_surv = cox.predict_survival({v['exog_new']})?")
            outputs += [
                ("params", "cox.params()", "jvec_f64"),
                ("bse", "cox.bse()", "jvec_f64"),
                ("zvalues", "cox.zvalues()", "jvec_f64"),
                ("pvalues", "cox.pvalues()", "jvec_f64"),
                ("hazard_ratios", "cox.hazard_ratios()", "jvec_f64"),
                ("conf_lower", "cox_lo", "jvec_f64"),
                ("conf_upper", "cox_hi", "jvec_f64"),
                ("loglik", "cox.loglik()", "jf64"),
                ("null_loglik", "cox.null_loglik()", "jf64"),
                ("lr_stat", "cox.lr_stat()", "jf64"),
                ("lr_pvalue", "cox.lr_pvalue()", "jf64"),
                ("baseline_times", "cox.baseline_times()", "jvec_f64"),
                ("baseline_cum_hazard", "cox.baseline_cum_hazard()", "jvec_f64"),
                ("relative_risk", "cox_rr", "jvec_f64"),
                ("survival", "cox_surv", "jarray"),
            ]
        elif op == "sarimax_kalman":
            p_o = int(opts["p"]); d_o = int(opts["d"]); q_o = int(opts["q"])
            sp_o = int(opts["sp"]); sd_o = int(opts["sd"]); sq_o = int(opts["sq"]); s_o = int(opts["s"])
            inc_c = "true" if opts.get("include_constant", False) else "false"
            steps = int(opts["steps"])
            alpha_v = flit(float(opts["alpha"]), "f64")
            lines.append(
                f"let sx = bml.statsmodels.Sarimax.fit(bml.statsmodels.Sarimax {{ p: {p_o}u64, d: {d_o}u64, q: {q_o}u64, sp: {sp_o}u64, sd: {sd_o}u64, sq: {sq_o}u64, s: {s_o}u64, include_constant: {inc_c} }}, {v['y']})?"
            )
            lines.append(f"let sx_fc = sx.forecast_with_alpha({steps}u64, {alpha_v})?")
            outputs += [
                ("params", "sx.params()", "jvec_f64"),
                ("sigma2", "sx.sigma2()", "jf64"),
                ("loglik", "sx.loglik()", "jf64"),
                ("aic", "sx.aic()", "jf64"),
                ("bic", "sx.bic()", "jf64"),
                ("innovations", "sx.innovations()", "jvec_f64"),
                ("innovation_variances", "sx.innovation_variances()", "jvec_f64"),
                ("forecast_mean", "sx_fc.mean()", "jvec_f64"),
                ("forecast_se", "sx_fc.se()", "jvec_f64"),
                ("forecast_lower", "sx_fc.lower()", "jvec_f64"),
                ("forecast_upper", "sx_fc.upper()", "jvec_f64"),
            ]
        elif op == "var_fit_two_lags_forecast":
            lags = int(opts["lags"]); steps = int(opts["steps"])
            alpha_v = flit(float(opts["alpha"]), "f64")
            lines.append(f"let res = bml.statsmodels.Var {{ lags: {lags}u64, trend: bml.statsmodels.VarTrend.Constant }}.fit({v['Y']})?")
            lines.append(f"let fc = res.forecast({v['y_init']}, {steps}u64)?")
            lines.append(f"let fi = res.forecast_interval({v['y_init']}, {steps}u64, {alpha_v})?")
            lines.append("let comp = res.companion_matrix()?")
            lines.append("let mods = res.root_moduli()?")
            lines.append("let stab = if res.is_stable()? { 1u64 } else { 0u64 }")
            outputs += [
                ("params", "res.params()", "jarray"),
                ("sigma_u", "res.sigma_u()", "jarray"),
                ("sigma_u_mle", "res.sigma_u_mle()", "jarray"),
                ("llf", "res.llf()", "jf64"),
                ("aic", "res.aic()", "jf64"),
                ("bic", "res.bic()", "jf64"),
                ("hqic", "res.hqic()", "jf64"),
                ("fpe", "res.fpe()", "jf64"),
                ("resid", "res.resid()", "jarray"),
                ("fittedvalues", "res.fittedvalues()", "jarray"),
                ("forecast_mean", "fc", "jarray"),
                ("forecast_lower", "fi.lower()", "jarray"),
                ("forecast_upper", "fi.upper()", "jarray"),
                ("companion_matrix", "comp", "jarray"),
                ("root_moduli", "mods", "jvec_f64"),
                ("is_stable", "stab", "ju64"),
            ]
        elif op == "var_irf_fevd":
            lags = int(opts["lags"]); ip = int(opts["irf_periods"]); fp = int(opts["fevd_periods"])
            lines.append(f"let res = bml.statsmodels.Var {{ lags: {lags}u64, trend: bml.statsmodels.VarTrend.Constant }}.fit({v['Y']})?")
            lines.append(f"let ir = res.irf({ip}u64)?")
            lines.append(f"let fd = res.fevd({fp}u64)?")
            outputs += [
                ("irfs", "ir.irfs_flat()", "jvec_f64"),
                ("orth_irfs", "ir.orth_irfs_flat()", "jvec_f64"),
                ("cum_effects", "ir.cum_effects_flat()", "jvec_f64"),
                ("orth_cum_effects", "ir.orth_cum_effects_flat()", "jvec_f64"),
                ("fevd", "fd.flat()", "jvec_f64"),
            ]
        elif op in ("var_select_order_trend_c", "var_select_order_trend_n"):
            ml = int(opts["maxlags"])
            tr = "Constant" if op.endswith("_c") else "NoTrend"
            lines.append(f"let sel = bml.statsmodels.Var.select_order({v['Y']}, {ml}u64, bml.statsmodels.VarTrend.{tr})?")
            outputs += [
                ("aic_scores", "sel.aic_scores()", "jvec_f64"),
                ("bic_scores", "sel.bic_scores()", "jvec_f64"),
                ("hqic_scores", "sel.hqic_scores()", "jvec_f64"),
                ("fpe_scores", "sel.fpe_scores()", "jvec_f64"),
                ("selected_aic", "sel.selected_aic()", "ju64"),
                ("selected_bic", "sel.selected_bic()", "ju64"),
                ("selected_hqic", "sel.selected_hqic()", "ju64"),
                ("selected_fpe", "sel.selected_fpe()", "ju64"),
            ]
        elif op == "var_trend_ct_and_ctt":
            lags = int(opts["lags"]); steps = int(opts["steps"])
            alpha_v = flit(float(opts["alpha"]), "f64")
            lines.append(f"let rct = bml.statsmodels.Var {{ lags: {lags}u64, trend: bml.statsmodels.VarTrend.ConstantTrend }}.fit({v['Y']})?")
            lines.append(f"let rctt = bml.statsmodels.Var {{ lags: {lags}u64, trend: bml.statsmodels.VarTrend.ConstantTrendQuad }}.fit({v['Y']})?")
            lines.append(f"let fict = rct.forecast_interval({v['y_init']}, {steps}u64, {alpha_v})?")
            lines.append(f"let fictt = rctt.forecast_interval({v['y_init']}, {steps}u64, {alpha_v})?")
            outputs += [
                ("ct_params", "rct.params()", "jarray"),
                ("ct_forecast", "fict.mean()", "jarray"),
                ("ct_lower", "fict.lower()", "jarray"),
                ("ct_upper", "fict.upper()", "jarray"),
                ("ctt_params", "rctt.params()", "jarray"),
                ("ctt_forecast", "fictt.mean()", "jarray"),
                ("ctt_lower", "fictt.lower()", "jarray"),
                ("ctt_upper", "fictt.upper()", "jarray"),
            ]
        elif op == "gee_exchangeable_gaussian":
            alpha_v = flit(float(opts["alpha"]), "f64")
            fam = str(opts["family"])
            lnk = str(opts["link"])
            cs = str(opts["cov_struct"])
            lines.append(
                f"let res = bml.statsmodels.Gee {{ family: bml.statsmodels.GlmFamily.{fam}, link: bml.statsmodels.GlmLink.{lnk}, cov_struct: bml.statsmodels.GeeCovStruct.{cs}, add_intercept: {ai}, max_iter: 200u64, tol: 1.0e-12f64 }}.fit({v['X']}, {v['y']}, {v['groups']})?"
            )
            lines.append(f"let ci = res.conf_int({alpha_v})?")
            lines.append(f"let pred = res.predict({v['X_new']})?")
            outputs += [
                ("params", "res.params()", "jvec_f64"),
                ("bse", "res.bse()", "jvec_f64"),
                ("naive_bse", "res.naive_bse()", "jvec_f64"),
                ("zvalues", "res.zvalues()", "jvec_f64"),
                ("pvalues", "res.pvalues()", "jvec_f64"),
                ("conf_lower", "ci.0", "jvec_f64"),
                ("conf_upper", "ci.1", "jvec_f64"),
                ("cov_params", "res.cov_params()", "jarray"),
                ("scale", "res.scale()", "jf64"),
                ("dep_param", "res.dep_param()", "jf64"),
                ("predict", "pred", "jvec_f64"),
            ]
        elif op == "mixedlm_random_intercept_reml":
            alpha_v = flit(float(opts["alpha"]), "f64")
            reml_flag = "true" if opts.get("reml", True) else "false"
            lines.append(
                f"let res = bml.statsmodels.MixedLm {{ add_intercept: {ai}, reml: {reml_flag}, max_iter: 200u64, tol: 1.0e-10f64 }}.fit({v['X']}, {v['y']}, {v['groups']})?"
            )
            lines.append(f"let ci = res.conf_int({alpha_v})?")
            lines.append(f"let pred = res.predict({v['X_new']})?")
            outputs += [
                ("fe_params", "res.fe_params()", "jvec_f64"),
                ("bse_fe", "res.bse_fe()", "jvec_f64"),
                ("zvalues", "res.zvalues()", "jvec_f64"),
                ("pvalues", "res.pvalues()", "jvec_f64"),
                ("conf_lower", "ci.0", "jvec_f64"),
                ("conf_upper", "ci.1", "jvec_f64"),
                ("cov_re", "res.cov_re()", "jarray"),
                ("scale", "res.scale()", "jf64"),
                ("llf", "res.llf()", "jf64"),
                ("random_effects", "res.random_effects()", "jarray"),
                ("predict", "pred", "jvec_f64"),
            ]
        elif op == "logit_quasi_separated":
            lines.append(
                f"let res = bml.statsmodels.Logit.fit(bml.statsmodels.Logit {{ add_intercept: {ai}, max_iter: 200u64, tol: 1.0e-9f64 }}, {v['X']}, {v['y']})?"
            )
            lines.append("let intercept = res.params().get(0u64)?")
            lines.append("let slope = res.params().get(1u64)?")
            lines.append("let slope_ok: u64 = if std.f64.is_finite(slope) && slope > 25.0 { 1u64 } else { 0u64 }")
            outputs += [
                ("intercept", "intercept", "jf64"),
                ("slope_positive_finite", "slope_ok", "ju64"),
                ("fitted", "res.fitted()", "jvec_f64"),
                ("llf", "res.llf()", "jf64"),
                ("deviance", "res.deviance()", "jf64"),
            ]
        elif op == "mixedlm_reml_nan_ic":
            reml_flag = "true" if opts.get("reml", True) else "false"
            lines.append(
                f"let res = bml.statsmodels.MixedLm {{ add_intercept: {ai}, reml: {reml_flag}, max_iter: 200u64, tol: 1.0e-10f64 }}.fit({v['X']}, {v['y']}, {v['groups']})?"
            )
            outputs += [
                ("fe_params", "res.fe_params()", "jvec_f64"),
                ("bse_fe", "res.bse_fe()", "jvec_f64"),
                ("cov_re", "res.cov_re()", "jarray"),
                ("scale", "res.scale()", "jf64"),
                ("llf", "res.llf()", "jf64"),
                ("aic", "res.aic()", "jf64"),
                ("bic", "res.bic()", "jf64"),
            ]
        elif op == "sarimax_exog_forecast":
            p_o = int(opts["p"])
            d_o = int(opts["d"])
            q_o = int(opts["q"])
            st_o = int(opts["steps"])
            lines.append(
                f"let sx = bml.statsmodels.Sarimax.fit_exog(bml.statsmodels.Sarimax {{ p: {p_o}u64, d: {d_o}u64, q: {q_o}u64, include_constant: false }}, {v['y']}, .Some({v['exog']}))?"
            )
            lines.append(f"let fc = sx.forecast_exog({st_o}u64, .Some({v['exog_future']}))?")
            outputs += [
                ("exog_params", "sx.exog_params()", "jvec_f64"),
                ("ar_params", "sx.ar_params()", "jvec_f64"),
                ("ma_params", "sx.ma_params()", "jvec_f64"),
                ("sigma2", "sx.sigma2()", "jf64"),
                ("loglik", "sx.loglik()", "jf64"),
                ("forecast", "fc.mean()", "jvec_f64"),
            ]
        elif op == "error_ols_rows":
            lines.append(f"let _ = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: true }}, {v['X']}, {v['y']})?")
        else:
            if op == "ols":
                lines.append(f"let fitted = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}, {v['y']})?")
            elif op == "wls":
                lines.append(f"let fitted = bml.statsmodels.Wls.fit(bml.statsmodels.Wls {{ add_intercept: {ai} }}, {v['X']}, {v['y']}, {v['weights']})?")
            elif op == "gls":
                lines.append(f"let fitted = bml.statsmodels.Gls.fit(bml.statsmodels.Gls {{ add_intercept: {ai} }}, {v['X']}, {v['y']}, {v['sigma']})?")
            elif op == "logit":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                lines.append(f"let fitted = bml.statsmodels.Logit.fit(bml.statsmodels.Logit {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol} }}, {v['X']}, {v['y']})?")
            elif op == "poisson":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                lines.append(f"let fitted = bml.statsmodels.Poisson.fit(bml.statsmodels.Poisson {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol} }}, {v['X']}, {v['y']})?")
            elif op == "probit":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                lines.append(f"let fitted = bml.statsmodels.Probit.fit(bml.statsmodels.Probit {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol} }}, {v['X']}, {v['y']})?")
            elif op == "negative_binomial":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 200))
                alpha_nb = flit(float(opts.get("alpha", 1.0)), "f64")
                lines.append(
                    f"let fitted = bml.statsmodels.NegativeBinomial.fit(bml.statsmodels.NegativeBinomial {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol}, alpha: {alpha_nb} }}, {v['X']}, {v['y']})?"
                )
            elif op in ("glm", "glm_offset"):
                fam = str(opts["family"])
                lnk = str(opts["link"])
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                alpha_nb = flit(float(opts.get("alpha_nb", 0.0)), "f64")
                lines.append(
                    f"let model = bml.statsmodels.Glm {{ family: bml.statsmodels.GlmFamily.{fam}, link: bml.statsmodels.GlmLink.{lnk}, add_intercept: {ai}, max_iter: {mi}u64, tol: {tol}, alpha_nb: {alpha_nb} }}"
                )
                if op == "glm":
                    lines.append(f"let fitted = bml.statsmodels.Glm.fit(model, {v['X']}, {v['y']})?")
                else:
                    off_expr = f"{v['offset']}" if "offset" in v else "bml.array.Vector.from_f64([])"
                    exp_expr = f"{v['exposure']}" if "exposure" in v else "bml.array.Vector.from_f64([])"
                    lines.append(f"let fitted = bml.statsmodels.Glm.fit_offset(model, {v['X']}, {v['y']}, {off_expr}, {exp_expr})?")
            else:
                raise ValueError(f"unsupported statsmodels operation {op}")
            method_map = {
                "params": ("params", "jvec_f64"),
                "bse": ("bse", "jvec_f64"),
                "zvalues": ("zvalues", "jvec_f64"),
                "tvalues": ("tvalues", "jvec_f64"),
                "pvalues": ("pvalues", "jvec_f64"),
                "conf_lower": ("conf_int_lower", "jvec_f64"),
                "conf_upper": ("conf_int_upper", "jvec_f64"),
                "residuals": ("residuals", "jvec_f64"),
                "fitted": ("fitted", "jvec_f64"),
                "pearson_residuals": ("pearson_residuals", "jvec_f64"),
                "deviance_residuals": ("deviance_residuals", "jvec_f64"),
                "nobs": ("nobs", "ju64"),
                "df_resid": ("df_resid", "ju64"),
                "df_model": ("df_model", "ju64"),
                "r2": ("r2", "jf64"),
                "adj_r2": ("adj_r2", "jf64"),
                "fvalue": ("fvalue", "jf64"),
                "f_pvalue": ("f_pvalue", "jf64"),
                "ssr": ("ssr", "jf64"),
                "ess": ("ess", "jf64"),
                "tss": ("tss", "jf64"),
                "llf": ("loglik" if op in ("ols", "wls", "gls") else "llf", "jf64"),
                "loglik": ("loglik", "jf64"),
                "aic": ("aic", "jf64"),
                "bic": ("bic", "jf64"),
                "deviance": ("deviance", "jf64"),
                "scale": ("scale", "jf64"),
            }
            for key in fx["expected"]["outputs"].keys():
                if key not in method_map:
                    raise ValueError(f"{fid}: unhandled statsmodels output key {key!r}")
                method, helper = method_map[key]
                lines.append(f"let out_{key} = fitted.{method}()")
                outputs.append((key, f"out_{key}", helper))
    elif module == "ml":
        if op == "knn_classifier":
            k = int(opts["k"])
            lines.append(f"let model = bml.ml.KNeighborsClassifier {{ k: {k}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [("classes", "classes", "jvec_i64"), ("predict_proba", "proba", "jarray"), ("predict", "predict", "jvec_i64"), ("score", "score", "jf64")]
        elif op == "knn_regressor":
            k = int(opts["k"])
            lines.append(f"let model = bml.ml.KNeighborsRegressor {{ k: {k}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [("predict", "predict", "jvec_f64"), ("score", "score", "jf64")]
        elif op == "gaussian_nb":
            vs = flit(float(opts.get("var_smoothing", 1e-9)), "f64")
            lines.append(f"let model = bml.ml.GaussianNB {{ var_smoothing: {vs} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append("let theta = fitted.theta()?")
            lines.append("let var = fitted.var()?")
            lines.append("let class_prior = fitted.class_prior()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("theta", "theta", "jarray"),
                ("var", "var", "jarray"),
                ("class_prior", "class_prior", "jvec_f64"),
                ("predict_proba", "proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op in ("multinomial_nb", "bernoulli_nb"):
            alpha = flit(float(opts.get("alpha", 1.0)), "f64")
            cls = "MultinomialNB" if op == "multinomial_nb" else "BernoulliNB"
            lines.append(f"let model = bml.ml.{cls} {{ alpha: {alpha} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append("let feature_log_prob = fitted.feature_log_prob()?")
            lines.append("let class_log_prior = fitted.class_log_prior()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("feature_log_prob", "feature_log_prob", "jarray"),
                ("class_log_prior", "class_log_prior", "jvec_f64"),
                ("predict_proba", "proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op == "pca":
            k = int(opts.get("n_components", 0))
            lines.append(f"let model = bml.ml.PCA {{ n_components: {k}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']})?")
            lines.append("let mean = fitted.mean()")
            lines.append("let components = fitted.components()?")
            lines.append("let explained_variance = fitted.explained_variance()")
            lines.append("let explained_variance_ratio = fitted.explained_variance_ratio()")
            lines.append(f"let z = fitted.transform({v['X']})?")
            lines.append("let inv = fitted.inverse_transform(z)?")
            outputs += [
                ("mean", "mean", "jvec_f64"),
                ("components", "components", "jarray"),
                ("explained_variance", "explained_variance", "jvec_f64"),
                ("explained_variance_ratio", "explained_variance_ratio", "jvec_f64"),
                ("transform", "z", "jarray"),
                ("inverse_transform", "inv", "jarray"),
            ]
        elif op == "decision_tree_classifier":
            lines.append("let model = bml.ml.DecisionTreeClassifier { criterion: 0u64, max_depth: 2u64, min_samples_split: 2u64, min_samples_leaf: 1u64 }")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let depth = fitted.depth().to_i64()")
            lines.append("let n_leaves = fitted.n_leaves().to_i64()")
            outputs += [("classes", "classes", "jvec_i64"), ("predict", "predict", "jvec_i64"), ("score", "score", "jf64"), ("depth", "depth", "ji64"), ("n_leaves", "n_leaves", "ji64")]
        elif op == "decision_tree_regressor":
            lines.append("let model = bml.ml.DecisionTreeRegressor { max_depth: 2u64, min_samples_split: 2u64, min_samples_leaf: 1u64 }")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let depth = fitted.depth().to_i64()")
            lines.append("let n_leaves = fitted.n_leaves().to_i64()")
            outputs += [("predict", "predict", "jvec_f64"), ("score", "score", "jf64"), ("depth", "depth", "ji64"), ("n_leaves", "n_leaves", "ji64")]
        elif op == "kfold":
            ns = int(opts.get("n_splits", 5))
            sh = "true" if opts.get("shuffle", False) else "false"
            lines.append(f"let model = bml.ml.KFold {{ n_splits: {ns}u64, shuffle: {sh}, seed: 0u64 }}")
            lines.append("let folds = bml.ml.KFold.split(model, 10u64)?")
            for i in range(ns):
                lines.append(f"let fold{i}_train = folds[{i}u64].train_indices")
                lines.append(f"let fold{i}_test = folds[{i}u64].test_indices")
                outputs.append((f"fold{i}_train", f"fold{i}_train", "jvec_u64"))
                outputs.append((f"fold{i}_test", f"fold{i}_test", "jvec_u64"))
        elif op == "dbscan":
            eps = flit(float(opts["eps"]), "f64")
            ms = int(opts["min_samples"])
            lines.append(f"let model = bml.ml.DBSCAN {{ eps: {eps}, min_samples: {ms}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']})?")
            lines.append("let labels = fitted.labels()")
            lines.append("let core_sample_indices = fitted.core_sample_indices()")
            lines.append("let n_clusters = fitted.n_clusters()")
            lines.append("let noise_count = fitted.noise_count()")
            outputs += [
                ("labels", "labels", "jvec_i64"),
                ("core_sample_indices", "core_sample_indices", "jvec_u64"),
                ("n_clusters", "n_clusters", "ju64"),
                ("noise_count", "noise_count", "ju64"),
            ]
        elif op == "ovr_logistic":
            cval = flit(float(opts.get("C", 1.0)), "f64")
            tol_v = flit(float(opts.get("tol", 1e-9)), "f64")
            mi = int(opts.get("max_iter", 100))
            lines.append(f"let model = bml.ml.OneVsRestLogistic {{ C: {cval}, fit_intercept: true, max_iter: {mi}u64, tol: {tol_v} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let dec = fitted.decision_function({v['X']})?")
            lines.append(f"let proba = fitted.predict_proba({v['X']})?")
            lines.append(f"let predict = fitted.predict({v['X']})?")
            lines.append(f"let score = fitted.score({v['X']}, {v['y']})?")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("decision_function", "dec", "jarray"),
                ("predict_proba", "proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op == "ovr_svm":
            cval = flit(float(opts.get("C", 1.0)), "f64")
            gamma = flit(float(opts.get("gamma", 0.5)), "f64")
            lines.append(f"let model = bml.ml.OneVsRestSvm {{ C: {cval}, kernel: bml.ml.Kernel.Rbf {{ gamma: {gamma} }}, max_iter: 1000u64, tol: 0.001f64 }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let dec = fitted.decision_function({v['X']})?")
            lines.append(f"let predict = fitted.predict({v['X']})?")
            lines.append(f"let score = fitted.score({v['X']}, {v['y']})?")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("decision_function", "dec", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op in ("count_vectorizer", "tfidf_vectorizer"):
            corpus_docs = str(inputs["corpus"]).split("\n")
            lines.append("let docs: Vec<str> = []")
            for doc_text in corpus_docs:
                lines.append(f"docs.push({json.dumps(doc_text)})")
            if op == "count_vectorizer":
                nmin = int(opts.get("ngram_min", 1)); nmax = int(opts.get("ngram_max", 1))
                mindf = flit(float(opts.get("min_df", 1.0)), "f64")
                lines.append(f"let model = bml.ml.CountVectorizer {{ lowercase: true, ngram_min: {nmin}u64, ngram_max: {nmax}u64, min_df: {mindf}, max_df: 1.0f64, max_features: 0u64, binary: false, vocabulary: .None }}")
                lines.append("let fitted = model.fit(docs)?")
                lines.append(f"let counts = fitted.transform(docs)?")
                lines.append("let features = std.text.join(fitted.get_feature_names(), \"|\")")
                outputs += [("features", "features", "jstr"), ("counts", "counts", "jarray")]
            else:
                lines.append("let model = bml.ml.TfidfVectorizer {}")
                lines.append("let fitted = model.fit(docs)?")
                lines.append("let tfidf = fitted.transform(docs)?")
                lines.append("let features = std.text.join(fitted.get_feature_names(), \"|\")")
                lines.append("let idf = fitted.idf()")
                outputs += [
                    ("features", "features", "jstr"),
                    ("idf", "idf", "jvec_f64"),
                    ("tfidf", "tfidf", "jarray"),
                ]
        elif op == "tfidf_transformer":
            lines.append("let model = bml.ml.TfidfTransformer {}")
            lines.append(f"let fitted = model.fit({v['counts']})?")
            lines.append("let idf = fitted.idf()")
            lines.append(f"let transformed = fitted.transform({v['counts']})?")
            outputs += [("idf", "idf", "jvec_f64"), ("transformed", "transformed", "jarray")]
        elif op == "prf_scores":
            lines.append(f"let b_prf = bml.ml.precision_recall_f1_score({v['yb_true']}, {v['yb_pred']}, bml.ml.Average.Binary)?")
            lines.append(f"let ma_prf = bml.ml.precision_recall_f1_score({v['ym_true']}, {v['ym_pred']}, bml.ml.Average.Macro)?")
            lines.append(f"let mi_prf = bml.ml.precision_recall_f1_score({v['ym_true']}, {v['ym_pred']}, bml.ml.Average.Micro)?")
            lines.append(f"let w_prf = bml.ml.precision_recall_f1_score({v['ym_true']}, {v['ym_pred']}, bml.ml.Average.Weighted)?")
            outputs += [
                ("bin_precision", "b_prf.0", "jf64"),
                ("bin_recall", "b_prf.1", "jf64"),
                ("bin_f1", "b_prf.2", "jf64"),
                ("macro_precision", "ma_prf.0", "jf64"),
                ("macro_recall", "ma_prf.1", "jf64"),
                ("macro_f1", "ma_prf.2", "jf64"),
                ("micro_precision", "mi_prf.0", "jf64"),
                ("micro_recall", "mi_prf.1", "jf64"),
                ("micro_f1", "mi_prf.2", "jf64"),
                ("weighted_precision", "w_prf.0", "jf64"),
                ("weighted_recall", "w_prf.1", "jf64"),
                ("weighted_f1", "w_prf.2", "jf64"),
            ]
        elif op == "confusion_matrix":
            lines.append(f"let labels = bml.ml.confusion_matrix_labels({v['y_true']}, {v['y_pred']})?")
            lines.append(f"let matrix = bml.ml.confusion_matrix({v['y_true']}, {v['y_pred']})?")
            outputs += [("labels", "labels", "jvec_i64"), ("matrix", "matrix", "jarray")]
        elif op == "roc_auc_score":
            lines.append(f"let auc = bml.ml.roc_auc_score({v['y_true']}, {v['y_score']})?")
            outputs.append(("auc", "auc", "jf64"))
        elif op == "log_loss_and_mae":
            lines.append(f"let ll = bml.ml.log_loss({v['y_bin']}, {v['y_prob']})?")
            lines.append(f"let mae = bml.ml.mean_absolute_error({v['y_reg']}, {v['y_pred']})?")
            outputs += [("log_loss", "ll", "jf64"), ("mae", "mae", "jf64")]
        elif op == "lasso":
            alpha = flit(float(opts["alpha"]), "f64")
            fi = "true" if opts.get("fit_intercept", True) else "false"
            mi = int(opts.get("max_iter", 5000))
            tol = flit(float(opts.get("tol", 1e-10)), "f64")
            lines.append(f"let model = bml.ml.Lasso {{ alpha: {alpha}, fit_intercept: {fi}, max_iter: {mi}u64, tol: {tol} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let coef = fitted.coefficients()")
            lines.append("let intercept = fitted.intercept()")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [("coef", "coef", "jvec_f64"), ("intercept", "intercept", "jf64"), ("predict", "predict", "jvec_f64"), ("score", "score", "jf64")]
        elif op == "elastic_net":
            alpha = flit(float(opts["alpha"]), "f64")
            l1r = flit(float(opts["l1_ratio"]), "f64")
            fi = "true" if opts.get("fit_intercept", True) else "false"
            mi = int(opts.get("max_iter", 5000))
            tol = flit(float(opts.get("tol", 1e-10)), "f64")
            lines.append(f"let model = bml.ml.ElasticNet {{ alpha: {alpha}, l1_ratio: {l1r}, fit_intercept: {fi}, max_iter: {mi}u64, tol: {tol} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let coef = fitted.coefficients()")
            lines.append("let intercept = fitted.intercept()")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [("coef", "coef", "jvec_f64"), ("intercept", "intercept", "jf64"), ("predict", "predict", "jvec_f64"), ("score", "score", "jf64")]
        elif op == "svm_classifier":
            c_val = flit(float(opts["C"]), "f64")
            mi = int(opts.get("max_iter", 2000))
            tol = flit(float(opts.get("tol", 1e-6)), "f64")
            kname = str(opts["kernel"])
            if kname == "linear":
                k_expr = "bml.ml.Kernel.Linear"
            elif kname == "rbf":
                gamma = flit(float(opts["gamma"]), "f64")
                k_expr = f"bml.ml.Kernel.Rbf {{ gamma: {gamma} }}"
            else:
                raise ValueError(f"unsupported svm kernel {kname}")
            lines.append(f"let model = bml.ml.SvmClassifier {{ C: {c_val}, kernel: {k_expr}, max_iter: {mi}u64, tol: {tol} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append("let intercept = fitted.intercept()")
            lines.append(f"let decision_function = fitted.decision_function({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("intercept", "intercept", "jf64"),
                ("decision_function", "decision_function", "jvec_f64"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op == "variance_threshold":
            thr = flit(float(opts["threshold"]), "f64")
            lines.append(f"let fitted = bml.ml.VarianceThreshold.fit(bml.ml.VarianceThreshold {{ threshold: {thr} }}, {v['X']})?")
            lines.append("let variances = fitted.variances()")
            lines.append("let support_indices = fitted.support_indices()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            outputs += [("variances", "variances", "jvec_f64"), ("support_indices", "support_indices", "jvec_i64"), ("transform", "transform", "jarray")]
        elif op == "select_k_best":
            k = int(opts["k"])
            sf = "bml.ml.ScoreFunc.Chi2" if opts["score_func"] == "chi2" else "bml.ml.ScoreFunc.FClassif"
            lines.append(f"let fitted = bml.ml.SelectKBest.fit(bml.ml.SelectKBest {{ score_func: {sf}, k: {k}u64 }}, {v['X']}, {v['y']})?")
            lines.append("let scores = fitted.scores()")
            lines.append("let pvalues = fitted.pvalues()")
            lines.append("let support_indices = fitted.support_indices()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            outputs += [
                ("scores", "scores", "jvec_f64"),
                ("pvalues", "pvalues", "jvec_f64"),
                ("support_indices", "support_indices", "jvec_i64"),
                ("transform", "transform", "jarray"),
            ]
        elif op == "rfe_linear":
            nfs = int(opts["n_features_to_select"])
            st = int(opts["step"])
            lines.append(
                f"let fitted = bml.ml.RFE.fit(bml.ml.RFE {{ estimator: bml.ml.RfeEstimator.Linear(bml.ml.LinearRegression {{}}), n_features_to_select: {nfs}u64, step: {st}u64 }}, {v['X']}, {v['y']})?"
            )
            lines.append("let support_indices = fitted.support_indices()")
            lines.append("let ranking = fitted.ranking()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            lines.append(f"let predict = fitted.predict({v['X']})?")
            lines.append(f"let score = fitted.score({v['X']}, {v['y']})?")
            outputs += [
                ("support_indices", "support_indices", "jvec_i64"),
                ("ranking", "ranking", "jvec_i64"),
                ("transform", "transform", "jarray"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "polynomial_features":
            lines.append(f"let deg2_full = bml.ml.PolynomialFeatures.fit_transform(bml.ml.PolynomialFeatures {{ degree: 2u64, interaction_only: false, include_bias: true }}, {v['X']})?")
            lines.append(f"let deg3_inter_nobias = bml.ml.PolynomialFeatures.fit_transform(bml.ml.PolynomialFeatures {{ degree: 3u64, interaction_only: true, include_bias: false }}, {v['X']})?")
            outputs += [("deg2_full", "deg2_full", "jarray"), ("deg3_inter_nobias", "deg3_inter_nobias", "jarray")]
        elif op == "one_hot_encoder":
            lines.append(f"let f_ign = bml.ml.OneHotEncoder.fit(bml.ml.OneHotEncoder {{ handle_unknown_ignore: true, drop_first: false }}, {v['X']})?")
            lines.append(f"let full_train = f_ign.transform({v['X']})?")
            lines.append(f"let eval_unknown_ignored = f_ign.transform({v['X_eval_unknown']})?")
            lines.append(f"let drop_first_train = bml.ml.OneHotEncoder.fit_transform(bml.ml.OneHotEncoder {{ handle_unknown_ignore: false, drop_first: true }}, {v['X']})?")
            outputs += [
                ("full_train", "full_train", "jarray"),
                ("eval_unknown_ignored", "eval_unknown_ignored", "jarray"),
                ("drop_first_train", "drop_first_train", "jarray"),
            ]
        elif op == "min_max_scaler":
            fmin = flit(float(opts["feature_min"]), "f64")
            fmax = flit(float(opts["feature_max"]), "f64")
            lines.append(f"let fitted = bml.ml.MinMaxScaler.fit(bml.ml.MinMaxScaler {{ feature_min: {fmin}, feature_max: {fmax} }}, {v['X']})?")
            lines.append("let data_min = fitted.data_min()")
            lines.append("let data_max = fitted.data_max()")
            lines.append("let scale = fitted.scale()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            lines.append("let inverse_transform = fitted.inverse_transform(transform)?")
            outputs += [
                ("data_min", "data_min", "jvec_f64"),
                ("data_max", "data_max", "jvec_f64"),
                ("scale", "scale", "jvec_f64"),
                ("transform", "transform", "jarray"),
                ("inverse_transform", "inverse_transform", "jarray"),
            ]
        elif op == "robust_scaler":
            lines.append(f"let fitted = bml.ml.RobustScaler.fit(bml.ml.RobustScaler {{}}, {v['X']})?")
            lines.append("let center = fitted.center()")
            lines.append("let scale = fitted.scale()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            lines.append("let inverse_transform = fitted.inverse_transform(transform)?")
            outputs += [
                ("center", "center", "jvec_f64"),
                ("scale", "scale", "jvec_f64"),
                ("transform", "transform", "jarray"),
                ("inverse_transform", "inverse_transform", "jarray"),
            ]
        elif op == "simple_imputer":
            fv = flit(float(opts["fill_value"]), "f64")
            lines.append(f"let r_n = {v['X_values']}.rows()")
            lines.append(f"let c_n = {v['X_values']}.cols()")
            lines.append("let nan_flat: Vec<f64> = []")
            lines.append("for i in 0..r_n {")
            lines.append("    for j in 0..c_n {")
            lines.append(f"        if ({v['X_missing_mask']}.get(i, j)?) > 0.5f64 {{ nan_flat.push(std.f64.NAN) }} else {{ nan_flat.push({v['X_values']}.get(i, j)?) }}")
            lines.append("    }")
            lines.append("}")
            lines.append("let x_nan = bml.array.Array.from_f64(r_n, c_n, nan_flat)?")
            lines.append("let f_mean = bml.ml.SimpleImputer.fit(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.Mean }, x_nan)?")
            lines.append("let mean_stats = f_mean.statistics()")
            lines.append("let mean_transform = f_mean.transform(x_nan)?")
            lines.append("let f_med = bml.ml.SimpleImputer.fit(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.Median }, x_nan)?")
            lines.append("let median_stats = f_med.statistics()")
            lines.append("let median_transform = f_med.transform(x_nan)?")
            lines.append("let f_freq = bml.ml.SimpleImputer.fit(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.MostFrequent }, x_nan)?")
            lines.append("let freq_stats = f_freq.statistics()")
            lines.append("let freq_transform = f_freq.transform(x_nan)?")
            lines.append(f"let const_transform = bml.ml.SimpleImputer.fit_transform(bml.ml.SimpleImputer {{ strategy: bml.ml.ImputeStrategy.Constant {{ value: {fv} }} }}, x_nan)?")
            outputs += [
                ("mean_stats", "mean_stats", "jvec_f64"),
                ("mean_transform", "mean_transform", "jarray"),
                ("median_stats", "median_stats", "jvec_f64"),
                ("median_transform", "median_transform", "jarray"),
                ("freq_stats", "freq_stats", "jvec_f64"),
                ("freq_transform", "freq_transform", "jarray"),
                ("const_transform", "const_transform", "jarray"),
            ]
        elif op == "gaussian_process":
            ls = flit(float(opts["length_scale"]), "f64")
            alpha = flit(float(opts["alpha"]), "f64")
            lines.append(f"let fitted = bml.ml.GaussianProcessRegressor.fit(bml.ml.GaussianProcessRegressor {{ length_scale: {ls}, alpha: {alpha}, normalize_y: false }}, {v['X']}, {v['y']})?")
            lines.append(f"let pred_pair = fitted.predict({v['X_eval']})?")
            lines.append("let mean = pred_pair.0")
            lines.append("let std = pred_pair.1")
            lines.append("let log_marginal_likelihood = fitted.log_marginal_likelihood()")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("mean", "mean", "jvec_f64"),
                ("std", "std", "jvec_f64"),
                ("log_marginal_likelihood", "log_marginal_likelihood", "jf64"),
                ("score", "score", "jf64"),
            ]
        elif op == "isotonic_regression":
            inc = "true" if opts.get("increasing", True) else "false"
            hb = "true" if opts.get("has_bounds", False) else "false"
            ymin = flit(float(opts.get("y_min", 0.0)), "f64")
            ymax = flit(float(opts.get("y_max", 1.0)), "f64")
            lines.append(
                f"let fitted = bml.ml.IsotonicRegression.fit(bml.ml.IsotonicRegression {{ increasing: {inc}, has_bounds: {hb}, y_min: {ymin}, y_max: {ymax}, out_of_bounds: bml.ml.OutOfBounds.Clip }}, {v['x']}, {v['y']})?"
            )
            lines.append("let x_thresholds = fitted.x_thresholds()")
            lines.append("let y_thresholds = fitted.y_thresholds()")
            lines.append(f"let train_pred = fitted.predict({v['x']})?")
            lines.append(f"let eval_pred = fitted.predict({v['x_eval']})?")
            lines.append(f"let score = fitted.score({v['x']}, {v['y']})?")
            outputs += [
                ("x_thresholds", "x_thresholds", "jvec_f64"),
                ("y_thresholds", "y_thresholds", "jvec_f64"),
                ("train_pred", "train_pred", "jvec_f64"),
                ("eval_pred", "eval_pred", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "cross_val_and_grid_search":
            ns = int(opts["n_splits"])
            pa = flit(float(opts["pipe_alpha"]), "f64")
            a_lit = ", ".join(flit(float(a), "f64") for a in opts["alphas"])
            lines.append(f"let cv = bml.ml.KFold {{ n_splits: {ns}u64, shuffle: false, seed: 0u64 }}")
            lines.append("let stages: Vec<bml.ml.Stage> = []")
            lines.append("stages.push(bml.ml.Stage.Scaler(bml.ml.StandardScaler {}))")
            lines.append(f"stages.push(bml.ml.Stage.Ridge(bml.ml.Ridge {{ alpha: {pa}, fit_intercept: true }}))")
            lines.append("let pipe = bml.ml.Pipeline.new(stages)")
            lines.append(f"let pipe_cv_scores = bml.ml.cross_val_score(pipe, {v['X']}, {v['y']}, cv)?")
            lines.append(
                f"let gs = bml.ml.GridSearchCV {{ space: bml.ml.SearchSpace.RidgeAlpha {{ alphas: [{a_lit}], fit_intercept: true }}, cv, standardize: true }}"
            )
            lines.append(f"let fitted_gs = gs.fit({v['X']}, {v['y']})?")
            lines.append("let grid_cv_scores = fitted_gs.cv_scores()")
            lines.append("let best_index = fitted_gs.best_index()")
            lines.append("let best_alpha = fitted_gs.best_param_value()")
            lines.append("let best_score = fitted_gs.best_score()")
            lines.append(f"let predict = fitted_gs.predict({v['X']})?")
            lines.append(f"let score = fitted_gs.score({v['X']}, {v['y']})?")
            outputs += [
                ("pipe_cv_scores", "pipe_cv_scores", "jvec_f64"),
                ("grid_cv_scores", "grid_cv_scores", "jvec_f64"),
                ("best_index", "best_index", "ju64"),
                ("best_alpha", "best_alpha", "jf64"),
                ("best_score", "best_score", "jf64"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "decision_tree_predict_proba":
            crit = int(opts["criterion"])
            md = int(opts["max_depth"])
            mss = int(opts["min_samples_split"])
            msl = int(opts["min_samples_leaf"])
            lines.append(f"let model = bml.ml.DecisionTreeClassifier {{ criterion: {crit}u64, max_depth: {md}u64, min_samples_split: {mss}u64, min_samples_leaf: {msl}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let depth = fitted.depth().to_i64()")
            lines.append("let n_leaves = fitted.n_leaves().to_i64()")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("predict_proba", "proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
                ("depth", "depth", "ji64"),
                ("n_leaves", "n_leaves", "ji64"),
            ]
        elif op == "adaboost_samme_stumps":
            ne = int(opts["n_estimators"])
            lr = flit(float(opts["learning_rate"]), "f64")
            lines.append(f"let model = bml.ml.AdaBoostClassifier {{ n_estimators: {ne}u64, learning_rate: {lr} }}")
            lines.append(f"let fitted = model.fit({v['X']}, {v['y']})?")
            lines.append("let classes = fitted.classes()")
            lines.append("let est_w = fitted.estimator_weights()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let fi = fitted.feature_importances()")
            outputs += [
                ("classes", "classes", "jvec_i64"),
                ("estimator_weights", "est_w", "jvec_f64"),
                ("predict_proba", "proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
                ("feature_importances", "fi", "jvec_f64"),
            ]
        elif op == "huber_regressor_mad":
            alpha_v = flit(float(opts["alpha"]), "f64")
            eps_v = flit(float(opts["epsilon"]), "f64")
            fi = "true" if opts.get("fit_intercept", True) else "false"
            mi = int(opts["max_iter"])
            tol_v = flit(float(opts["tol"]), "f64")
            lines.append(f"let model = bml.ml.HuberRegressor {{ alpha: {alpha_v}, delta: {eps_v}, fit_intercept: {fi}, max_iter: {mi}u64, tol: {tol_v}, fit_scale: true }}")
            lines.append(f"let fitted = model.fit_mad({v['X']}, {v['y']})?")
            lines.append("let coef = fitted.coefficients()")
            lines.append("let intercept = fitted.intercept()")
            lines.append("let scale = fitted.scale()")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("coef", "coef", "jvec_f64"),
                ("intercept", "intercept", "jf64"),
                ("scale", "scale", "jf64"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "spectral_clustering":
            nc = int(opts["n_clusters"])
            gm = flit(float(opts["gamma"]), "f64")
            ni = int(opts["n_init"])
            mi = int(opts["max_iter"])
            tol_v = flit(float(opts["tol"]), "f64")
            sd = int(opts["seed"])
            lines.append(f"let model = bml.ml.SpectralClustering {{ n_clusters: {nc}u64, gamma: {gm}, n_init: {ni}u64, max_iter: {mi}u64, tol: {tol_v}, seed: {sd}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']})?")
            lines.append("let labels = fitted.labels()")
            lines.append("let n_clusters = fitted.n_clusters()")
            lines.append("let affinity_matrix = fitted.affinity_matrix()")
            outputs += [
                ("labels", "labels", "jvec_i64"),
                ("n_clusters", "n_clusters", "ju64"),
                ("affinity_matrix", "affinity_matrix", "jarray"),
            ]
        elif op == "hist_gbdt_regressor":
            ne = int(opts["n_estimators"])
            lr = flit(float(opts["learning_rate"]), "f64")
            mlv = int(opts["max_leaves"])
            md = int(opts["max_depth"])
            msl = int(opts["min_samples_leaf"])
            l2 = flit(float(opts["l2_regularization"]), "f64")
            mb = int(opts["max_bins"])
            lines.append(
                f"let model = bml.ml.HistGradientBoostingRegressor {{ n_estimators: {ne}u64, learning_rate: {lr}, max_leaves: {mlv}u64, max_depth: {md}u64, max_bins: {mb}u64, l2_regularization: {l2}, min_samples_leaf: {msl}u64, seed: 0u64 }}"
            )
            lines.append(f"let fitted0 = model.fit({v['X_train']}, {v['y_train']})?")
            lines.append(
                f"let fitted_par = provide {{ std.tasks.Tasks.Deterministic }} {{ bml.parallel.fit_hist_gbdt_regressor_par(model, {v['X_train']}, {v['y_train']})? }}"
            )
            lines.append(f"let pred0 = fitted0.predict({v['X_eval']})?")
            lines.append(f"let pred_par = fitted_par.predict({v['X_eval']})?")
            lines.append("assert_vectors_bits_eq(pred0, pred_par)?")
            lines.append("let fitted = bml.ml.FittedHistGradientBoostingRegressor.from_bytes(fitted0.to_bytes())?")
            lines.append(f"let train_predict = fitted.predict({v['X_train']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append("assert_vectors_bits_eq(pred0, predict)?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let n_iter = fitted.n_iter()")
            outputs += [
                ("train_predict", "train_predict", "jvec_f64"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
                ("n_iter", "n_iter", "ju64"),
            ]
        elif op == "hist_gbdt_classifier":
            ne = int(opts["n_estimators"])
            lr = flit(float(opts["learning_rate"]), "f64")
            mlv = int(opts["max_leaves"])
            md = int(opts["max_depth"])
            msl = int(opts["min_samples_leaf"])
            l2 = flit(float(opts["l2_regularization"]), "f64")
            mb = int(opts["max_bins"])
            lines.append(
                f"let model = bml.ml.HistGradientBoostingClassifier {{ n_estimators: {ne}u64, learning_rate: {lr}, max_leaves: {mlv}u64, max_depth: {md}u64, max_bins: {mb}u64, l2_regularization: {l2}, min_samples_leaf: {msl}u64, seed: 0u64 }}"
            )
            if fx["expected"]["status"] == "error":
                lines.append(f"let _ = model.fit({v['X_train']}, {v['y_train']})?")
            else:
                lines.append(f"let fitted0 = model.fit({v['X_train']}, {v['y_train']})?")
                lines.append(
                    f"let fitted_par = provide {{ std.tasks.Tasks.Deterministic }} {{ bml.parallel.fit_hist_gbdt_classifier_par(model, {v['X_train']}, {v['y_train']})? }}"
                )
                lines.append(f"let proba0 = fitted0.predict_proba({v['X_eval']})?")
                lines.append(f"let proba_par = fitted_par.predict_proba({v['X_eval']})?")
                lines.append("assert_arrays_bits_eq(proba0, proba_par)?")
                lines.append("let fitted = bml.ml.FittedHistGradientBoostingClassifier.from_bytes(fitted0.to_bytes())?")
                lines.append("let classes = fitted.classes()")
                lines.append(f"let decision_function = fitted.decision_function({v['X_eval']})?")
                lines.append(f"let predict_proba = fitted.predict_proba({v['X_eval']})?")
                lines.append("assert_arrays_bits_eq(proba0, predict_proba)?")
                lines.append(f"let predict = fitted.predict({v['X_eval']})?")
                lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
                outputs += [
                    ("classes", "classes", "jvec_i64"),
                    ("decision_function", "decision_function", "jarray"),
                    ("predict_proba", "predict_proba", "jarray"),
                    ("predict", "predict", "jvec_i64"),
                    ("score", "score", "jf64"),
                ]
        elif op == "column_transformer_feature_pipeline":
            alpha_v = flit(float(opts["ridge_alpha"]), "f64")
            lines.append(
                "let ct = bml.ml.ColumnTransformer { specs: [bml.ml.ColumnSpec.chain([0u64, 1u64], [bml.ml.FeatureStep.SimpleImputer(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.Median }), bml.ml.FeatureStep.StandardScaler(bml.ml.StandardScaler {})]), bml.ml.ColumnSpec.single([2u64], bml.ml.FeatureStep.OneHotEncoder(bml.ml.OneHotEncoder { handle_unknown_ignore: true, drop_first: false })), bml.ml.ColumnSpec.single([3u64], bml.ml.FeatureStep.MinMaxScaler(bml.ml.MinMaxScaler { feature_min: 0.0f64, feature_max: 1.0f64 }))], remainder: bml.ml.ColumnRemainder.Drop }"
            )
            lines.append("let stages: Vec<bml.ml.PipelineStage> = [bml.ml.PipelineStage.ColumnTransformer(ct)]")
            lines.append(f"let fp_trans = bml.ml.FeaturePipeline.transformer(stages).fit_unsupervised({v['X_train']})?")
            lines.append(
                f"let fp_sup = bml.ml.FeaturePipeline.with_estimator(stages, bml.ml.PipelineEstimator.Ridge(bml.ml.Ridge {{ alpha: {alpha_v}, fit_intercept: true }})).fit({v['X_train']}, {v['y_train']})?"
            )
            lines.append(f"let transformed_train = fp_trans.transform({v['X_train']})?")
            lines.append(f"let transformed_eval = fp_trans.transform({v['X_eval']})?")
            lines.append(f"let sup_eval = fp_sup.transform_features({v['X_eval']})?")
            lines.append("assert_arrays_bits_eq(transformed_eval, sup_eval)?")
            lines.append(f"let predict = fp_sup.predict({v['X_eval']})?")
            lines.append(f"let score = fp_sup.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let n_features_out = transformed_eval.cols()")
            outputs += [
                ("transformed_train", "transformed_train", "jarray"),
                ("transformed_eval", "transformed_eval", "jarray"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
                ("n_features_out", "n_features_out", "ju64"),
            ]
        elif op == "gradient_boosting_regressor":
            ne = int(opts["n_estimators"])
            lr = flit(float(opts["learning_rate"]), "f64")
            md = int(opts["max_depth"])
            mss = int(opts["min_samples_split"])
            msl = int(opts["min_samples_leaf"])
            lines.append(
                f"let fitted = (bml.ml.GradientBoostingRegressor {{ n_estimators: {ne}u64, learning_rate: {lr}, max_depth: {md}u64, min_samples_split: {mss}u64, min_samples_leaf: {msl}u64 }}).fit({v['X_train']}, {v['y_train']})?"
            )
            lines.append("let init_mean = fitted.init_prediction()")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("init_mean", "init_mean", "jf64"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "random_forest_classifier":
            ne = int(opts["n_estimators"])
            md = int(opts["max_depth"])
            sd = int(opts["seed"])
            lines.append(
                f"let model = bml.ml.RandomForestClassifier {{ n_estimators: {ne}u64, max_depth: {md}u64, seed: {sd}u64 }}"
            )
            lines.append(f"let fitted = model.fit({v['X_train']}, {v['y_train']})?")
            lines.append(
                f"let fitted_par = provide {{ std.tasks.Tasks.Deterministic }} {{ bml.parallel.fit_random_forest_classifier_par(model, {v['X_train']}, {v['y_train']})? }}"
            )
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let predict_par = fitted_par.predict({v['X_eval']})?")
            lines.append("assert_vectors_bits_eq(predict, predict_par)?")
            lines.append(f"let predict_proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let importances_sum = fitted.feature_importances().sum()")
            outputs += [
                ("classes", "fitted.classes()", "jvec_i64"),
                ("predict", "predict", "jvec_i64"),
                ("predict_proba", "predict_proba", "jarray"),
                ("score", "score", "jf64"),
                ("importances_sum", "importances_sum", "jf64"),
            ]
        elif op == "random_forest_regressor":
            ne = int(opts["n_estimators"])
            md = int(opts["max_depth"])
            mf = int(opts["max_features"])
            sd = int(opts["seed"])
            lines.append(
                f"let model = bml.ml.RandomForestRegressor {{ n_estimators: {ne}u64, max_depth: {md}u64, max_features: {mf}u64, seed: {sd}u64 }}"
            )
            lines.append(f"let fitted = model.fit({v['X_train']}, {v['y_train']})?")
            lines.append(
                f"let fitted_par = provide {{ std.tasks.Tasks.Deterministic }} {{ bml.parallel.fit_random_forest_regressor_par(model, {v['X_train']}, {v['y_train']})? }}"
            )
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let predict_par = fitted_par.predict({v['X_eval']})?")
            lines.append("assert_vectors_bits_eq(predict, predict_par)?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            lines.append("let importances_sum = fitted.feature_importances().sum()")
            outputs += [
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
                ("importances_sum", "importances_sum", "jf64"),
            ]
        elif op == "kmeans_clustering":
            nc = int(opts["n_clusters"])
            ni = int(opts["n_init"])
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            sd = int(opts["seed"])
            lines.append(
                f"let fitted = (bml.ml.KMeans {{ n_clusters: {nc}u64, max_iter: {mi}u64, tol: {tol}, seed: {sd}u64, n_init: {ni}u64 }}).fit({v['X']})?"
            )
            lines.append("let raw_centers = fitted.centers()?")
            lines.append("let (sorted_centers, remap) = sort_rows_by_col0(raw_centers)?")
            lines.append("let canonical_labels = canonicalize_vec_labels(fitted.labels())?")
            lines.append(f"let raw_eval = fitted.predict({v['X_eval']})?")
            lines.append("let eval_sorted_labels = remap_vec_labels(raw_eval, remap)?")
            outputs += [
                ("sorted_centers", "sorted_centers", "jarray"),
                ("canonical_labels", "canonical_labels", "jvec_u64"),
                ("eval_sorted_labels", "eval_sorted_labels", "jvec_u64"),
                ("inertia", "fitted.inertia()", "jf64"),
            ]
        elif op == "gaussian_mixture_full":
            nc = int(opts["n_components"])
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            rc = flit(float(opts["reg_covar"]), "f64")
            sd = int(opts["seed"])
            lines.append(
                f"let fitted = (bml.ml.GaussianMixture {{ n_components: {nc}u64, covariance_type: bml.ml.CovarianceType.Full, max_iter: {mi}u64, tol: {tol}, reg_covar: {rc}, seed: {sd}u64 }}).fit({v['X']})?"
            )
            lines.append("let (sorted_weights, sorted_means, sorted_covs) = gmm_sort_2comp(fitted)?")
            lines.append(f"let score_samples = fitted.score_samples({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']})?")
            outputs += [
                ("sorted_weights", "sorted_weights", "jvec_f64"),
                ("sorted_means", "sorted_means", "jarray"),
                ("sorted_covs", "sorted_covs", "jarray"),
                ("score_samples", "score_samples", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "sgd_classifier_log":
            al = flit(float(opts["alpha"]), "f64")
            et = flit(float(opts["eta0"]), "f64")
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            sd = int(opts["seed"])
            lines.append(
                f"let fitted = (bml.ml.SGDClassifier {{ loss: bml.ml.SgdClassifierLoss.Log, alpha: {al}, fit_intercept: true, max_iter: {mi}u64, tol: {tol}, eta0: {et}, seed: {sd}u64 }}).fit({v['X_train']}, {v['y_train']})?"
            )
            lines.append(f"let predict_proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("coef", "fitted.coefficients()", "jvec_f64"),
                ("intercept", "fitted.intercept()", "jf64"),
                ("predict_proba", "predict_proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op == "sgd_regressor_sq":
            al = flit(float(opts["alpha"]), "f64")
            et = flit(float(opts["eta0"]), "f64")
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            sd = int(opts["seed"])
            lines.append(
                f"let fitted = (bml.ml.SGDRegressor {{ loss: bml.ml.SgdRegressorLoss.Squared, alpha: {al}, fit_intercept: true, max_iter: {mi}u64, tol: {tol}, eta0: {et}, seed: {sd}u64 }}).fit({v['X_train']}, {v['y_train']})?"
            )
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("coef", "fitted.coefficients()", "jvec_f64"),
                ("intercept", "fitted.intercept()", "jf64"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "svm_regressor_linear":
            cv = flit(float(opts["C"]), "f64")
            ep = flit(float(opts["epsilon"]), "f64")
            et = flit(float(opts["eta0"]), "f64")
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            lines.append(
                f"let fitted = (bml.ml.SvmRegressor {{ C: {cv}, epsilon: {ep}, kernel: bml.ml.Kernel.Linear, max_iter: {mi}u64, eta0: {et}, tol: {tol} }}).fit({v['X_train']}, {v['y_train']})?"
            )
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("coef", "fitted.coefficients()", "jvec_f64"),
                ("intercept", "fitted.intercept()", "jf64"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "stratified_kfold_splits":
            ns = int(opts["n_splits"])
            lines.append(f"let folds = (bml.ml.StratifiedKFold {{ n_splits: {ns}u64, shuffle: false, seed: 0u64 }}).split({v['y']})?")
            lines.append(f"let (train_sizes, test_sizes, c0, c1, c2, disjoint_ok) = stratified_kfold_summary(folds, {v['y']}, 3u64)?")
            outputs += [
                ("train_sizes", "train_sizes", "jvec_u64"),
                ("test_sizes", "test_sizes", "jvec_u64"),
                ("fold0_class_counts", "c0", "jvec_u64"),
                ("fold1_class_counts", "c1", "jvec_u64"),
                ("fold2_class_counts", "c2", "jvec_u64"),
                ("disjoint_complete", "disjoint_ok", "ju64"),
            ]
        elif op == "tsne_pca_separation":
            nc = int(opts["n_components"])
            pp = flit(float(opts["perplexity"]), "f64")
            lr = flit(float(opts.get("learning_rate", 50.0)), "f64")
            ee = flit(float(opts.get("early_exaggeration", 4.0)), "f64")
            eei = int(opts.get("early_exaggeration_iter", 40))
            mi = int(opts["max_iter"])
            sd = int(opts["seed"])
            lines.append(
                f"let emb = (bml.ml.TSNE {{ n_components: {nc}u64, perplexity: {pp}, learning_rate: {lr}, early_exaggeration: {ee}, early_exaggeration_iter: {eei}u64, max_iter: {mi}u64, init: bml.ml.TsneInit.Pca, seed: {sd}u64 }}).fit_transform({v['X']})?"
            )
            lines.append(f"let nn_purity = manifold_1nn_purity(emb, {v['labels']})?")
            lines.append(f"let well_sep = manifold_well_separated(emb, {v['labels']})?")
            outputs += [
                ("rows", "emb.rows()", "ju64"),
                ("cols", "emb.cols()", "ju64"),
                ("nn_purity", "nn_purity", "jf64"),
                ("well_separated", "well_sep", "ju64"),
            ]
        elif op == "umap_graph_and_transform":
            nc = int(opts["n_components"])
            nn_k = int(opts["n_neighbors"])
            ne = int(opts["n_epochs"])
            sd = int(opts["seed"])
            lines.append(
                f"let fitted = (bml.ml.Umap {{ n_components: {nc}u64, n_neighbors: {nn_k}u64, n_epochs: {ne}u64, seed: {sd}u64 }}).fit({v['X']})?"
            )
            lines.append("let emb = fitted.embedding()")
            lines.append("let graph_has_edges = if fitted.graph_nnz() > 0u64 { 1u64 } else { 0u64 }")
            lines.append(f"let nn_purity = manifold_1nn_purity(emb, {v['labels']})?")
            lines.append(f"let z_eval = fitted.transform({v['X_eval']})?")
            lines.append(f"let z_eval2 = fitted.transform({v['X_eval']})?")
            lines.append("assert_arrays_bits_eq(z_eval, z_eval2)?")
            lines.append(f"let eval_cluster_match = nearest_embedded_cluster(emb, {v['labels']}, z_eval)?")
            outputs += [
                ("rows", "emb.rows()", "ju64"),
                ("cols", "emb.cols()", "ju64"),
                ("graph_has_edges", "graph_has_edges", "ju64"),
                ("nn_purity", "nn_purity", "jf64"),
                ("eval_cluster_match", "eval_cluster_match", "jvec_u64"),
            ]
        elif op == "logistic_multinomial_lbfgs":
            cv = flit(float(opts["C"]), "f64")
            tol = flit(float(opts["tol"]), "f64")
            mi = int(opts["max_iter"])
            lines.append(
                f"let fitted = (bml.ml.LogisticRegression {{ C: {cv}, fit_intercept: true, max_iter: {mi}u64, tol: {tol}, solver: bml.ml.LogisticSolver.Lbfgs }}).fit({v['X_train']}, {v['y_train']})?"
            )
            lines.append("let coef_matrix = fitted.coef_matrix()?")
            lines.append("let intercept_vec = fitted.intercept_vec()")
            lines.append(f"let predict_proba = fitted.predict_proba({v['X_eval']})?")
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            lines.append(f"let score = fitted.score({v['X_eval']}, {v['y_eval']})?")
            outputs += [
                ("classes", "fitted.classes()", "jvec_i64"),
                ("coef_matrix", "coef_matrix", "jarray"),
                ("intercept_vec", "intercept_vec", "jvec_f64"),
                ("predict_proba", "predict_proba", "jarray"),
                ("predict", "predict", "jvec_i64"),
                ("score", "score", "jf64"),
            ]
        elif op == "huber_sklearn_owen":
            al = flit(float(opts["alpha"]), "f64")
            dl = flit(float(opts["delta"]), "f64")
            mi = int(opts["max_iter"])
            tol = flit(float(opts["tol"]), "f64")
            lines.append(
                f"let fitted = (bml.ml.HuberRegressor {{ alpha: {al}, delta: {dl}, fit_intercept: true, max_iter: {mi}u64, tol: {tol}, fit_scale: true }}).fit_sklearn_parity({v['X_train']}, {v['y_train']})?"
            )
            lines.append(f"let predict = fitted.predict({v['X_eval']})?")
            outputs += [
                ("coef", "fitted.coefficients()", "jvec_f64"),
                ("intercept", "fitted.intercept()", "jf64"),
                ("scale", "fitted.scale()", "jf64"),
                ("predict", "predict", "jvec_f64"),
            ]
        elif op == "knn_distance_weighted":
            k_nn = int(opts["n_neighbors"])
            lines.append(
                f"let fc = (bml.ml.KNeighborsClassifier {{ k: {k_nn}u64, weights: bml.ml.Weights.Distance }}).fit({v['X_train']}, {v['y_clf']})?"
            )
            lines.append(
                f"let fr = (bml.ml.KNeighborsRegressor {{ k: {k_nn}u64, weights: bml.ml.Weights.Distance }}).fit({v['X_train']}, {v['y_reg']})?"
            )
            lines.append(f"let clf_proba = fc.predict_proba({v['X_eval']})?")
            lines.append(f"let clf_pred = fc.predict({v['X_eval']})?")
            lines.append(f"let reg_pred = fr.predict({v['X_eval']})?")
            outputs += [
                ("clf_proba", "clf_proba", "jarray"),
                ("clf_pred", "clf_pred", "jvec_i64"),
                ("reg_pred", "reg_pred", "jvec_f64"),
            ]
        elif op == "error_knn_zero_k":
            lines.append(f"let _ = (bml.ml.KNeighborsClassifier {{ k: 0u64 }}).fit({v['X']}, {v['y']})?")
        elif op == "error_kmeans_k_gt_n":
            nc = int(opts["n_clusters"])
            lines.append(f"let _ = (bml.ml.KMeans {{ n_clusters: {nc}u64 }}).fit({v['X']})?")
        elif op == "error_logistic_nan":
            lines.append(f"let _ = (bml.ml.LogisticRegression {{}}).fit({v['X']}, {v['y']})?")
        elif op == "error_pca_k_gt_min_np":
            nc = int(opts["n_components"])
            lines.append(f"let _ = (bml.ml.PCA {{ n_components: {nc}u64 }}).fit({v['X']})?")
        elif op == "truncated_svd_dense_and_csr":
            nc = int(opts["n_components"])
            ni = int(opts["n_iter"])
            no = int(opts["n_oversamples"])
            sd = int(opts["seed"])
            lines.append(
                f"let f_dense = (bml.ml.TruncatedSVD {{ n_components: {nc}u64, algorithm: bml.ml.SvdAlgorithm.Exact, n_iter: {ni}u64, n_oversamples: {no}u64, seed: {sd}u64 }}).fit({v['X']})?"
            )
            lines.append(f"let x_csr = bml.sci.Csr.from_dense({v['X']})")
            lines.append(
                f"let f_csr = (bml.ml.TruncatedSVD {{ n_components: {nc}u64, algorithm: bml.ml.SvdAlgorithm.Randomized, n_iter: {ni}u64, n_oversamples: {no}u64, seed: {sd}u64 }}).fit_csr(x_csr)?"
            )
            lines.append("let components = f_dense.components()?")
            lines.append(f"let dense_transform = f_dense.transform({v['X']})?")
            lines.append("let csr_transform = f_csr.transform_csr(x_csr)?")
            outputs += [
                ("singular_values", "f_dense.singular_values()", "jvec_f64"),
                ("components", "components", "jarray"),
                ("explained_variance", "f_dense.explained_variance()", "jvec_f64"),
                ("explained_variance_ratio", "f_dense.explained_variance_ratio()", "jvec_f64"),
                ("dense_transform", "dense_transform", "jarray"),
                ("csr_transform", "csr_transform", "jarray"),
            ]
        elif op == "hnsw_ann_queries":
            k_nn = int(opts["k"])
            m_v = int(opts["m"])
            efc = int(opts["ef_construction"])
            efs = int(opts["ef_search"])
            sd = int(opts["seed"])
            lines.append(
                f"let idx = (bml.ml.Hnsw {{ m: {m_v}u64, ef_construction: {efc}u64, ef_search: {efs}u64, seed: {sd}u64 }}).fit({v['data']})?"
            )
            lines.append(f"let res = idx.query({v['queries']}, {k_nn}u64)?")
            lines.append(f"let scratch_ok = check_hnsw_scratch_matches_batch(idx, {v['queries']}, res, {k_nn}u64, {efs}u64)?")
            outputs += [
                ("distances", "res.distances", "jarray"),
                ("indices", "jmat_u64(res.indices)", "jraw"),
                ("scratch_matches_batch", "scratch_ok", "ju64"),
            ]
        elif op == "ridge_dual_high_dim":
            al = flit(float(opts["alpha"]), "f64")
            lines.append(f"let f_int = (bml.ml.Ridge {{ alpha: {al}, fit_intercept: true }}).fit({v['X_train']}, {v['y_train']})?")
            lines.append(f"let f_noi = (bml.ml.Ridge {{ alpha: {al}, fit_intercept: false }}).fit({v['X_train']}, {v['y_train']})?")
            lines.append(f"let pred_int = f_int.predict({v['X_eval']})?")
            lines.append(f"let score_int = f_int.score({v['X_eval']}, {v['y_eval']})?")
            lines.append(f"let pred_noi = f_noi.predict({v['X_eval']})?")
            outputs += [
                ("coef_intercept", "f_int.coefficients()", "jvec_f64"),
                ("intercept", "f_int.intercept()", "jf64"),
                ("pred_intercept", "pred_int", "jvec_f64"),
                ("score_intercept", "score_int", "jf64"),
                ("coef_no_intercept", "f_noi.coefficients()", "jvec_f64"),
                ("pred_no_intercept", "pred_noi", "jvec_f64"),
            ]
        elif op == "svm_platt_and_rbf_svr":
            cc = flit(float(opts["clf_C"]), "f64")
            cg = flit(float(opts["clf_gamma"]), "f64")
            sc = flit(float(opts["svr_C"]), "f64")
            se = flit(float(opts["svr_eps"]), "f64")
            sg = flit(float(opts["svr_gamma"]), "f64")
            lines.append(
                f"let f_clf = (bml.ml.SvmClassifier {{ C: {cc}, kernel: bml.ml.Kernel.Rbf {{ gamma: {cg} }}, max_iter: 2000u64, tol: 1.0e-5f64, cache_rows: 16u64 }}).fit({v['X_clf']}, {v['y_clf']})?"
            )
            lines.append(f"let clf_acc = f_clf.score({v['X_clf']}, {v['y_clf']})?")
            lines.append(f"let platt_ok = check_svm_platt_proba(f_clf, {v['X_clf']})?")
            lines.append(
                f"let f_svr = (bml.ml.SvmRegressor {{ C: {sc}, epsilon: {se}, kernel: bml.ml.Kernel.Rbf {{ gamma: {sg} }}, max_iter: 4000u64, tol: 1.0e-6f64, cache_rows: 16u64 }}).fit({v['X_svr']}, {v['y_svr']})?"
            )
            lines.append(f"let svr_predict = f_svr.predict({v['X_svr_eval']})?")
            lines.append(f"let svr_score = f_svr.score({v['X_svr_eval']}, {v['y_svr_eval']})?")
            lines.append("let f_svr_rt = bml.ml.FittedSvmRegressor.from_bytes(f_svr.to_bytes())?")
            lines.append(f"let svr_rt_pred = f_svr_rt.predict({v['X_svr_eval']})?")
            lines.append("assert_vectors_bits_eq(svr_predict, svr_rt_pred)?")
            lines.append("let svr_codec_exact: u64 = 1u64")
            outputs += [
                ("clf_acc", "clf_acc", "jf64"),
                ("clf_proba_valid_and_ordered", "platt_ok", "ju64"),
                ("svr_predict", "svr_predict", "jvec_f64"),
                ("svr_score", "svr_score", "jf64"),
                ("svr_codec_exact", "svr_codec_exact", "ju64"),
            ]
        elif op == "rf_oob_and_perm_importance":
            ne = int(opts["n_estimators"])
            md = int(opts["max_depth"])
            sd = int(opts["seed"])
            nr = int(opts["n_repeats"])
            lines.append(
                f"let (clf_oob_ok, reg_oob_ok, par_ok, sig_ok) = check_rf_oob_and_perm({v['X']}, {v['y_clf']}, {v['y_reg']}, {ne}u64, {md}u64, {sd}u64, {nr}u64)?"
            )
            outputs += [
                ("clf_oob_high", "clf_oob_ok", "ju64"),
                ("reg_oob_high", "reg_oob_ok", "ju64"),
                ("par_oob_bit_exact", "par_ok", "ju64"),
                ("signal_dominates_noise", "sig_ok", "ju64"),
            ]
        else:
            raise ValueError(f"unsupported ml operation {op}")
    elif module == "frame":
        if op == "from_csv":
            lines.append(f"let df = bml.frame.DataFrame.from_csv({v['csv']})?")
            lines.append("let schema = df.schema_string()")
            lines.append("let filled = bml.frame.fill_null_mean(df, [\"x\"])?")
            lines.append("let xcol = filled.column(\"x\")?")
            lines.append("let x_filled = col_f64_vec(xcol)?")
            lines.append("let ncol = df.column(\"name\")?")
            lines.append("let names = col_str_join(ncol, \"|\")?")
            lines.append("let xcol0 = df.column(\"x\")?")
            lines.append("let x_valid = col_mask(xcol0)?")
            outputs += [("schema", "schema", "jstr"), ("x_filled", "x_filled", "jvec_f64"), ("names", "names", "jstr"), ("x_valid", "x_valid", "jstr")]
        elif op == "to_csv":
            lines.append(f"let df = bml.frame.DataFrame.from_csv({v['csv']})?")
            lines.append("let csv = bml.frame.to_csv(df)")
            outputs.append(("csv", "csv", "jstr"))
        elif op == "select_drop":
            sel = ", ".join(json.dumps(x) for x in opts["select"])
            drp = ", ".join(json.dumps(x) for x in opts["drop"])
            lines.append(f"let selected = {v['frame']}.select([{sel}])?")
            lines.append("let selected_csv = bml.frame.to_csv(selected)")
            lines.append(f"let dropped = {v['frame']}.drop([{drp}])?")
            lines.append("let dropped_cols = std.text.join(dropped.columns(), \"|\")")
            outputs += [("selected_csv", "selected_csv", "jstr"), ("dropped_cols", "dropped_cols", "jstr")]
        elif op == "take_filter":
            take = ", ".join(f"{int(i)}u64" for i in opts["take"])
            mask_vals = ", ".join(flit(float(x), "f64") for x in opts["mask"])
            lines.append(f"let taken = {v['frame']}.take([{take}])?")
            lines.append("let take_csv = bml.frame.to_csv(taken)")
            lines.append(f"let mask_v = bml.array.Vector.from_f64([{mask_vals}])")
            lines.append(f"let filtered = {v['frame']}.filter(mask_v)?")
            lines.append("let filter_csv = bml.frame.to_csv(filtered)")
            outputs += [("take_csv", "take_csv", "jstr"), ("filter_csv", "filter_csv", "jstr")]
        elif op == "sort_null_last":
            colname = json.dumps(opts.get("column", "score"))
            lines.append(f"let asc = bml.frame.sort_asc({v['frame']}, {colname})?")
            lines.append(f"let desc = bml.frame.sort_desc({v['frame']}, {colname})?")
            lines.append("let a_id_col = asc.column(\"id\")?")
            lines.append("let asc_ids = col_i64_vec(a_id_col)?")
            lines.append("let d_id_col = desc.column(\"id\")?")
            lines.append("let desc_ids = col_i64_vec(d_id_col)?")
            lines.append("let a_score_col = asc.column(\"score\")?")
            lines.append("let asc_valid = col_mask(a_score_col)?")
            outputs += [("asc_ids", "asc_ids", "jvec_i64"), ("desc_ids", "desc_ids", "jvec_i64"), ("asc_valid", "asc_valid", "jstr")]
        elif op == "fill_drop_nulls":
            lines.append(f"let filled = bml.frame.fill_null_mean({v['frame']}, [\"v\"])?")
            lines.append("let fv_col = filled.column(\"v\")?")
            lines.append("let filled_v = col_f64_vec(fv_col)?")
            lines.append(f"let dropped = bml.frame.drop_nulls({v['frame']}, [\"v\"])?")
            lines.append("let dk_col = dropped.column(\"k\")?")
            lines.append("let dropped_k = col_str_join(dk_col, \"|\")?")
            lines.append("let dv_col = dropped.column(\"v\")?")
            lines.append("let dropped_v = col_f64_vec(dv_col)?")
            outputs += [("filled_v", "filled_v", "jvec_f64"), ("dropped_k", "dropped_k", "jstr"), ("dropped_v", "dropped_v", "jvec_f64")]
        elif op == "inner_join":
            lines.append(f"let joined = bml.frame.inner_join({v['left']}, {v['right']}, \"id\")?")
            lines.append("let columns = std.text.join(joined.columns(), \"|\")")
            lines.append("let csv = bml.frame.to_csv(joined)")
            lines.append("let vr_col = joined.column(\"val_right\")?")
            lines.append("let val_right = col_i64_vec(vr_col)?")
            outputs += [("columns", "columns", "jstr"), ("csv", "csv", "jstr"), ("val_right", "val_right", "jvec_i64")]
        elif op == "left_join":
            lines.append(f"let joined = bml.frame.left_join({v['left']}, {v['right']}, \"id\")?")
            lines.append("let columns = std.text.join(joined.columns(), \"|\")")
            lines.append("let id_col = joined.column(\"id\")?")
            lines.append("let ids = col_i64_vec(id_col)?")
            lines.append("let vr_col = joined.column(\"val_right\")?")
            lines.append("let val_right = col_f64_vec(vr_col)?")
            lines.append("let ex_col = joined.column(\"extra\")?")
            lines.append("let extra_valid = col_mask(ex_col)?")
            outputs += [("columns", "columns", "jstr"), ("ids", "ids", "jvec_i64"), ("val_right", "val_right", "jvec_f64"), ("extra_valid", "extra_valid", "jstr")]
        elif op == "groupby_agg":
            lines.append(f"let ds = bml.frame.groupby_agg({v['frame']}, \"k\", \"v\", bml.frame.Agg.Sum)?")
            lines.append(f"let dm = bml.frame.groupby_agg({v['frame']}, \"k\", \"v\", bml.frame.Agg.Mean)?")
            lines.append(f"let dc = bml.frame.groupby_agg({v['frame']}, \"k\", \"v\", bml.frame.Agg.Count)?")
            lines.append("let sk_col = ds.column(\"k\")?")
            lines.append("let sum_keys = col_str_join(sk_col, \"|\")?")
            lines.append("let sv_col = ds.column(\"v_sum\")?")
            lines.append("let sum_values = col_f64_vec(sv_col)?")
            lines.append("let mv_col = dm.column(\"v_mean\")?")
            lines.append("let mean_values = col_f64_vec(mv_col)?")
            lines.append("let cv_col = dc.column(\"v_count\")?")
            lines.append("let count_values = col_i64_vec(cv_col)?")
            lines.append("let mean_columns = std.text.join(dm.columns(), \"|\")")
            lines.append("let count_columns = std.text.join(dc.columns(), \"|\")")
            lines.append("let mv_col2 = dm.column(\"v_mean\")?")
            lines.append("let mean_valid = col_mask(mv_col2)?")
            outputs += [
                ("sum_keys", "sum_keys", "jstr"),
                ("sum_values", "sum_values", "jvec_f64"),
                ("mean_values", "mean_values", "jvec_f64"),
                ("count_values", "count_values", "jvec_i64"),
                ("mean_columns", "mean_columns", "jstr"),
                ("count_columns", "count_columns", "jstr"),
                ("mean_valid", "mean_valid", "jstr"),
            ]
        elif op == "describe_corr":
            lines.append(f"let d = bml.frame.describe({v['frame']})?")
            lines.append(f"let c = bml.frame.corr({v['frame']}, [\"x\", \"y\"])?")
            for key, colname, helper, typ in [
                ("count", "count", "jvec_i64", "i64"),
                ("mean", "mean", "jvec_f64", "f64"),
                ("std", "std", "jvec_f64", "f64"),
                ("min", "min", "jvec_f64", "f64"),
                ("q1", "q1", "jvec_f64", "f64"),
                ("median", "median", "jvec_f64", "f64"),
                ("q3", "q3", "jvec_f64", "f64"),
            ]:
                lines.append(f"let d_{key}_col = d.column(\"{colname}\")?")
                fn = "col_i64_vec" if typ == "i64" else "col_f64_vec"
                lines.append(f"let {key}_vec = {fn}(d_{key}_col)?")
                outputs.append((key, f"{key}_vec", helper))
            lines.append("let corr = c")
            outputs.append(("corr", "corr", "jarray"))
        elif op == "column_arithmetic":
            add_s = flit(float(opts["add_scalar"]), "f64")
            mul_s = flit(float(opts["mul_scalar"]), "f64")
            lines.append(f"let ca = {v['frame']}.column(\"a\")?")
            lines.append(f"let sa_col = bml.frame.col_add_scalar(ca, {add_s})?")
            lines.append(f"let sm_col = bml.frame.col_mul_scalar(ca, {mul_s})?")
            lines.append("let add_scalar = col_f64_vec(sa_col)?")
            lines.append("let mul_scalar = col_f64_vec(sm_col)?")
            lines.append("let scalar_valid = col_mask(sa_col)?")
            lines.append(f"let df1 = bml.frame.df_add_cols({v['frame']}, \"a\", \"b\")?")
            lines.append("let df2 = bml.frame.df_sub_cols(df1, \"a\", \"b\")?")
            lines.append("let df3 = bml.frame.df_mul_cols(df2, \"a\", \"b\")?")
            lines.append("let df4 = bml.frame.df_div_cols(df3, \"a\", \"b\")?")
            lines.append("let columns = std.text.join(df4.columns(), \"|\")")
            lines.append("let c_add = df4.column(\"a_plus_b\")?")
            lines.append("let c_sub = df4.column(\"a_minus_b\")?")
            lines.append("let c_mul = df4.column(\"a_mul_b\")?")
            lines.append("let c_div = df4.column(\"a_div_b\")?")
            lines.append("let col_add = col_f64_vec(c_add)?")
            lines.append("let col_sub = col_f64_vec(c_sub)?")
            lines.append("let col_mul = col_f64_vec(c_mul)?")
            lines.append("let col_div = col_f64_vec(c_div)?")
            lines.append("let pair_valid = col_mask(c_div)?")
            outputs += [
                ("columns", "columns", "jstr"),
                ("add_scalar", "add_scalar", "jvec_f64"),
                ("mul_scalar", "mul_scalar", "jvec_f64"),
                ("scalar_valid", "scalar_valid", "jstr"),
                ("col_add", "col_add", "jvec_f64"),
                ("col_sub", "col_sub", "jvec_f64"),
                ("col_mul", "col_mul", "jvec_f64"),
                ("col_div", "col_div", "jvec_f64"),
                ("pair_valid", "pair_valid", "jstr"),
            ]
        elif op == "rolling_windows":
            w = int(opts["window"])
            mp = int(opts["min_periods"])
            lines.append(f"let cv = {v['frame']}.column(\"v\")?")
            lines.append(f"let rs = bml.frame.rolling_sum(cv, {w}u64, {mp}u64)?")
            lines.append(f"let rm = bml.frame.rolling_mean(cv, {w}u64, {mp}u64)?")
            lines.append(f"let rsd = bml.frame.rolling_std(cv, {w}u64, {mp}u64)?")
            lines.append(f"let rmin = bml.frame.rolling_min(cv, {w}u64, {mp}u64)?")
            lines.append(f"let rmax = bml.frame.rolling_max(cv, {w}u64, {mp}u64)?")
            lines.append("let rolling_sum = col_f64_vec(rs)?")
            lines.append("let rolling_mean = col_f64_vec(rm)?")
            lines.append("let rolling_std = col_f64_vec(rsd)?")
            lines.append("let rolling_min = col_f64_vec(rmin)?")
            lines.append("let rolling_max = col_f64_vec(rmax)?")
            lines.append("let sum_valid = col_mask(rs)?")
            lines.append("let std_valid = col_mask(rsd)?")
            outputs += [
                ("rolling_sum", "rolling_sum", "jvec_f64"),
                ("rolling_mean", "rolling_mean", "jvec_f64"),
                ("rolling_std", "rolling_std", "jvec_f64"),
                ("rolling_min", "rolling_min", "jvec_f64"),
                ("rolling_max", "rolling_max", "jvec_f64"),
                ("sum_valid", "sum_valid", "jstr"),
                ("std_valid", "std_valid", "jstr"),
            ]
        elif op == "expanding_ewm":
            mp = int(opts["min_periods"])
            alpha = flit(float(opts["alpha"]), "f64")
            hl = flit(float(opts["halflife"]), "f64")
            lines.append(f"let cv = {v['frame']}.column(\"v\")?")
            lines.append(f"let es = bml.frame.expanding_sum(cv, {mp}u64)?")
            lines.append(f"let em = bml.frame.expanding_mean(cv, {mp}u64)?")
            lines.append(f"let esd = bml.frame.expanding_std(cv, {mp}u64)?")
            lines.append(f"let ew1 = bml.frame.ewm_mean(cv, {alpha}, .Adjusted, .Decay, 1u64)?")
            lines.append(f"let ew2 = bml.frame.ewm_mean(cv, {alpha}, .Recursive, .Skip, {mp}u64)?")
            lines.append(f"let ewh = bml.frame.ewm_mean_halflife(cv, {hl}, .Adjusted, .Decay, 1u64)?")
            lines.append("let expanding_sum = col_f64_vec(es)?")
            lines.append("let expanding_mean = col_f64_vec(em)?")
            lines.append("let expanding_std = col_f64_vec(esd)?")
            lines.append("let expanding_valid = col_mask(es)?")
            lines.append("let ewm_adj = col_f64_vec(ew1)?")
            lines.append("let ewm_adj_valid = col_mask(ew1)?")
            lines.append("let ewm_unadj_ign = col_f64_vec(ew2)?")
            lines.append("let ewm_unadj_ign_valid = col_mask(ew2)?")
            lines.append("let ewm_halflife = col_f64_vec(ewh)?")
            outputs += [
                ("expanding_sum", "expanding_sum", "jvec_f64"),
                ("expanding_mean", "expanding_mean", "jvec_f64"),
                ("expanding_std", "expanding_std", "jvec_f64"),
                ("expanding_valid", "expanding_valid", "jstr"),
                ("ewm_adj", "ewm_adj", "jvec_f64"),
                ("ewm_adj_valid", "ewm_adj_valid", "jstr"),
                ("ewm_unadj_ign", "ewm_unadj_ign", "jvec_f64"),
                ("ewm_unadj_ign_valid", "ewm_unadj_ign_valid", "jstr"),
                ("ewm_halflife", "ewm_halflife", "jvec_f64"),
            ]
        elif op == "pivot_table":
            idx_nm = json.dumps(str(opts["index"]))
            col_nm = json.dumps(str(opts["columns"]))
            val_nm = json.dumps(str(opts["values"]))
            lines.append(f"let ps = bml.frame.pivot_table({v['frame']}, {idx_nm}, {col_nm}, {val_nm}, bml.frame.Agg.Sum)?")
            lines.append(f"let pm = bml.frame.pivot_table({v['frame']}, {idx_nm}, {col_nm}, {val_nm}, bml.frame.Agg.Mean)?")
            lines.append("let columns = std.text.join(ps.columns(), \"|\")")
            lines.append(f"let reg_col = ps.column({idx_nm})?")
            lines.append("let regions = col_str_join(reg_col, \"|\")?")
            lines.append("let sq1_col = ps.column(\"Q1\")?")
            lines.append("let sq2_col = ps.column(\"Q2\")?")
            lines.append("let mq1_col = pm.column(\"Q1\")?")
            lines.append("let mq2_col = pm.column(\"Q2\")?")
            lines.append("let sum_q1 = col_f64_vec(sq1_col)?")
            lines.append("let sum_q2 = col_f64_vec(sq2_col)?")
            lines.append("let sum_q2_valid = col_mask(sq2_col)?")
            lines.append("let mean_q1 = col_f64_vec(mq1_col)?")
            lines.append("let mean_q2 = col_f64_vec(mq2_col)?")
            lines.append("let mean_q2_valid = col_mask(mq2_col)?")
            outputs += [
                ("columns", "columns", "jstr"),
                ("regions", "regions", "jstr"),
                ("sum_q1", "sum_q1", "jvec_f64"),
                ("sum_q2", "sum_q2", "jvec_f64"),
                ("sum_q2_valid", "sum_q2_valid", "jstr"),
                ("mean_q1", "mean_q1", "jvec_f64"),
                ("mean_q2", "mean_q2", "jvec_f64"),
                ("mean_q2_valid", "mean_q2_valid", "jstr"),
            ]
        elif op == "melt":
            id_lit = ", ".join(json.dumps(str(x)) for x in opts["id_vars"])
            val_lit = ", ".join(json.dumps(str(x)) for x in opts["value_vars"])
            vnm = json.dumps(str(opts["var_name"]))
            valnm = json.dumps(str(opts["value_name"]))
            lines.append(f"let m = bml.frame.melt({v['frame']}, [{id_lit}], [{val_lit}], {vnm}, {valnm})?")
            lines.append("let columns = std.text.join(m.columns(), \"|\")")
            lines.append("let ids = col_i64_vec(m.column(\"id\")?)?")
            lines.append("let tags = col_str_join(m.column(\"tag\")?, \"|\")?")
            lines.append(f"let quarters = col_str_join(m.column({vnm})?, \"|\")?")
            lines.append(f"let amt_col = m.column({valnm})?")
            lines.append("let amounts = col_f64_vec(amt_col)?")
            lines.append("let amounts_valid = col_mask(amt_col)?")
            outputs += [
                ("columns", "columns", "jstr"),
                ("ids", "ids", "jvec_i64"),
                ("tags", "tags", "jstr"),
                ("quarters", "quarters", "jstr"),
                ("amounts", "amounts", "jvec_f64"),
                ("amounts_valid", "amounts_valid", "jstr"),
            ]
        elif op == "get_dummies":
            lines.append(f"let df_full = bml.frame.get_dummies({v['frame']}, [\"color\", \"tier\"], \"_\", false)?")
            lines.append(f"let df_drop = bml.frame.get_dummies({v['frame']}, [\"color\"], \"_\", true)?")
            lines.append("let full_columns = std.text.join(df_full.columns(), \"|\")")
            lines.append("let full_csv = bml.frame.to_csv(df_full)")
            lines.append("let drop_first_columns = std.text.join(df_drop.columns(), \"|\")")
            lines.append("let color_red = col_i64_vec(df_drop.column(\"color_red\")?)?")
            outputs += [
                ("full_columns", "full_columns", "jstr"),
                ("full_csv", "full_csv", "jstr"),
                ("drop_first_columns", "drop_first_columns", "jstr"),
                ("color_red", "color_red", "jvec_i64"),
            ]
        elif op == "strings_categorical_dates":
            pat = json.dumps(str(opts["pattern"]))
            lines.append(f"let ct = {v['frame']}.column(\"text\")?")
            lines.append("let cl = bml.frame.str_lower(ct)?")
            lines.append("let cu = bml.frame.str_upper(ct)?")
            lines.append(f"let cc = bml.frame.str_contains(ct, {pat})?")
            lines.append("let clen = bml.frame.str_len(ct)?")
            lines.append("let lower = col_str_join(cl, \"|\")?")
            lines.append("let upper = col_str_join(cu, \"|\")?")
            lines.append("let contains = col_bool_join(cc, \"|\")?")
            lines.append("let lengths = col_i64_vec(clen)?")
            lines.append("let text_valid = col_mask(ct)?")
            lines.append(f"let ccodes = bml.frame.categorical_codes({v['frame']}.column(\"cat\")?)?")
            lines.append("let cat_codes = col_i64_vec(ccodes)?")
            lines.append(f"let df_dt = bml.frame.parse_iso_date({v['frame']}, \"dt\")?")
            lines.append("let yc = df_dt.column(\"dt_year\")?")
            lines.append("let mc = df_dt.column(\"dt_month\")?")
            lines.append("let dc = df_dt.column(\"dt_day\")?")
            lines.append("let dt_year = col_i64_vec(yc)?")
            lines.append("let dt_month = col_i64_vec(mc)?")
            lines.append("let dt_day = col_i64_vec(dc)?")
            lines.append("let dt_valid = col_mask(yc)?")
            outputs += [
                ("lower", "lower", "jstr"),
                ("upper", "upper", "jstr"),
                ("contains", "contains", "jstr"),
                ("lengths", "lengths", "jvec_i64"),
                ("text_valid", "text_valid", "jstr"),
                ("cat_codes", "cat_codes", "jvec_i64"),
                ("dt_year", "dt_year", "jvec_i64"),
                ("dt_month", "dt_month", "jvec_i64"),
                ("dt_day", "dt_day", "jvec_i64"),
                ("dt_valid", "dt_valid", "jstr"),
            ]
        elif op == "tsv_and_codec":
            lines.append(f"let df0 = bml.frame.DataFrame.from_tsv({v['tsv']})?")
            lines.append("let sealed = df0.to_bytes()")
            lines.append("let df = bml.frame.DataFrame.from_bytes(sealed)?")
            lines.append("let schema = df.schema_string()")
            lines.append("let tsv = bml.frame.to_tsv(df)")
            lines.append("let vc = df.column(\"val\")?")
            lines.append("let val_valid = col_mask(vc)?")
            lines.append("let val_filled = col_f64_vec(vc)?")
            outputs += [
                ("schema", "schema", "jstr"),
                ("tsv", "tsv", "jstr"),
                ("val_valid", "val_valid", "jstr"),
                ("val_filled", "val_filled", "jvec_f64"),
            ]
        elif op == "parquet_roundtrip_and_nulls":
            lines.append(f"let pq_in = hex_to_bytes({v['parquet_hex']})?")
            lines.append("let df0 = bml.frame.DataFrame.from_parquet(pq_in.view_of())?")
            lines.append("let proj = bml.frame.DataFrame.from_parquet_columns(pq_in.view_of(), [\"tag\", \"x\"])?")
            lines.append("let pq_out = bml.frame.DataFrame.to_parquet(df0, true)?")
            lines.append("let df = bml.frame.DataFrame.from_parquet(pq_out.view_of())?")
            lines.append("let cols_str = std.text.join(df.columns(), \"|\")")
            lines.append("let proj_str = std.text.join(proj.columns(), \"|\")")
            lines.append("let c_id = df.column(\"id\")?")
            lines.append("let c_x = df.column(\"x\")?")
            lines.append("let c_xf32 = df.column(\"xf32\")?")
            lines.append("let c_flag = df.column(\"flag\")?")
            lines.append("let c_tag = df.column(\"tag\")?")
            lines.append("let id_mask = col_mask(c_id)?")
            lines.append("let x_mask = col_mask(c_x)?")
            lines.append("let xf32_mask = col_mask(c_xf32)?")
            lines.append("let flag_mask = col_mask(c_flag)?")
            lines.append("let tag_mask = col_mask(c_tag)?")
            lines.append("let id_zeroed = col_i64_vec(c_id)?")
            lines.append("let x_zeroed = col_f64_vec(c_x)?")
            lines.append("let xf32_zeroed = col_f64_vec(c_xf32)?")
            lines.append("let flags = col_bool_join(c_flag, \"|\")?")
            lines.append("let tags = col_str_join(c_tag, \"|\")?")
            outputs += [
                ("nrows", "df.len()", "ju64"),
                ("ncols", "df.ncols()", "ju64"),
                ("columns", "cols_str", "jstr"),
                ("proj_columns", "proj_str", "jstr"),
                ("id_mask", "id_mask", "jstr"),
                ("x_mask", "x_mask", "jstr"),
                ("xf32_mask", "xf32_mask", "jstr"),
                ("flag_mask", "flag_mask", "jstr"),
                ("tag_mask", "tag_mask", "jstr"),
                ("id_zeroed", "id_zeroed", "jvec_i64"),
                ("x_zeroed", "x_zeroed", "jvec_f64"),
                ("xf32_zeroed", "xf32_zeroed", "jvec_f64"),
                ("flags", "flags", "jstr"),
                ("tags", "tags", "jstr"),
            ]
        elif op == "parquet_allow_missing_nan":
            lines.append(f"let pq_in = hex_to_bytes({v['parquet_hex']})?")
            lines.append("let df = bml.frame.DataFrame.from_parquet(pq_in.view_of())?")
            lines.append("let mat = bml.frame.DataFrame.to_array_allow_missing(df, [\"id\", \"x\", \"xf32\"])?")
            outputs.append(("mat", "mat", "jarray"))
        elif op == "error_parquet_corrupt":
            lines.append(f"let pq_bad = hex_to_bytes({v['parquet_hex']})?")
            lines.append("let _ = bml.frame.DataFrame.from_parquet(pq_bad.view_of())?")
        elif op == "bsqlite_sql_queries":
            q1_lit = json.dumps(str(opts["q1"]))
            q2_lit = json.dumps(str(opts["q2"]))
            q3_lit = json.dumps(str(opts["q3"]))
            lines.append(f"let df1 = bml.sql.query_dataframe_sql({v['left']}, \"orders\", {q1_lit})?")
            lines.append(f"let df2 = bml.sql.query_dataframes_sql([(\"orders\", {v['left']}.clone()), (\"customers\", {v['right']}.clone())], {q2_lit})?")
            lines.append(f"let df3 = bml.sql.query_dataframe_sql({v['left']}, \"orders\", {q3_lit})?")
            lines.append("let q1_regions = col_str_join(df1.column(\"region\")?, \"|\")?")
            lines.append("let q1_counts = col_i64_vec(df1.column(\"cnt\")?)?")
            lines.append("let q1_totals = col_f64_vec(df1.column(\"total_amt\")?)?")
            lines.append("let q2_order_ids = col_i64_vec(df2.column(\"order_id\")?)?")
            lines.append("let c_tier = df2.column(\"tier\")?")
            lines.append("let c_amt = df2.column(\"amount\")?")
            lines.append("let q2_tiers = col_str_join(c_tier, \"|\")?")
            lines.append("let q2_tier_valid = col_mask(c_tier)?")
            lines.append("let q2_amount_valid = col_mask(c_amt)?")
            lines.append("let q3_order_ids = col_i64_vec(df3.column(\"order_id\")?)?")
            lines.append("let q3_rn = col_i64_vec(df3.column(\"rn\")?)?")
            lines.append("let q3_reg_sum = col_f64_vec(df3.column(\"reg_sum\")?)?")
            outputs += [
                ("q1_regions", "q1_regions", "jstr"),
                ("q1_counts", "q1_counts", "jvec_i64"),
                ("q1_totals", "q1_totals", "jvec_f64"),
                ("q2_order_ids", "q2_order_ids", "jvec_i64"),
                ("q2_tiers", "q2_tiers", "jstr"),
                ("q2_tier_valid", "q2_tier_valid", "jstr"),
                ("q2_amount_valid", "q2_amount_valid", "jstr"),
                ("q3_order_ids", "q3_order_ids", "jvec_i64"),
                ("q3_rn", "q3_rn", "jvec_i64"),
                ("q3_reg_sum", "q3_reg_sum", "jvec_f64"),
            ]
        else:
            raise ValueError(f"unsupported frame operation {op}")
    else:
        if module == "vision":
            if op == "resize_nearest":
                uh, uw = int(opts["up_h"]), int(opts["up_w"])
                dh, dw = int(opts["down_h"]), int(opts["down_w"])
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append(f"let upsampled = bml.vision.resize_nearest(img, {uh}u64, {uw}u64)?")
                lines.append(f"let downsampled = bml.vision.resize_nearest(img, {dh}u64, {dw}u64)?")
                outputs += [
                    ("upsampled", "upsampled", "jimage"),
                    ("downsampled", "downsampled", "jimage"),
                ]
            elif op == "resize_bilinear":
                uh, uw = int(opts["up_h"]), int(opts["up_w"])
                dh, dw = int(opts["down_h"]), int(opts["down_w"])
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append(f"let upsampled = bml.vision.resize_bilinear(img, {uh}u64, {uw}u64)?")
                lines.append(f"let downsampled = bml.vision.resize_bilinear(img, {dh}u64, {dw}u64)?")
                outputs += [
                    ("upsampled", "upsampled", "jimage"),
                    ("downsampled", "downsampled", "jimage"),
                ]
            elif op == "crop_center_pad":
                ct, cl = int(opts["crop_top"]), int(opts["crop_left"])
                ch, cw = int(opts["crop_h"]), int(opts["crop_w"])
                cih, ciw = int(opts["cc_inner_h"]), int(opts["cc_inner_w"])
                cph, cpw = int(opts["cc_pad_h"]), int(opts["cc_pad_w"])
                pt, pb = int(opts["pad_top"]), int(opts["pad_bottom"])
                pl, pr = int(opts["pad_left"]), int(opts["pad_right"])
                pf = flit(float(opts["pad_fill"]), "f64")
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append(f"let cropped = bml.vision.crop(img, {ct}u64, {cl}u64, {ch}u64, {cw}u64)?")
                lines.append(f"let center_inner = bml.vision.center_crop(img, {cih}u64, {ciw}u64)?")
                lines.append(f"let center_padded = bml.vision.center_crop(img, {cph}u64, {cpw}u64)?")
                lines.append(f"let padded = bml.vision.pad_constant(img, {pt}u64, {pb}u64, {pl}u64, {pr}u64, {pf})?")
                outputs += [
                    ("cropped", "cropped", "jimage"),
                    ("center_inner", "center_inner", "jimage"),
                    ("center_padded", "center_padded", "jimage"),
                    ("padded", "padded", "jimage"),
                ]
            elif op == "normalize_flips":
                m_lit = ", ".join(flit(float(x), "f64") for x in opts["mean"])
                s_lit = ", ".join(flit(float(x), "f64") for x in opts["std"])
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append(f"let normalized = bml.vision.normalize(img, [{m_lit}], [{s_lit}])?")
                lines.append("let hflipped = bml.vision.horizontal_flip(img)?")
                lines.append("let vflipped = bml.vision.vertical_flip(img)?")
                outputs += [
                    ("normalized", "normalized", "jimage"),
                    ("hflipped", "hflipped", "jimage"),
                    ("vflipped", "vflipped", "jimage"),
                ]
            elif op == "to_grayscale":
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append("let gray_1ch = bml.vision.to_grayscale(img)?")
                lines.append("let gray_3ch = bml.vision.to_grayscale_channels(img, 3u64)?")
                outputs += [
                    ("gray_1ch", "gray_1ch", "jimage"),
                    ("gray_3ch", "gray_3ch", "jimage"),
                ]
            elif op == "color_jitter_factors":
                bo = flit(float(opts["bright_only"]), "f64")
                co = flit(float(opts["contrast_only"]), "f64")
                so = flit(float(opts["sat_only"]), "f64")
                jb = flit(float(opts["jitter_b"]), "f64")
                jc = flit(float(opts["jitter_c"]), "f64")
                js = flit(float(opts["jitter_s"]), "f64")
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append(f"let bright = bml.vision.adjust_brightness(img, {bo})?")
                lines.append(f"let contrast = bml.vision.adjust_contrast(img, {co})?")
                lines.append(f"let saturation = bml.vision.adjust_saturation(img, {so})?")
                lines.append(f"let jittered = bml.vision.color_jitter_factors(img, {jb}, {jc}, {js})?")
                outputs += [
                    ("bright", "bright", "jimage"),
                    ("contrast", "contrast", "jimage"),
                    ("saturation", "saturation", "jimage"),
                    ("jittered", "jittered", "jimage"),
                ]
            elif op == "box_iou":
                lines.extend(boxes_lines(inputs["boxes1"], "b1"))
                lines.extend(boxes_lines(inputs["boxes2"], "b2"))
                lines.append("let iou = bml.vision.box_iou(b1, b2)?")
                outputs.append(("iou", "iou", "jarray"))
            elif op == "nms":
                lines.extend(boxes_lines(inputs["boxes"], "bxs"))
                sc_lit = ", ".join(flit(float(x), "f64") for x in inputs["scores"]["data"])
                th = flit(float(opts["thr_hi"]), "f64")
                tl = flit(float(opts["thr_lo"]), "f64")
                lines.append(f"let keep_0p5 = bml.vision.nms(bxs, [{sc_lit}], {th})?")
                lines.append(f"let keep_0p3 = bml.vision.nms(bxs, [{sc_lit}], {tl})?")
                outputs += [
                    ("keep_0p5", "keep_0p5", "jvec_u64"),
                    ("keep_0p3", "keep_0p3", "jvec_u64"),
                ]
            elif op == "small_convnet_fwd_bwd":
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
                lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
                lines.append("let net = bml.vision.SmallConvNet.new(mut s, 1u64, 1u64, 6u64, 6u64, 2u64, 3u64, 1u64, 0u64, 2u64, 3u64)?")
                lines.append("let pids = bml.vision.SmallConvNet.parameters(net)")
                for idx, key in enumerate(["conv_w", "conv_b", "head_w", "head_b"]):
                    lines.append(set_torch_param_line(f"pids[{idx}]", inputs[key]))
                lines.append("let logits_id = bml.vision.SmallConvNet.forward(net, mut s, x_id)?")
                lines.append("let loss_id = bml.torch.mse(mut s, logits_id, t_id)?")
                lines.append("bml.torch.Session.backward(mut s, loss_id)?")
                lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
                lines.append("let preds = bml.vision.SmallConvNet.predict_classes(net, mut s, x_id)?")
                outputs += [
                    ("logits", "jtensor_nd(s, logits_id)", "jraw"),
                    ("preds", "preds", "jvec_u64"),
                    ("loss", "loss", "jf64"),
                    ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                    ("grad_conv_w", "jgrad_nd(s, pids[0])", "jraw"),
                    ("grad_head_w", "jgrad_nd(s, pids[2])", "jraw"),
                ]
            elif op == "resnet_backbone_fwd_bwd":
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
                lines.append(f"let xe_id = {torch_nd_push(inputs['X_eval'], False)}")
                lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
                lines.append(
                    "let cfg = bml.vision.ResNetConfig { in_channels: 2u64, stem_channels: 2u64, stem_kernel: 3u64, stem_stride: 1u64, stem_padding: 1u64, use_stem_maxpool: false, stage_channels: [3u64], stage_blocks: [1u64], stage_strides: [2u64], num_classes: 3u64 }"
                )
                lines.append("let net = bml.vision.ResNet.new(mut s, 1u64, cfg)?")
                lines.append("let pids = bml.vision.ResNet.parameters(net)")
                rn_keys = [
                    "stem_w", "sbn_g", "sbn_b",
                    "c1_w", "bn1_g", "bn1_b",
                    "c2_w", "bn2_g", "bn2_b",
                    "ds_w", "dsbn_g", "dsbn_b",
                    "head_w", "head_b",
                ]
                for idx, key in enumerate(rn_keys):
                    lines.append(set_torch_param_line(f"pids[{idx}]", inputs[key]))
                lines.append("let logits_tr_id = bml.vision.ResNet.forward_train(mut net, mut s, x_id)?")
                lines.append("let loss_id = bml.torch.mse(mut s, logits_tr_id, t_id)?")
                lines.append("bml.torch.Session.backward(mut s, loss_id)?")
                lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
                lines.append("let logits_ev_id = bml.vision.ResNet.forward_infer(net, mut s, xe_id)?")
                outputs += [
                    ("logits_train", "jtensor_nd(s, logits_tr_id)", "jraw"),
                    ("logits_eval", "jtensor_nd(s, logits_ev_id)", "jraw"),
                    ("loss", "loss", "jf64"),
                    ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                    ("grad_head_w", "jgrad_nd(s, pids[12])", "jraw"),
                ]
            elif op == "vit_fwd_bwd":
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
                lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
                lines.append(
                    "let cfg = bml.vision.ViTConfig { in_channels: 2u64, image_height: 4u64, image_width: 4u64, patch_size: 2u64, embed_dim: 4u64, depth: 1u64, num_heads: 2u64, mlp_dim: 6u64, num_classes: 3u64 }"
                )
                lines.append("let vit = bml.vision.Transformer.new(mut s, 1u64, cfg)?")
                lines.append("let pids = bml.vision.Transformer.parameters(vit)")
                vt_keys = [
                    "pw", "pb", "cls", "pos",
                    "qw", "qb", "kw", "kb", "vw", "vb", "ow", "ob",
                    "ln1g", "ln1b", "f1w", "f1b", "f2w", "f2b", "ln2g", "ln2b",
                    "ng", "nb", "hw", "hb",
                ]
                for idx, key in enumerate(vt_keys):
                    lines.append(set_torch_param_line(f"pids[{idx}]", inputs[key]))
                lines.append("let logits_id = bml.vision.Transformer.forward(vit, mut s, x_id)?")
                lines.append("let loss_id = bml.torch.mse(mut s, logits_id, t_id)?")
                lines.append("bml.torch.Session.backward(mut s, loss_id)?")
                lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
                outputs += [
                    ("logits", "jtensor_nd(s, logits_id)", "jraw"),
                    ("loss", "loss", "jf64"),
                    ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                    ("grad_cls", "jgrad_nd(s, pids[2])", "jraw"),
                    ("grad_hw", "jgrad_nd(s, pids[22])", "jraw"),
                ]
            elif op == "error_crop_oob":
                tp = int(opts["top"])
                lf = int(opts["left"])
                ch = int(opts["crop_h"])
                cw = int(opts["crop_w"])
                lines.append(f"let img = {image_expr(inputs['img'])}")
                lines.append(f"let _ = bml.vision.crop(img, {tp}u64, {lf}u64, {ch}u64, {cw}u64)?")
            elif op == "avi_raw_rgb24_roundtrip":
                fps_n = int(opts["fps_num"])
                fps_d = int(opts["fps_den"])
                lines.append(f"let f0 = {image_expr(inputs['frame0'])}")
                lines.append(f"let f1 = {image_expr(inputs['frame1'])}")
                lines.append(f"let f2 = {image_expr(inputs['frame2'])}")
                lines.append(f"let clip = bml.vision.VideoClip.new([f0, f1, f2], {fps_n}u64, {fps_d}u64)?")
                lines.append("let blob = bml.vision.encode_avi(clip, bml.vision.AviVideoCodec.RawRgb24, .None)?")
                lines.append("let dec = bml.vision.decode_avi_video(blob.view_of())?")
                lines.append("let out0 = dec.frame(0u64)?")
                lines.append("let out1 = dec.frame(1u64)?")
                lines.append("let out2 = dec.frame(2u64)?")
                lines.append(
                    "let header_ok: u64 = if blob.len() >= 12u64 && blob[0] == 'R' && blob[1] == 'I' && blob[2] == 'F' && blob[3] == 'F' && blob[8] == 'A' && blob[9] == 'V' && blob[10] == 'I' && blob[11] == ' ' { 1u64 } else { 0u64 }"
                )
                outputs += [
                    ("num_frames", "dec.num_frames()", "ju64"),
                    ("fps_num", "dec.fps_num", "ju64"),
                    ("fps_den", "dec.fps_den", "ju64"),
                    ("frame0", "out0", "jimage"),
                    ("frame1", "out1", "jimage"),
                    ("frame2", "out2", "jimage"),
                    ("header_ok", "header_ok", "ju64"),
                ]
            elif op == "avi_multistream_pcm16_audio":
                avi_hx = str(inputs["avi_hex"])
                lines.append(f'let raw = hex_to_bytes("{avi_hx}")?')
                lines.append("let stream = bml.vision.decode_avi(raw.view_of())?")
                lines.append("let out0 = stream.video.frame(0u64)?")
                lines.append("let out1 = stream.video.frame(1u64)?")
                lines.append("let (audio_sr, audio_ch, audio_arr) = match stream.audio {")
                lines.append("    .Some(tr) => (tr.sample_rate, tr.channels, bml.array.Array.from_vec_f64(tr.channels, tr.num_frames(), tr.samples)?),")
                lines.append("    .None => fail bml.core.Error.InvalidFormat,")
                lines.append("}")
                outputs += [
                    ("num_frames", "stream.video.num_frames()", "ju64"),
                    ("fps_num", "stream.video.fps_num", "ju64"),
                    ("fps_den", "stream.video.fps_den", "ju64"),
                    ("frame0", "out0", "jimage"),
                    ("frame1", "out1", "jimage"),
                    ("audio_sample_rate", "audio_sr", "ju64"),
                    ("audio_channels", "audio_ch", "ju64"),
                    ("audio_samples", "audio_arr", "jarray"),
                ]
            elif op == "error_avi_corrupt_riff":
                avi_hx = str(inputs["avi_hex"])
                lines.append(f'let raw = hex_to_bytes("{avi_hx}")?')
                lines.append("let _ = bml.vision.decode_avi(raw.view_of())?")
            else:
                raise ValueError(f"unsupported vision operation {op}")
        elif module == "audio":
            if op == "stft_istft":
                n_fft = int(opts["n_fft"])
                hop = int(opts["hop_length"])
                win = int(opts["win_length"])
                ln = int(opts["length"])
                lines.append(f"let sig = {v['signal']}.to_f64_vec()")
                lines.append(f"let (re_center, im_center) = bml.audio.stft(sig, {n_fft}u64, {hop}u64, {win}u64, true)?")
                lines.append(f"let (re_nocenter, im_nocenter) = bml.audio.stft(sig, {n_fft}u64, {hop}u64, {win}u64, false)?")
                lines.append(f"let istft_roundtrip = bml.audio.istft(re_center, im_center, {n_fft}u64, {hop}u64, {win}u64, true, .Some({ln}u64))?")
                outputs += [
                    ("re_center", "re_center", "jarray"),
                    ("im_center", "im_center", "jarray"),
                    ("re_nocenter", "re_nocenter", "jarray"),
                    ("im_nocenter", "im_nocenter", "jarray"),
                    ("istft_roundtrip", "istft_roundtrip", "jvec_f64"),
                ]
            elif op == "spectrogram":
                n_fft = int(opts["n_fft"])
                hop = int(opts["hop_length"])
                win = int(opts["win_length"])
                lines.append(f"let sig = {v['signal']}.to_f64_vec()")
                lines.append(f"let power_center = bml.audio.spectrogram(sig, {n_fft}u64, {hop}u64, {win}u64, true, 2.0f64)?")
                lines.append(f"let mag_nocenter = bml.audio.spectrogram(sig, {n_fft}u64, {hop}u64, {win}u64, false, 1.0f64)?")
                outputs += [
                    ("power_center", "power_center", "jarray"),
                    ("mag_nocenter", "mag_nocenter", "jarray"),
                ]
            elif op == "mel_filterbank":
                fmin = flit(float(opts["f_min"]), "f64")
                fmax = flit(float(opts["f_max"]), "f64")
                nm = int(opts["n_mels"])
                nf = int(opts["n_fft"])
                sr = int(opts["sample_rate"])
                lines.append(f"let fb_htk = bml.audio.mel_filterbank({fmin}, {fmax}, {nm}u64, {nf}u64, {sr}u64)?")
                lines.append(f"let fb_slaney = bml.audio.mel_filterbank_ex({fmin}, {fmax}, {nm}u64, {nf}u64, {sr}u64, .Slaney, true)?")
                outputs += [
                    ("fb_htk", "fb_htk", "jarray"),
                    ("fb_slaney", "fb_slaney", "jarray"),
                ]
            elif op == "mel_spectrogram":
                sr = int(opts["sample_rate"])
                nf = int(opts["n_fft"])
                hop = int(opts["hop_length"])
                win = int(opts["win_length"])
                nm = int(opts["n_mels"])
                fmin = flit(float(opts["f_min"]), "f64")
                fmax = flit(float(opts["f_max"]), "f64")
                pw = flit(float(opts["power"]), "f64")
                ctr = "true" if opts["center"] else "false"
                lines.append(f"let sig = {v['signal']}.to_f64_vec()")
                lines.append(f"let mel_spec = bml.audio.mel_spectrogram(sig, {sr}u64, {nf}u64, {hop}u64, {win}u64, {nm}u64, {fmin}, {fmax}, {pw}, {ctr})?")
                outputs.append(("mel_spec", "mel_spec", "jarray"))
            elif op == "amplitude_to_db":
                pt = flit(float(opts["power_top_db"]), "f64")
                mt = flit(float(opts["mag_top_db"]), "f64")
                lines.append(f"let power_db_top40 = bml.audio.amplitude_to_db({v['spec']}, true, .Some({pt}))?")
                lines.append(f"let power_db_unclamped = bml.audio.amplitude_to_db({v['spec']}, true, .None)?")
                lines.append(f"let mag_db_top60 = bml.audio.amplitude_to_db({v['spec']}, false, .Some({mt}))?")
                outputs += [
                    ("power_db_top40", "power_db_top40", "jarray"),
                    ("power_db_unclamped", "power_db_unclamped", "jarray"),
                    ("mag_db_top60", "mag_db_top60", "jarray"),
                ]
            elif op == "mfcc":
                sr = int(opts["sample_rate"])
                nmfcc = int(opts["n_mfcc"])
                nf = int(opts["n_fft"])
                hop = int(opts["hop_length"])
                win = int(opts["win_length"])
                nm = int(opts["n_mels"])
                fmin = flit(float(opts["f_min"]), "f64")
                fmax = flit(float(opts["f_max"]), "f64")
                tdb = flit(float(opts["top_db"]), "f64")
                ctr = "true" if opts["center"] else "false"
                lines.append(f"let sig = {v['signal']}.to_f64_vec()")
                lines.append(f"let dct = bml.audio.dct_matrix({nmfcc}u64, {nm}u64)?")
                lines.append(f"let mfcc = bml.audio.mfcc(sig, {sr}u64, {nmfcc}u64, {nf}u64, {hop}u64, {win}u64, {nm}u64, {fmin}, {fmax}, .Some({tdb}), {ctr})?")
                outputs += [
                    ("dct", "dct", "jarray"),
                    ("mfcc", "mfcc", "jarray"),
                ]
            elif op == "resample":
                osr = int(opts["orig_sr"])
                dsr = int(opts["down_sr"])
                usr = int(opts["up_sr"])
                lines.append(f"let wf = {waveform_expr(inputs['waveform'], osr)}")
                lines.append(f"let down_8k = bml.audio.resample(wf, {dsr}u64)?.to_array()?")
                lines.append(f"let up_16k = bml.audio.resample(wf, {usr}u64)?.to_array()?")
                outputs += [
                    ("down_8k", "down_8k", "jarray"),
                    ("up_16k", "up_16k", "jarray"),
                ]
            elif op == "conformer_encoder_fwd_bwd":
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
                lines.append(f"let t_id = {torch_nd_push(inputs['target'], False)}")
                lines.append("let enc = bml.audio.ConformerEncoder.new(mut s, 1u64, 3u64, 4u64, 2u64, 6u64, 3u64, 1u64)?")
                lines.append("let pids = bml.audio.ConformerEncoder.parameters(enc)")
                cf_keys = [
                    "in_w", "in_b",
                    "f1ng", "f1nb", "f1w1", "f1b1", "f1w2", "f1b2",
                    "mhng", "mhnb", "cqw", "cqb", "ckw", "ckb", "cvw", "cvb", "cow", "cob",
                    "cpng", "cpnb", "pw1w", "pw1b", "dww", "dwb", "ccng", "ccnb", "pw2w", "pw2b",
                    "f2ng", "f2nb", "f2w1", "f2b1", "f2w2", "f2b2",
                    "bng", "bnb", "eng", "enb",
                ]
                for idx, key in enumerate(cf_keys):
                    lines.append(set_torch_param_line(f"pids[{idx}]", inputs[key]))
                lines.append("let out_id = bml.audio.ConformerEncoder.forward(enc, mut s, x_id, bml.torch.AttentionMask.Unmasked)?")
                lines.append("let loss_id = bml.torch.mse(mut s, out_id, t_id)?")
                lines.append("bml.torch.Session.backward(mut s, loss_id)?")
                lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
                outputs += [
                    ("out", "jtensor_nd(s, out_id)", "jraw"),
                    ("loss", "loss", "jf64"),
                    ("grad_X", "jgrad_nd(s, x_id)", "jraw"),
                    ("grad_in_w", "jgrad_nd(s, pids[0])", "jraw"),
                    ("grad_dww", "jgrad_nd(s, pids[22])", "jraw"),
                ]
            elif op == "ctc_loss_and_decode":
                b_sz, t_sz, v_sz = [int(d) for d in inputs["log_probs"]["shape"]]
                lp_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["log_probs"]["data"]))
                in_lens = ", ".join(f"{int(x)}u64" for x in opts["input_lengths"])
                tgts = "[" + ", ".join("[" + ", ".join(f"{int(t)}u64" for t in row) + "]" for row in opts["targets"]) + "]"
                blk = int(opts["blank"])
                lines.append(f"let lp_vals: Vec<f64> = [{lp_flat}]")
                lines.append(
                    f"let out_unred = bml.audio.ctc_loss(lp_vals.view_of(), {b_sz}u64, {t_sz}u64, {v_sz}u64, [{in_lens}], {tgts}, {blk}u64, bml.audio.CtcReduction.Unreduced)?"
                )
                lines.append(
                    f"let out_sum = bml.audio.ctc_loss(lp_vals.view_of(), {b_sz}u64, {t_sz}u64, {v_sz}u64, [{in_lens}], {tgts}, {blk}u64, bml.audio.CtcReduction.Sum)?"
                )
                lines.append(
                    f"let out_mean = bml.audio.ctc_loss(lp_vals.view_of(), {b_sz}u64, {t_sz}u64, {v_sz}u64, [{in_lens}], {tgts}, {blk}u64, bml.audio.CtcReduction.Mean)?"
                )
                lines.append(
                    f"let decoded = bml.audio.ctc_greedy_decode_batch(lp_vals.view_of(), {b_sz}u64, {t_sz}u64, {v_sz}u64, [{in_lens}], {blk}u64)?"
                )
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let logits_id = {torch_nd_push(inputs['raw_logits'], False)}")
                lines.append(
                    f"let ctc_id = bml.audio.ctc_loss_logits(mut s, logits_id, [{in_lens}], {tgts}, {blk}u64, bml.audio.CtcReduction.Sum)?"
                )
                lines.append("bml.torch.Session.backward(mut s, ctc_id)?")
                lines.append("let per_sample = bml.array.Vector.from_f64(out_unred.per_sample_losses.clone())")
                outputs += [
                    ("per_sample", "per_sample", "jvec_f64"),
                    ("unreduced_loss", "out_unred.loss", "jf64"),
                    ("sum_loss", "out_sum.loss", "jf64"),
                    ("mean_loss", "out_mean.loss", "jf64"),
                    ("grad_logits", "jgrad_nd(s, logits_id)", "jraw"),
                    ("decoded_0", "decoded[0].clone()", "jvec_u64"),
                    ("decoded_1", "decoded[1].clone()", "jvec_u64"),
                ]
            elif op == "rnnt_loss_and_model":
                lp_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["log_probs"]["data"]))
                lines.append(f"let lp_vals: Vec<f64> = [{lp_flat}]")
                lines.append(
                    "let r_loss = bml.audio.rnnt_loss(lp_vals.view_of(), 2u64, 4u64, 3u64, 4u64, [4u64, 3u64], [[1u64, 2u64], [3u64]], 0u64, bml.audio.CtcReduction.Mean)?"
                )
                lines.append("let per_sample = bml.array.Vector.from_f64(r_loss.per_sample_losses.clone())")
                lines.append("let grad_nd = bml.array.NdArray.from_f64([2u64, 4u64, 3u64, 4u64], r_loss.grad_log_probs)?")
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let x_id = {torch_nd_push(inputs['X'], False)}")
                lines.append("let model = bml.audio.RnntModel.new(mut s, 1u64, 3u64, 4u64, 3u64, 4u64, 5u64, 4u64, 0u64)?")
                lines.append("let pids = bml.audio.RnntModel.parameters(model)")
                rm_keys = [
                    "ew_ih", "ew_hh", "eb_ih", "eb_hh", "eng", "enb",
                    "emb", "pw_ih", "pw_hh", "pb_ih", "pb_hh", "png", "pnb",
                    "jew", "jeb", "jpw", "jpb", "jow", "job",
                ]
                for idx, key in enumerate(rm_keys):
                    lines.append(set_torch_param_line(f"pids[{idx}]", inputs[key]))
                lines.append("let joint_id = bml.audio.RnntModel.forward(model, mut s, x_id, [[1u64, 2u64], [3u64]])?")
                outputs += [
                    ("loss_mean", "r_loss.loss", "jf64"),
                    ("per_sample", "per_sample", "jvec_f64"),
                    ("grad_log_probs", "grad_nd", "jndarray"),
                    ("joint_logits", "jtensor_nd(s, joint_id)", "jraw"),
                ]
            elif op == "spec_augment_masks":
                f0 = int(opts["f0"])
                fl = int(opts["f_len"])
                fv = flit(float(opts["f_val"]), "f64")
                t0 = int(opts["t0"])
                tl = int(opts["t_len"])
                tv = flit(float(opts["t_val"]), "f64")
                lines.append(f"let freq_masked = bml.audio.freq_masking_range({v['spec']}, {f0}u64, {fl}u64, {fv})?")
                lines.append(f"let time_masked = bml.audio.time_masking_range({v['spec']}, {t0}u64, {tl}u64, {tv})?")
                lines.append(f"let both_masked = bml.audio.time_masking_range(freq_masked, {t0}u64, {tl}u64, {tv})?")
                outputs += [
                    ("freq_masked", "freq_masked", "jarray"),
                    ("time_masked", "time_masked", "jarray"),
                    ("both_masked", "both_masked", "jarray"),
                ]
            elif op == "audio_classifier_fwd_bwd":
                lines.append("let s = bml.torch.Session.new()")
                lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']})?")
                lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']})?")
                lines.append("let clf = bml.audio.Classifier.new(mut s, 1u64, 6u64, 5u64, 3u64)?")
                lines.append("let pids = bml.audio.Classifier.parameters(clf)")
                for idx, key in enumerate(["fc1_w", "fc1_b", "fc2_w", "fc2_b"]):
                    lines.append(set_torch_param_line(f"pids[{idx}]", inputs[key]))
                lines.append("let logits_id = bml.audio.Classifier.forward(clf, mut s, x_id)?")
                lines.append("let loss_id = bml.torch.mse(mut s, logits_id, t_id)?")
                lines.append("bml.torch.Session.backward(mut s, loss_id)?")
                lines.append("let loss = bml.torch.Session.tensor(s, loss_id)?.get(0u64, 0u64)?")
                lines.append("let preds = bml.audio.Classifier.predict_classes(clf, mut s, x_id)?")
                outputs += [
                    ("logits", "jtensor_nd(s, logits_id)", "jraw"),
                    ("preds", "preds", "jvec_u64"),
                    ("loss", "loss", "jf64"),
                    ("grad_fc1_w", "jgrad_nd(s, pids[0])", "jraw"),
                    ("grad_fc2_w", "jgrad_nd(s, pids[2])", "jraw"),
                ]
            elif op == "cmvn_and_deltas":
                ep = flit(float(opts["eps"]), "f64")
                wl = int(opts["win_length"])
                lines.append(f"let act_mask = vec_to_bool_mask({v['active_mask']})?")
                lines.append(f"let cmvn_full = bml.audio.cmvn({v['features']}, true, {ep})?")
                lines.append(f"let cmvn_mean_only = bml.audio.cmvn({v['features']}, false, {ep})?")
                lines.append(f"let cmvn_active = bml.audio.cmvn_active({v['features']}, act_mask.view_of(), true, {ep})?")
                lines.append(f"let delta = bml.audio.compute_deltas({v['features']}, {wl}u64)?")
                lines.append(f"let delta2 = bml.audio.compute_deltas(delta, {wl}u64)?")
                outputs += [
                    ("cmvn_full", "cmvn_full", "jarray"),
                    ("cmvn_mean_only", "cmvn_mean_only", "jarray"),
                    ("cmvn_active", "cmvn_active", "jarray"),
                    ("delta", "delta", "jarray"),
                    ("delta2", "delta2", "jarray"),
                ]
            elif op == "error_ctc_short_frames":
                b_sz, t_sz, v_sz = [int(d) for d in inputs["log_probs"]["shape"]]
                lp_flat = ", ".join(flit(val, "f64") for val in flatten_nested(inputs["log_probs"]["data"]))
                in_lens = ", ".join(f"{int(x)}u64" for x in opts["input_lengths"])
                tgts = "[" + ", ".join("[" + ", ".join(f"{int(t)}u64" for t in row) + "]" for row in opts["targets"]) + "]"
                blk = int(opts["blank"])
                lines.append(f"let lp_vals: Vec<f64> = [{lp_flat}]")
                lines.append(
                    f"let _ = bml.audio.ctc_loss(lp_vals.view_of(), {b_sz}u64, {t_sz}u64, {v_sz}u64, [{in_lens}], {tgts}, {blk}u64, bml.audio.CtcReduction.Sum)?"
                )
            elif op == "mu_law_and_alaw_wav_roundtrip":
                sr_mu = int(opts["sample_rate"])
                q_ch = int(opts["quantization_channels"])
                alaw_hx = str(inputs["alaw_wav_hex"])
                ulaw_hx = str(inputs["ulaw_wav_hex"])
                lines.append(f"let wf = {waveform_expr(inputs['waveform'], sr_mu)}")
                lines.append(f"let mu_codes = bml.audio.mu_law_encode(wf, {q_ch}u64)?")
                lines.append(f"let mu_dec = bml.audio.mu_law_decode(mu_codes.view_of(), {sr_mu}u64, 1u64, {q_ch}u64)?.to_array()?")
                lines.append(f'let alaw_raw = hex_to_bytes("{alaw_hx}")?')
                lines.append("let alaw_wf = bml.audio.decode_wav_g711(alaw_raw.view_of())?")
                lines.append("let alaw_decoded = alaw_wf.to_array()?")
                lines.append("let alaw_rt_bytes = bml.audio.encode_wav_g711(alaw_wf, bml.audio.G711Law.ALaw)?")
                lines.append("let alaw_rt = bml.audio.decode_wav_g711(alaw_rt_bytes.view_of())?.to_array()?")
                lines.append(f'let ulaw_raw = hex_to_bytes("{ulaw_hx}")?')
                lines.append("let ulaw_wf = bml.audio.decode_wav_g711(ulaw_raw.view_of())?")
                lines.append("let ulaw_decoded = ulaw_wf.to_array()?")
                lines.append("let ulaw_rt_bytes = bml.audio.encode_wav_g711(ulaw_wf, bml.audio.G711Law.MuLaw)?")
                lines.append("let ulaw_rt = bml.audio.decode_wav_g711(ulaw_rt_bytes.view_of())?.to_array()?")
                outputs += [
                    ("mu_law_codes", "mu_codes", "jvec_i64_raw"),
                    ("mu_law_decoded", "mu_dec", "jarray"),
                    ("alaw_decoded", "alaw_decoded", "jarray"),
                    ("ulaw_decoded", "ulaw_decoded", "jarray"),
                    ("alaw_roundtrip", "alaw_rt", "jarray"),
                    ("ulaw_roundtrip", "ulaw_rt", "jarray"),
                ]
            elif op == "ima_adpcm_and_ogg_flac_roundtrip":
                ima_hx = str(inputs["ima_wav_hex"])
                flac_sr = int(opts["flac_sr"])
                m0_hx = str(inputs["crc_msg0_hex"])
                m1_hx = str(inputs["crc_msg1_hex"])
                m2_hx = str(inputs["crc_msg2_hex"])
                lines.append(f'let ima_raw = hex_to_bytes("{ima_hx}")?')
                lines.append("let ima_wf = bml.audio.decode_wav_ima_adpcm(ima_raw.view_of())?")
                lines.append("let ima_decoded = ima_wf.to_array()?")
                lines.append(f"let flac_wf = {waveform_expr(inputs['flac_waveform'], flac_sr)}")
                lines.append("let ogg_bytes = bml.audio.encode_ogg_flac(flac_wf)?")
                lines.append(
                    "let ogg_magic_ok: u64 = if ogg_bytes.len() >= 4u64 && ogg_bytes[0] == 'O' && ogg_bytes[1] == 'g' && ogg_bytes[2] == 'g' && ogg_bytes[3] == 'S' { 1u64 } else { 0u64 }"
                )
                lines.append("let flac_dec = bml.audio.decode_ogg_flac(ogg_bytes.view_of())?.to_array()?")
                lines.append(f'let crc_m0 = hex_to_bytes("{m0_hx}")?')
                lines.append(f'let crc_m1 = hex_to_bytes("{m1_hx}")?')
                lines.append(f'let crc_m2 = hex_to_bytes("{m2_hx}")?')
                lines.append("let crc_vec: Vec<u64> = [bml.audio.ogg_crc32(crc_m0.view_of()).to_u64(), bml.audio.ogg_crc32(crc_m1.view_of()).to_u64(), bml.audio.ogg_crc32(crc_m2.view_of()).to_u64()]")
                outputs += [
                    ("ima_sample_rate", "ima_wf.sample_rate", "ju64"),
                    ("ima_decoded", "ima_decoded", "jarray"),
                    ("ogg_magic_ok", "ogg_magic_ok", "ju64"),
                    ("ogg_flac_decoded", "flac_dec", "jarray"),
                    ("ogg_crc32_vectors", "crc_vec", "jvec_u64"),
                ]
            elif op == "error_ogg_bad_crc32":
                ogg_hx = str(inputs["ogg_hex"])
                lines.append(f'let raw = hex_to_bytes("{ogg_hx}")?')
                lines.append("let _ = bml.audio.demux_ogg_packets(raw.view_of())?")
            else:
                raise ValueError(f"unsupported audio operation {op}")
        else:
            raise ValueError(f"unsupported module {module}")

    if fx["expected"]["status"] == "error":
        for _, expr, _ in outputs:
            lines.append(f"let _ = {expr}")
        lines.append(f'case_ok("{fid}", "{{}}")')
    else:
        expected_keys = list(fx["expected"]["outputs"].keys())
        produced_keys = [k for k, _, _ in outputs]
        if expected_keys != produced_keys:
            raise ValueError(f"{fid}: output keys mismatch {expected_keys} vs {produced_keys}")

        lines.append('let out_json = "{"')
        for idx, (key, expr, helper) in enumerate(outputs):
            if idx > 0:
                lines.append('out_json.push(",")')
            lines.append(f'out_json.push("\\"{key}\\":")')
            lines.append(f"out_json.push({helper}({expr}))")
        lines.append('out_json.push("}")')
        lines.append(f'case_ok("{fid}", out_json)')
    lines = drop_unused_bindings(lines)
    body = "\n".join("    " + line for line in lines)
    digest = hashlib.sha1(fid.encode("utf-8")).hexdigest()[:8]
    fails = " fails { bml.core.Error }" if body_can_fail(lines) else ""
    return f"priv fn case_{digest}_{escape_id(fid)}() -> str{fails} {{\n{body}\n}}"


_LET_RE = re.compile(r"^let ([A-Za-z_][A-Za-z0-9_]*)(?:\s*:[^=]+)? = ")
_FAIL_RE = re.compile(r"(?<!\?)\?(?!\?)|\bfail\b")


def drop_unused_bindings(lines: list[str]) -> list[str]:
    """Remove generated `let` bindings that no later line reads (repeat to a fixpoint).

    Fixture inputs are bound eagerly by `bind_inputs`, but several cases build the
    values they need inline instead; emitting those bindings would leave unread
    locals (`unused_local`) in the generated Blood source. A binding is kept when
    its name appears as a whole word on any other line of the case body.
    """
    while True:
        drop: set[int] = set()
        for idx, line in enumerate(lines):
            m = _LET_RE.match(line)
            if not m or ";" in line or m.group(1).startswith("_") or not _balanced(line):
                continue
            word = re.compile(rf"\b{re.escape(m.group(1))}\b")
            if not any(word.search(other) for j, other in enumerate(lines) if j != idx):
                drop.add(idx)
        if not drop:
            return lines
        lines = [line for idx, line in enumerate(lines) if idx not in drop]


def _balanced(line: str) -> bool:
    return sum(line.count(c) for c in "([{") == sum(line.count(c) for c in ")]}") and "\n" not in line


def body_can_fail(lines: list[str]) -> bool:
    """True when a case body propagates (`?`) or raises (`fail`) a `bml.core.Error`."""
    return any(_FAIL_RE.search(re.sub(r'"(?:[^"\\]|\\.)*"', '""', line)) for line in lines)


def escape_id(fid: str) -> str:
    return fid.replace("/", "_").replace("-", "_").replace(".", "_")


HEADER = r'''namespace bml.conformance

/// Emit a JSON float scalar or bml.conformance.v2 non-finite token ("NaN", "+Inf", "-Inf").
pub fn jf64(x: f64) -> str {
    if std.f64.is_nan(x) { return "\"NaN\"" }
    if !std.f64.is_finite(x) {
        return if x > 0.0 { "\"+Inf\"" } else { "\"-Inf\"" }
    }
    let out = ""
    std.text.push_f64_shortest(mut out, x)
    out
}

pub fn build_blis_pair_f64(
    u_m: bml.array.Vector,
    u_k: bml.array.Vector,
    v_n: bml.array.Vector,
) -> (bml.array.Array, bml.array.Array) fails { bml.core.Error } {
    let m = u_m.len()
    let k = u_k.len()
    let n = v_n.len()
    let a_vals = std.Vec.with_capacity<f64>(m * k)
    for i in 0..m {
        let ui = u_m.get(i)?
        for p in 0..k {
            let base = (((i * 17 + p * 31 + 7) % 64).to_f64() - 32.0) / 16.0
            a_vals.push(base + ui * u_k.get(p)?)
        }
    }
    let b_vals = std.Vec.with_capacity<f64>(k * n)
    for p in 0..k {
        let up = u_k.get(p)?
        for j in 0..n {
            let base = (((p * 23 + j * 19 + 11) % 64).to_f64() - 32.0) / 16.0
            b_vals.push(base - 0.5 * up * v_n.get(j)?)
        }
    }
    let a = bml.array.Array.from_vec_f64(m, k, move a_vals)?
    let b = bml.array.Array.from_vec_f64(k, n, move b_vals)?
    (a, b)
}

pub fn build_tall_qr_matrix(
    u_m: bml.array.Vector,
    v_n: bml.array.Vector,
) -> bml.array.Array fails { bml.core.Error } {
    let m = u_m.len()
    let n = v_n.len()
    let vals = std.Vec.with_capacity<f64>(m * n)
    for i in 0..m {
        let ui = u_m.get(i)?
        for j in 0..n {
            let base = (((i * 13 + j * 29 + 3) % 32).to_f64() - 16.0) / 32.0
            let diag = if i == j { 3.0 } else { 0.0 }
            vals.push(base + 0.25 * ui * v_n.get(j)? + diag)
        }
    }
    bml.array.Array.from_vec_f64(m, n, move vals)?
}

pub fn canonicalize_qr_pos_diag(
    q: bml.array.Array,
    r: bml.array.Array,
) -> (bml.array.Array, bml.array.Array) fails { bml.core.Error } {
    let m = q.rows()
    let n = q.cols()
    let signs = std.Vec.with_capacity<f64>(n)
    for j in 0..n {
        signs.push(if r.get(j, j)? >= 0.0 { 1.0 } else { -1.0 })
    }
    let qv = std.Vec.with_capacity<f64>(m * n)
    for i in 0..m {
        for j in 0..n {
            qv.push(q.get(i, j)? * signs[j])
        }
    }
    let rv = std.Vec.with_capacity<f64>(n * n)
    for i in 0..n {
        for j in 0..n {
            rv.push(signs[i] * r.get(i, j)?)
        }
    }
    (bml.array.Array.from_vec_f64(m, n, move qv)?, bml.array.Array.from_vec_f64(n, n, move rv)?)
}

pub fn array_to_f32(a: bml.array.Array) -> bml.array.Array fails { bml.core.Error } {
    bml.array.Array.from_vec_f32(a.rows(), a.cols(), a.to_f32_vec())?
}

pub fn array_to_f64(a: bml.array.Array) -> bml.array.Array fails { bml.core.Error } {
    bml.array.Array.from_vec_f64(a.rows(), a.cols(), a.to_f64_vec())?
}

pub fn submatrix_f64(
    a: bml.array.Array,
    r0: u64,
    c0: u64,
    nr: u64,
    nc: u64,
) -> bml.array.Array fails { bml.core.Error } {
    let vals = std.Vec.with_capacity<f64>(nr * nc)
    for r in 0..nr {
        for c in 0..nc {
            vals.push(a.get(r0 + r, c0 + c)?)
        }
    }
    bml.array.Array.from_vec_f64(nr, nc, move vals)?
}

pub fn assert_arrays_bits_eq(a: bml.array.Array, b: bml.array.Array) -> () fails { bml.core.Error } {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        fail bml.core.Error.InvalidConfig { code: 901 }
    }
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            if std.f64.to_bits(a.get(i, j)?) != std.f64.to_bits(b.get(i, j)?) {
                fail bml.core.Error.InvalidConfig { code: 901 }
            }
        }
    }
}

pub fn assert_vectors_bits_eq(a: bml.array.Vector, b: bml.array.Vector) -> () fails { bml.core.Error } {
    if a.len() != b.len() {
        fail bml.core.Error.InvalidConfig { code: 902 }
    }
    for i in 0..a.len() {
        if std.f64.to_bits(a.get(i)?) != std.f64.to_bits(b.get(i)?) {
            fail bml.core.Error.InvalidConfig { code: 902 }
        }
    }
}

pub fn hex_nibble(b: u8) -> u8 fails { bml.core.Error } {
    if b >= 48u8 && b <= 57u8 {
        b - 48u8
    } else if b >= 97u8 && b <= 102u8 {
        b - 87u8
    } else if b >= 65u8 && b <= 70u8 {
        b - 55u8
    } else {
        fail bml.core.Error.InvalidFormat
    }
}

pub fn hex_to_bytes(hex: str) -> Vec<u8> fails { bml.core.Error } {
    let raw = std.bytes.of_str(hex)
    if raw.len() % 2u64 != 0u64 {
        fail bml.core.Error.InvalidFormat
    }
    let n = raw.len() / 2u64
    let out = std.Vec.with_capacity<u8>(n)
    for i in 0..n {
        let hi = hex_nibble(raw[2u64 * i])?
        let lo = hex_nibble(raw[2u64 * i + 1u64])?
        out.push(hi * 16u8 + lo)
    }
    out
}

pub fn matrix_trace_f64(a: bml.array.Array) -> f64 fails { bml.core.Error } {
    let n = if a.rows() < a.cols() { a.rows() } else { a.cols() }
    let acc: f64 = 0.0
    for i in 0..n {
        acc += a.get(i, i)?
    }
    acc
}

pub fn check_schur_quasi_tri(t: bml.array.Array) -> u64 fails { bml.core.Error } {
    let n = t.rows()
    for i in 0..n {
        for j in 0..n {
            if i > j + 1u64 && t.get(i, j)?.abs() > 1.0e-10 {
                return 0u64
            }
        }
    }
    for i in 0..(if n > 2u64 { n - 2u64 } else { 0u64 }) {
        if t.get(i + 1u64, i)?.abs() > 1.0e-10 && t.get(i + 2u64, i + 1u64)?.abs() > 1.0e-10 {
            return 0u64
        }
    }
    1u64
}

pub fn lbfgsb_coupled_quad_fg(x: bml.array.Vector, target: bml.array.Vector) -> (f64, bml.array.Vector) {
    let x0 = x.get(0) ?? 0.0
    let x1 = x.get(1) ?? 0.0
    let x2 = x.get(2) ?? 0.0
    let x3 = x.get(3) ?? 0.0
    let d0 = x0 - (target.get(0) ?? 0.0)
    let d1 = x1 - (target.get(1) ?? 0.0)
    let d2 = x2 - (target.get(2) ?? 0.0)
    let d3 = x3 - (target.get(3) ?? 0.0)
    let val = 0.5 * (1.0 * d0 * d0 + 2.0 * d1 * d1 + 3.0 * d2 * d2 + 4.0 * d3 * d3)
        + 0.25 * ((x0 - x1) * (x0 - x1) + (x2 - x3) * (x2 - x3))
    let g0 = 1.0 * d0 + 0.5 * (x0 - x1)
    let g1 = 2.0 * d1 - 0.5 * (x0 - x1)
    let g2 = 3.0 * d2 + 0.5 * (x2 - x3)
    let g3 = 4.0 * d3 - 0.5 * (x2 - x3)
    (val, bml.array.Vector.from_f64([g0, g1, g2, g3]))
}

pub fn lbfgsb_rosen2_fg(x: bml.array.Vector) -> (f64, bml.array.Vector) {
    let x0 = x.get(0) ?? 0.0
    let x1 = x.get(1) ?? 0.0
    let u = 1.0 - x0
    let v = x1 - x0 * x0
    let val = u * u + 25.0 * v * v
    let g0 = -2.0 * u - 100.0 * x0 * v
    let g1 = 50.0 * v
    (val, bml.array.Vector.from_f64([g0, g1]))
}

pub fn radius_hit_counts(hits: Vec<Vec<u64>>) -> Vec<u64> {
    let out = std.Vec.with_capacity<u64>(hits.len())
    for i in 0..hits.len() {
        out.push(hits[i].len())
    }
    out
}

pub fn linprog_status_code(st: bml.sci.LinprogStatus) -> u64 {
    match st {
        .Optimal => 0u64,
        .IterationLimit => 1u64,
        .Infeasible => 2u64,
        .Unbounded => 3u64,
    }
}

pub fn vec_to_bool_mask(v: bml.array.Vector) -> Vec<bool> fails { bml.core.Error } {
    let out = std.Vec.with_capacity<bool>(v.len())
    for i in 0..v.len() {
        out.push(v.get(i)? != 0.0)
    }
    out
}

pub fn sort_rows_by_col0(mat: bml.array.Array) -> (bml.array.Array, Vec<u64>) fails { bml.core.Error } {
    let k = mat.rows()
    let p = mat.cols()
    let order = std.Vec.with_capacity<u64>(k)
    for i in 0..k {
        order.push(i)
    }
    for i in 0..k {
        for j in (i + 1u64)..k {
            if mat.get(order[j], 0u64)? < mat.get(order[i], 0u64)? {
                let tmp = order[i]
                order[i] = order[j]
                order[j] = tmp
            }
        }
    }
    let remap = std.Vec.filled<u64>(k, 0u64)
    let vals = std.Vec.with_capacity<f64>(k * p)
    for new_c in 0..k {
        let old_c = order[new_c]
        remap[old_c] = new_c
        for col in 0..p {
            vals.push(mat.get(old_c, col)?)
        }
    }
    (bml.array.Array.from_vec_f64(k, p, move vals)?, remap)
}

pub fn canonicalize_vec_labels(v: bml.array.Vector) -> Vec<u64> fails { bml.core.Error } {
    let n = v.len()
    let seen: Vec<u64> = []
    let out = std.Vec.with_capacity<u64>(n)
    for i in 0..n {
        let raw = v.get(i)?.to_u64()
        let found: Option<u64> = .None
        for j in 0..seen.len() {
            if seen[j] == raw {
                found = .Some(j)
                break
            }
        }
        match found {
            .Some(cid) => out.push(cid),
            .None => {
                let cid = seen.len()
                seen.push(raw)
                out.push(cid)
            }
        }
    }
    out
}

pub fn remap_vec_labels(v: bml.array.Vector, remap: Vec<u64>) -> Vec<u64> fails { bml.core.Error } {
    let out = std.Vec.with_capacity<u64>(v.len())
    for i in 0..v.len() {
        out.push(remap[v.get(i)?.to_u64()])
    }
    out
}

pub fn gmm_sort_2comp(
    fitted: bml.ml.FittedGaussianMixture,
) -> (bml.array.Vector, bml.array.Array, bml.array.Array) fails { bml.core.Error } {
    let w = fitted.weights()
    let m = fitted.means()?
    let c0 = fitted.component_covariance(0u64)?
    let c1 = fitted.component_covariance(1u64)?
    let swap = m.get(1u64, 0u64)? < m.get(0u64, 0u64)?
    let idx0: u64 = if swap { 1u64 } else { 0u64 }
    let idx1: u64 = if swap { 0u64 } else { 1u64 }
    let sw = bml.array.Vector.from_f64([w.get(idx0)?, w.get(idx1)?])
    let sm = bml.array.Array.from_f64(
        2u64,
        2u64,
        [m.get(idx0, 0u64)?, m.get(idx0, 1u64)?, m.get(idx1, 0u64)?, m.get(idx1, 1u64)?],
    )?
    let first_c = if swap { c1.clone() } else { c0.clone() }
    let second_c = if swap { c0 } else { c1 }
    let sc = bml.array.Array.from_f64(
        4u64,
        2u64,
        [
            first_c.get(0u64, 0u64)?, first_c.get(0u64, 1u64)?,
            first_c.get(1u64, 0u64)?, first_c.get(1u64, 1u64)?,
            second_c.get(0u64, 0u64)?, second_c.get(0u64, 1u64)?,
            second_c.get(1u64, 0u64)?, second_c.get(1u64, 1u64)?,
        ],
    )?
    (sw, sm, sc)
}

pub fn manifold_1nn_purity(emb: bml.array.Array, labels: bml.array.Vector) -> f64 fails { bml.core.Error } {
    let n = emb.rows()
    let d = emb.cols()
    let hits: u64 = 0u64
    for i in 0..n {
        let best_j: u64 = 0u64
        let best_d = std.f64.INFINITY
        for j in 0..n {
            if i != j {
                let dist2: f64 = 0.0
                for col in 0..d {
                    let diff = emb.get(i, col)? - emb.get(j, col)?
                    dist2 += diff * diff
                }
                if dist2 < best_d {
                    best_d = dist2
                    best_j = j
                }
            }
        }
        if labels.get(i)?.to_i64() == labels.get(best_j)?.to_i64() {
            hits += 1u64
        }
    }
    hits.to_f64() / n.to_f64()
}

pub fn manifold_well_separated(emb: bml.array.Array, labels: bml.array.Vector) -> u64 fails { bml.core.Error } {
    let n = emb.rows()
    let d = emb.cols()
    let intra_sum: f64 = 0.0
    let intra_cnt: u64 = 0u64
    let inter_sum: f64 = 0.0
    let inter_cnt: u64 = 0u64
    for i in 0..n {
        for j in (i + 1u64)..n {
            let dist2: f64 = 0.0
            for col in 0..d {
                let diff = emb.get(i, col)? - emb.get(j, col)?
                dist2 += diff * diff
            }
            let dist = dist2.sqrt()
            if labels.get(i)?.to_i64() == labels.get(j)?.to_i64() {
                intra_sum += dist
                intra_cnt += 1u64
            } else {
                inter_sum += dist
                inter_cnt += 1u64
            }
        }
    }
    let intra_mean = intra_sum / intra_cnt.to_f64()
    let inter_mean = inter_sum / inter_cnt.to_f64()
    if intra_mean * 2.5 < inter_mean { 1u64 } else { 0u64 }
}

pub fn nearest_embedded_cluster(
    emb: bml.array.Array,
    labels: bml.array.Vector,
    z_eval: bml.array.Array,
) -> Vec<u64> fails { bml.core.Error } {
    let n = emb.rows()
    let d = emb.cols()
    let n_eval = z_eval.rows()
    let out = std.Vec.with_capacity<u64>(n_eval)
    for q in 0..n_eval {
        let best_j: u64 = 0u64
        let best_d = std.f64.INFINITY
        for j in 0..n {
            let dist2: f64 = 0.0
            for col in 0..d {
                let diff = z_eval.get(q, col)? - emb.get(j, col)?
                dist2 += diff * diff
            }
            if dist2 < best_d {
                best_d = dist2
                best_j = j
            }
        }
        out.push(labels.get(best_j)?.to_u64())
    }
    out
}

pub fn stratified_kfold_summary(
    folds: Vec<bml.ml.Fold>,
    y: bml.array.Vector,
    n_classes: u64,
) -> (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>, u64) fails { bml.core.Error } {
    let n = y.len()
    let seen_test = std.Vec.filled<u64>(n, 0u64)
    let tr_sz: Vec<u64> = []
    let te_sz: Vec<u64> = []
    let counts_all: Vec<Vec<u64>> = []
    for f in 0..folds.len() {
        tr_sz.push(folds[f].train_indices.len())
        te_sz.push(folds[f].test_indices.len())
        let c_vec = std.Vec.filled<u64>(n_classes, 0u64)
        for idx in folds[f].test_indices {
            seen_test[idx] = seen_test[idx] + 1u64
            let cls = y.get(idx)?.to_u64()
            c_vec[cls] = c_vec[cls] + 1u64
        }
        counts_all.push(move c_vec)
    }
    let ok: u64 = 1u64
    for i in 0..n {
        if seen_test[i] != 1u64 {
            ok = 0u64
        }
    }
    (tr_sz, te_sz, counts_all[0].clone(), counts_all[1].clone(), counts_all[2].clone(), ok)
}

pub fn rk45_harmonic_rhs(_t: f64, y: bml.array.Vector) -> bml.array.Vector {
    let y0 = y.get(0) ?? 0.0
    let y1 = y.get(1) ?? 0.0
    bml.array.Vector.from_f64([y1, -y0])
}

pub fn rk45_vdp_rhs(_t: f64, y: bml.array.Vector, mu: f64) -> bml.array.Vector {
    let y0 = y.get(0) ?? 0.0
    let y1 = y.get(1) ?? 0.0
    bml.array.Vector.from_f64([y1, mu * (1.0 - y0 * y0) * y1 - y0])
}

pub fn rk45_lotka_volterra_rhs(_t: f64, y: bml.array.Vector) -> bml.array.Vector {
    let y0 = y.get(0) ?? 0.0
    let y1 = y.get(1) ?? 0.0
    bml.array.Vector.from_f64([1.5 * y0 - y0 * y1, -3.0 * y1 + y0 * y1])
}

pub fn rk45_failing_rhs(
    t: f64,
    y: bml.array.Vector,
    fail_after_t: f64,
) -> Result<bml.array.Vector, bml.core.Error> {
    if t > fail_after_t {
        Result.Err(bml.core.Error.InvalidConfig { code: 777 })
    } else {
        Result.Ok(rk45_harmonic_rhs(t, y))
    }
}

pub fn last_row_as_vec(mat: bml.array.Array) -> bml.array.Vector fails { bml.core.Error } {
    let r = mat.rows() - 1u64
    let vals = std.Vec.with_capacity<f64>(mat.cols())
    for c in 0..mat.cols() {
        vals.push(mat.get(r, c)?)
    }
    bml.array.Vector.from_vec_f64(move vals)
}

pub fn eigh_reconstruct_sym(v: bml.array.Array, w: bml.array.Vector) -> bml.array.Array fails { bml.core.Error } {
    let n = v.rows()
    let scaled = std.Vec.with_capacity<f64>(n * n)
    for i in 0..n {
        for j in 0..n {
            scaled.push(v.get(i, j)? * w.get(j)?)
        }
    }
    let vd = bml.array.Array.from_vec_f64(n, n, move scaled)?
    vd.matmul(v.transpose())?
}

pub fn unbalance_similarity(balanced: bml.array.Array, scale: bml.array.Vector) -> bml.array.Array fails { bml.core.Error } {
    let n = balanced.rows()
    let vals = std.Vec.with_capacity<f64>(n * n)
    for i in 0..n {
        let si = scale.get(i)?
        for j in 0..n {
            vals.push(si * balanced.get(i, j)? / scale.get(j)?)
        }
    }
    bml.array.Array.from_vec_f64(n, n, move vals)?
}

pub fn complex_eig_residual_and_norms(
    a: bml.array.Array,
    ge: bml.linalg.GeneralEigen,
) -> (f64, bml.array.Vector) fails { bml.core.Error } {
    let n = a.rows()
    let res_sq: f64 = 0.0
    let norms = std.Vec.with_capacity<f64>(n)
    for col in 0..n {
        let l_re = ge.values_re.get(col)?
        let l_im = ge.values_im.get(col)?
        let col_sq: f64 = 0.0
        for i in 0..n {
            let vr_ic = ge.vectors_re.get(i, col)?
            let vi_ic = ge.vectors_im.get(i, col)?
            col_sq += vr_ic * vr_ic + vi_ic * vi_ic
            let av_re: f64 = 0.0
            let av_im: f64 = 0.0
            for k in 0..n {
                let aik = a.get(i, k)?
                av_re += aik * ge.vectors_re.get(k, col)?
                av_im += aik * ge.vectors_im.get(k, col)?
            }
            let lv_re = l_re * vr_ic - l_im * vi_ic
            let lv_im = l_re * vi_ic + l_im * vr_ic
            let dr = av_re - lv_re
            let di = av_im - lv_im
            res_sq += dr * dr + di * di
        }
        norms.push(col_sq.sqrt())
    }
    (res_sq.sqrt(), bml.array.Vector.from_vec_f64(move norms))
}

pub fn check_hnsw_scratch_matches_batch(
    idx: bml.ml.HnswIndex,
    queries: bml.array.Array,
    batch_res: bml.ml.HnswQueryResult,
    k: u64,
    ef: u64,
) -> u64 fails { bml.core.Error } {
    let scratch = idx.new_scratch()
    let out_idx = std.Vec.filled<u64>(k, 0u64)
    let out_dst = std.Vec.filled<f64>(k, 0.0)
    let n_q = queries.rows()
    let p = queries.cols()
    let qv = queries.to_f64_vec()
    let qs = qv.view_of()
    for qi in 0..n_q {
        idx.query_one_into(qs[(qi * p)..((qi + 1u64) * p)], k, ef, mut scratch, mut out_idx.view_of_mut(), mut out_dst.view_of_mut())?
        for j in 0..k {
            if out_idx[j] != batch_res.indices[qi][j] {
                return 0u64
            }
            if std.f64.to_bits(out_dst[j]) != std.f64.to_bits(batch_res.distances.get(qi, j)?) {
                return 0u64
            }
        }
    }
    1u64
}

pub fn check_svm_platt_proba(f: bml.ml.FittedSvmClassifier, x: bml.array.Array) -> u64 fails { bml.core.Error } {
    let dec = f.decision_function(x)?
    let proba = f.predict_proba(x)?
    let n = x.rows()
    for i in 0..n {
        let p0 = proba.get(i, 0u64)?
        let p1 = proba.get(i, 1u64)?
        if !p0.is_finite() || !p1.is_finite() || p0 <= 0.0 || p1 <= 0.0 || (p0 + p1 - 1.0).abs() > 1.0e-12 {
            return 0u64
        }
        for j in (i + 1u64)..n {
            let di = dec.get(i)?
            let dj = dec.get(j)?
            let p1j = proba.get(j, 1u64)?
            if di + 1.0e-9 < dj && p1 > p1j + 1.0e-12 {
                return 0u64
            }
            if dj + 1.0e-9 < di && p1j > p1 + 1.0e-12 {
                return 0u64
            }
        }
    }
    1u64
}

pub fn check_rf_oob_and_perm(
    x: bml.array.Array,
    y_clf: bml.array.Vector,
    y_reg: bml.array.Vector,
    n_estimators: u64,
    max_depth: u64,
    seed: u64,
    n_repeats: u64,
) -> (u64, u64, u64, u64) fails { bml.core.Error } {
    let m_clf = bml.ml.RandomForestClassifier { n_estimators, max_depth, seed, oob_score: true }
    let f_clf = m_clf.fit(x, y_clf)?
    let f_clf_par = provide { std.tasks.Tasks.Deterministic } { bml.parallel.fit_random_forest_classifier_par(m_clf, x, y_clf)? }
    let oob_c = f_clf.oob_score()?
    let oob_c_par = f_clf_par.oob_score()?
    let m_reg = bml.ml.RandomForestRegressor { n_estimators, max_depth, seed, oob_score: true }
    let f_reg = m_reg.fit(x, y_reg)?
    let f_reg_par = provide { std.tasks.Tasks.Deterministic } { bml.parallel.fit_random_forest_regressor_par(m_reg, x, y_reg)? }
    let oob_r = f_reg.oob_score()?
    let oob_r_par = f_reg_par.oob_score()?

    let par_ok = if std.f64.to_bits(oob_c) == std.f64.to_bits(oob_c_par)
        && std.f64.to_bits(oob_r) == std.f64.to_bits(oob_r_par) {
        1u64
    } else {
        0u64
    }
    let perm = f_clf.permutation_importance(x, y_clf, n_repeats, 11u64)?
    let sig_min = if perm.importances_mean.get(0)? < perm.importances_mean.get(1)? {
        perm.importances_mean.get(0)?
    } else {
        perm.importances_mean.get(1)?
    }
    let noise_max = if perm.importances_mean.get(2)? > perm.importances_mean.get(3)? {
        perm.importances_mean.get(2)?
    } else {
        perm.importances_mean.get(3)?
    }
    let clf_ok = if oob_c >= 0.82 { 1u64 } else { 0u64 }
    let reg_ok = if oob_r >= 0.80 { 1u64 } else { 0u64 }
    let sig_ok = if sig_min > noise_max + 0.05 { 1u64 } else { 0u64 }
    (clf_ok, reg_ok, par_ok, sig_ok)
}

pub fn run_tensor_backend_parity_case(
    x_vals: [f64],
    cw_vals: [f64],
    conv_b: bml.array.Array,
    bn_g: bml.array.Array,
    bn_b: bml.array.Array,
    lin_w: bml.array.Array,
    lin_b: bml.array.Array,
    targets: [u64],
    lr: f64,
    wd: f64,
) -> (
    bml.array.Array,
    f64,
    bml.array.NdArray,
    bml.array.Array,
    bml.array.Array,
    bml.array.Vector,
    bml.array.Vector,
    u64,
    u64,
) fails { bml.core.Error } {
    let (logits, loss, grad_cw, grad_lw, upd_lw, rm_vec, rv_vec, pci_cnt) = provide {
        bml.torch.CpuTensorBackend(bml.torch.MixedPrecisionConfig.fp32())
    } {
        let cw_sh = bml.torch.TensorShape.d4(3u64, 2u64, 3u64, 3u64)?
        let cb_sh = bml.torch.TensorShape.d2(1u64, 3u64)?
        let lw_sh = bml.torch.TensorShape.d2(12u64, 3u64)?
        let cw_id = bml.torch.TensorBackend.param_nd(cw_sh, cw_vals)?
        let cb_id = bml.torch.TensorBackend.param_nd(cb_sh, conv_b.to_f64_vec())?
        let bn = bml.torch.BackendBatchNorm2d.new(3u64)?
        bml.torch.TensorBackend.set_param_nd(bn.gamma, cb_sh, bn_g.to_f64_vec())?
        bml.torch.TensorBackend.set_param_nd(bn.beta, cb_sh, bn_b.to_f64_vec())?
        let lw_id = bml.torch.TensorBackend.param_nd(lw_sh, lin_w.to_f64_vec())?
        let lb_id = bml.torch.TensorBackend.param_nd(cb_sh, lin_b.to_f64_vec())?

        let y_oh = std.Vec.filled<f64>(targets.len() * 3u64, 0.0f64)
        for bi in 0..targets.len() {
            y_oh[bi * 3u64 + targets[bi]] = 1.0f64
        }
        bml.torch.TensorBackend.reset_pci_counters()
        let x_id = bml.torch.TensorBackend.input_nd(bml.torch.TensorShape.d4(2u64, 2u64, 4u64, 4u64)?, x_vals)?
        let y_id = bml.torch.TensorBackend.input_nd(bml.torch.TensorShape.d2(targets.len(), 3u64)?, y_oh.view_of())?
        let h_conv = bml.torch.TensorBackend.conv2d(x_id, cw_id, .Some(cb_id), 1u64, 1u64, 0u64, 0u64, 1u64, 1u64, 1u64)?
        let h_bn = bml.torch.BackendBatchNorm2d.forward_mode(bn, h_conv, bml.torch.TrainMode.Train)?
        let h_act = bml.torch.TensorBackend.relu(h_bn)?
        let h_flat = bml.torch.TensorBackend.flatten(h_act)?
        let logits_id = bml.torch.TensorBackend.linear(h_flat, lw_id, lb_id)?
        let loss_id = bml.torch.TensorBackend.cross_entropy_logits(logits_id, y_id, 0.0f64)?
        bml.torch.TensorBackend.backward(loss_id)?

        let logits_arr = bml.array.Array.from_vec_f64(2u64, 3u64, bml.torch.TensorBackend.read_f64_vec(logits_id)?)?
        let loss_v = bml.torch.TensorBackend.read_f64_vec(loss_id)?[0]
        let g_cw = bml.array.NdArray.from_vec_f64([3u64, 2u64, 3u64, 3u64], bml.torch.TensorBackend.grad_f64_vec(cw_id)?)?
        let g_lw = bml.array.Array.from_vec_f64(12u64, 3u64, bml.torch.TensorBackend.grad_f64_vec(lw_id)?)?

        bml.torch.TensorBackend.adamw_step_group([cw_id, lw_id], lr, 0.9f64, 0.999f64, 1.0e-8f64, wd)?
        bml.torch.TensorBackend.adamw_step_group([cb_id, bn.gamma, bn.beta, lb_id], lr, 0.9f64, 0.999f64, 1.0e-8f64, 0.0f64)?
        let u_lw = bml.array.Array.from_vec_f64(12u64, 3u64, bml.torch.TensorBackend.read_f64_vec(lw_id)?)?
        let rm = bml.array.Vector.from_vec_f64(bml.torch.TensorBackend.read_f64_vec(bn.run_mean)?)
        let rv = bml.array.Vector.from_vec_f64(bml.torch.TensorBackend.read_f64_vec(bn.run_var)?)
        let pci = bml.torch.TensorBackend.pci_step_transfers()
        (logits_arr, loss_v, g_cw, g_lw, u_lw, rm, rv, pci)
    }

    // Fp16 GradScaler + Trainer overflow (65536 * 3.0 = 196608 > 65504 -> Inf), step skip, backoff, and growth recovery
    let gs = bml.torch.GradScaler.new(65536.0f64, 2.0f64, 0.5f64, 2u64)?
    let mp = bml.torch.MixedPrecisionConfig.with_scaler(bml.torch.PrecisionMode.Fp16, gs)
    let cfg = bml.torch.FitConfig {
        epochs: 1u64,
        batch_size: 1u64,
        lr: 0.1f64,
        weight_decay: 0.0f64,
        max_grad_norm: 10.0f64,
        mixed_precision: mp,
    }
    let scaler_ok = provide { bml.torch.CpuTensorBackend(mp) } {
        let w_id = bml.torch.TensorBackend.param_nd(bml.torch.TensorShape.d2(1u64, 1u64)?, [1.5f64])?
        let x_id = bml.torch.TensorBackend.input_nd(bml.torch.TensorShape.d2(1u64, 1u64)?, [1.0f64])?
        let y_id = bml.torch.TensorBackend.input_nd(bml.torch.TensorShape.d2(1u64, 1u64)?, [0.0f64])?
        let mark = bml.torch.TensorBackend.mark_tape()
        let trainer = bml.torch.Trainer.new_backend(["weight"], [w_id], cfg)?

        let r0 = bml.torch.Trainer.backward_and_step_backend(
            mut trainer,
            bml.torch.TensorBackend.mse(bml.torch.TensorBackend.matmul(x_id, w_id)?, y_id)?,
            mark,
        )?
        let w_skip0 = bml.torch.TensorBackend.read_f64_vec(w_id)?[0]
        let r1 = bml.torch.Trainer.backward_and_step_backend(
            mut trainer,
            bml.torch.TensorBackend.mse(bml.torch.TensorBackend.matmul(x_id, w_id)?, y_id)?,
            mark,
        )?
        let r2 = bml.torch.Trainer.backward_and_step_backend(
            mut trainer,
            bml.torch.TensorBackend.mse(bml.torch.TensorBackend.matmul(x_id, w_id)?, y_id)?,
            mark,
        )?
        let r3 = bml.torch.Trainer.backward_and_step_backend(
            mut trainer,
            bml.torch.TensorBackend.mse(bml.torch.TensorBackend.matmul(x_id, w_id)?, y_id)?,
            mark,
        )?
        let w_final = bml.torch.TensorBackend.read_f64_vec(w_id)?[0]
        if !r0.stepped && !r1.stepped && w_skip0 == 1.5 && r2.stepped && r3.stepped
            && w_final < 1.5 && bml.torch.Trainer.skipped_steps(trainer) == 2u64
            && bml.torch.Trainer.grad_scaler(trainer).scale() == 32768.0 {
            1u64
        } else {
            0u64
        }
    }
    (logits, loss, grad_cw, grad_lw, upd_lw, rm_vec, rv_vec, pci_cnt, scaler_ok)
}

pub fn utf8_from_hex(h: str) -> str fails { bml.core.Error } {
    let raw = hex_to_bytes(h)?
    try {
        std.text.from_utf8_slice(raw.view_of())?
    } catch {
        std.Malformed { .. } => fail bml.core.Error.InvalidFormat
    }
}

pub fn concat_str_vec(parts: [str]) -> str {
    let out = ""
    for p in parts {
        out.push(p)
    }
    out
}

pub fn has_no_fffd_in_chunks(parts: [str]) -> bool {
    for s in parts {
        let b = std.bytes.of_str(s)
        let i: u64 = 0u64
        while i + 2u64 < b.len() {
            if b[i] == 0xefu8 && b[i + 1u64] == 0xbfu8 && b[i + 2u64] == 0xbdu8 {
                return false
            }
            i += 1u64
        }
    }
    true
}

pub fn gen_splitmix_vec_f64(numel: u64, seed: u64, scale: f64) -> Vec<f64> {
    let rng = bml.core.SplitMix64.new(seed)
    let out = std.Vec.with_capacity<f64>(numel)
    for _ in 0..numel {
        out.push((2.0 * rng.next_f64() - 1.0) * scale)
    }
    out
}

pub fn jvec_i64_raw(v: Vec<i64>) -> str {
    let out = "["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        std.text.push_i64(mut out, v[i])
    }
    out.push("]")
    out
}

pub fn run_lora_adapter_parity_case(
    x_arr: bml.array.Array,
    y_arr: bml.array.Array,
    w0_arr: bml.array.Array,
    b0_vec: bml.array.Vector,
    w1_arr: bml.array.Array,
    rank: u64,
    alpha: f64,
    lr: f64,
    wd: f64,
    seed0: u64,
    seed1: u64,
) -> (
    bml.array.Array,
    f64,
    f64,
    bml.array.Array,
    bml.array.Array,
    bml.array.Array,
    bml.array.Array,
    u64,
) fails { bml.core.Error } {
    provide { bml.torch.CpuTensorBackend(bml.torch.MixedPrecisionConfig.fp32()) } {
        let x_v = x_arr.to_f64_vec()
        let y_v = y_arr.to_f64_vec()
        let w0_v = w0_arr.to_f64_vec()
        let b0_v = b0_vec.to_f64_vec()
        let w1_v = w1_arr.to_f64_vec()
        let x_id = bml.torch.TensorBackend.input_nd(bml.torch.TensorShape.d2(3u64, 6u64)?, x_v.view_of())?
        let y_id = bml.torch.TensorBackend.input_nd(bml.torch.TensorShape.d2(3u64, 3u64)?, y_v.view_of())?
        let cfg = bml.llm.LoraConfig.new(rank, alpha)?
        let adapter = bml.llm.LoraAdapter.new(cfg)?
        let l0 = bml.llm.LoraAdapter.add_linear(mut adapter, "blk.0.q_proj", w0_v.view_of(), .Some(b0_v.view_of()), 6u64, 4u64, seed0)?
        let l1 = bml.llm.LoraAdapter.add_linear(mut adapter, "blk.0.o_proj", w1_v.view_of(), .None, 4u64, 3u64, seed1)?
        let mark = bml.torch.TensorBackend.mark_tape()

        let init_h = bml.torch.TensorBackend.silu(bml.llm.LoraAdapter.forward_layer(adapter, l0, x_id, .Eval, 0u64)?)?
        let init_id = bml.llm.LoraAdapter.forward_layer(adapter, l1, init_h, .Eval, 0u64)?
        let init_out = bml.array.Array.from_vec_f64(3u64, 3u64, bml.torch.TensorBackend.read_f64_vec(init_id)?)?
        bml.torch.TensorBackend.truncate_tape(mark)

        let params = bml.llm.LoraAdapter.parameters(adapter)
        let h0 = bml.torch.TensorBackend.silu(bml.llm.LoraAdapter.forward_layer(adapter, l0, x_id, .Train, 0u64)?)?
        let o0 = bml.llm.LoraAdapter.forward_layer(adapter, l1, h0, .Train, 0u64)?
        let loss0_id = bml.torch.TensorBackend.mse(o0, y_id)?
        let loss0 = bml.torch.TensorBackend.read_f64_vec(loss0_id)?[0]
        bml.torch.TensorBackend.backward(loss0_id)?
        bml.torch.TensorBackend.adamw_step_group(params.view_of(), lr, 0.9f64, 0.999f64, 1.0e-8f64, wd)?
        bml.torch.TensorBackend.truncate_tape(mark)

        let h1 = bml.torch.TensorBackend.silu(bml.llm.LoraAdapter.forward_layer(adapter, l0, x_id, .Train, 1u64)?)?
        let o1 = bml.llm.LoraAdapter.forward_layer(adapter, l1, h1, .Train, 1u64)?
        let loss1_id = bml.torch.TensorBackend.mse(o1, y_id)?
        let loss1 = bml.torch.TensorBackend.read_f64_vec(loss1_id)?[0]
        bml.torch.TensorBackend.backward(loss1_id)?
        bml.torch.TensorBackend.adamw_step_group(params.view_of(), lr, 0.9f64, 0.999f64, 1.0e-8f64, wd)?
        bml.torch.TensorBackend.truncate_tape(mark)

        let w0_after = bml.torch.TensorBackend.read_f64_vec(adapter.layers[0].base_weight)?
        let w1_after = bml.torch.TensorBackend.read_f64_vec(adapter.layers[1].base_weight)?
        let base_frozen_ok: u64 = if w0_after == w0_v && w1_after == w1_v { 1u64 } else { 0u64 }

        let la0 = bml.array.Array.from_vec_f64(6u64, rank, bml.torch.TensorBackend.read_f64_vec(adapter.layers[0].lora_a)?)?
        let lb0 = bml.array.Array.from_vec_f64(rank, 4u64, bml.torch.TensorBackend.read_f64_vec(adapter.layers[0].lora_b)?)?

        let hu = bml.torch.TensorBackend.silu(bml.llm.LoraAdapter.forward_layer(adapter, l0, x_id, .Eval, 0u64)?)?
        let ou = bml.llm.LoraAdapter.forward_layer(adapter, l1, hu, .Eval, 0u64)?
        let unmerged_out = bml.array.Array.from_vec_f64(3u64, 3u64, bml.torch.TensorBackend.read_f64_vec(ou)?)?
        bml.torch.TensorBackend.truncate_tape(mark)

        bml.llm.LoraAdapter.merge_into_base(mut adapter)?
        let hm = bml.torch.TensorBackend.silu(bml.llm.LoraAdapter.forward_layer(adapter, l0, x_id, .Eval, 0u64)?)?
        let om = bml.llm.LoraAdapter.forward_layer(adapter, l1, hm, .Eval, 0u64)?
        let merged_out = bml.array.Array.from_vec_f64(3u64, 3u64, bml.torch.TensorBackend.read_f64_vec(om)?)?
        bml.torch.TensorBackend.truncate_tape(mark)

        (init_out, loss0, loss1, unmerged_out, merged_out, la0, lb0, base_frozen_ok)
    }
}

pub fn jstr(s: str) -> str {
    std.json.encode<str>(s)
}

pub fn jraw(s: str) -> str {
    s.clone()
}

priv fn jnd_rec(vals: [f64], dims: [u64], depth: u64, offset: u64) -> str {
    let n = dims[depth]
    if depth + 1 == dims.len() {
        let out = "["
        for i in 0..n {
            if i > 0 { out.push(", ") }
            out.push(jf64(vals[offset + i]))
        }
        out.push("]")
        return out
    }
    let stride: u64 = 1
    for k in (depth + 1)..dims.len() {
        stride *= dims[k]
    }
    let out = "["
    for i in 0..n {
        if i > 0 { out.push(", ") }
        out.push(jnd_rec(vals, dims, depth + 1, offset + i * stride))
    }
    out.push("]")
    out
}

pub fn jtensor_nd(s: bml.torch.Session, id: u64) -> str {
    let sh = bml.torch.Session.shape_nd(s, id) ?? bml.torch.TensorShape { dims: [1, 1] }
    let vals = bml.torch.Session.tensor_vec(s, id) ?? [0.0]
    jnd_rec(vals, sh.dims, 0, 0)
}

pub fn jgrad_nd(s: bml.torch.Session, id: u64) -> str {
    let sh = bml.torch.Session.shape_nd(s, id) ?? bml.torch.TensorShape { dims: [1, 1] }
    let vals = bml.torch.Session.grad_vec(s, id) ?? [0.0]
    jnd_rec(vals, sh.dims, 0, 0)
}

pub fn jndarray(a: bml.array.NdArray) -> str {
    let sh = a.shape()
    let vals = a.to_f64_vec()
    if sh.len() == 0 {
        return jf64(if vals.len() > 0 { vals[0] } else { 0.0 })
    }
    jnd_rec(vals, sh, 0, 0)
}

pub fn jmat_u64(m: Vec<Vec<u64>>) -> str {
    let out = "["
    for i in 0..m.len() {
        if i > 0 { out.push(", ") }
        out.push(jvec_u64(m[i].clone()))
    }
    out.push("]")
    out
}

pub fn jimage(img: bml.vision.ImageTensor) -> str {
    jnd_rec(img.data, [img.channels, img.height, img.width], 0, 0)
}

pub fn ji64(x: i64) -> str {
    let out = ""
    std.text.push_i64(mut out, x)
    out
}

pub fn ju64(x: u64) -> str {
    let out = ""
    std.text.push_u64(mut out, x)
    out
}

pub fn col_f64_vec(c: bml.frame.Column) -> bml.array.Vector fails { bml.core.Error } {
    let vals: Vec<f64> = []
    for i in 0..c.len() {
        if c.is_null(i)? { vals.push(0.0) } else { vals.push(c.get_number(i)?) }
    }
    bml.array.Vector.from_f64(vals)
}

pub fn col_i64_vec(c: bml.frame.Column) -> bml.array.Vector fails { bml.core.Error } {
    let vals: Vec<f64> = []
    for i in 0..c.len() {
        if c.is_null(i)? { vals.push(0.0) } else { vals.push(c.get_i64(i)?.to_f64()) }
    }
    bml.array.Vector.from_f64(vals)
}

pub fn col_str_join(c: bml.frame.Column, sep: str) -> str fails { bml.core.Error } {
    let out = ""
    for i in 0..c.len() {
        if i > 0 { out.push(sep) }
        if !c.is_null(i)? { out.push(c.get_str(i)?) }
    }
    out
}

pub fn col_bool_join(c: bml.frame.Column, sep: str) -> str fails { bml.core.Error } {
    let out = ""
    for i in 0..c.len() {
        if i > 0 { out.push(sep) }
        if !c.is_null(i)? {
            if c.get_bool(i)? { out.push("true") } else { out.push("false") }
        }
    }
    out
}

pub fn col_mask(c: bml.frame.Column) -> str fails { bml.core.Error } {
    let out = ""
    for i in 0..c.len() {
        if i > 0 { out.push("|") }
        if c.is_null(i)? { out.push("0") } else { out.push("1") }
    }
    out
}

pub fn jvec_f64(v: bml.array.Vector) -> str {
    let out = "["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        out.push(jf64(v.get(i) ?? 0.0))
    }
    out.push("]")
    out
}

pub fn jvec_u32(v: Vec<u32>) -> str {
    let out = "["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        std.text.push_u64(mut out, v[i].to_u64())
    }
    out.push("]")
    out
}

pub fn jvec_u64(v: Vec<u64>) -> str {
    let out = "["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        std.text.push_u64(mut out, v[i])
    }
    out.push("]")
    out
}

pub fn jvec_i64(v: bml.array.Vector) -> str {
    let out = "["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        std.text.push_i64(mut out, (v.get(i) ?? 0.0).to_i64())
    }
    out.push("]")
    out
}

pub fn jcolumn_f64(v: bml.array.Vector) -> str {
    let out = "["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        out.push("[")
        out.push(jf64(v.get(i) ?? 0.0))
        out.push("]")
    }
    out.push("]")
    out
}

pub fn jrow_matrix_f64(v: bml.array.Vector) -> str {
    let out = "[["
    for i in 0..v.len() {
        if i > 0 { out.push(", ") }
        out.push(jf64(v.get(i) ?? 0.0))
    }
    out.push("]]")
    out
}

pub fn jsingleton_f64(x: f64) -> str {
    let out = "["
    out.push(jf64(x))
    out.push("]")
    out
}

pub fn jarray(a: bml.array.Array) -> str {
    let out = "["
    for i in 0..a.rows() {
        if i > 0 { out.push(", ") }
        out.push("[")
        for j in 0..a.cols() {
            if j > 0 { out.push(", ") }
            out.push(jf64(a.get(i, j) ?? 0.0))
        }
        out.push("]")
    }
    out.push("]")
    out
}

pub fn case_ok(id: str, outputs_json: str) -> str {
    let out = "{\"id\":\""
    out.push(id)
    out.push("\",\"status\":\"ok\",\"outputs\":")
    out.push(outputs_json)
    out.push("}")
    out
}

pub fn case_error(id: str, variant: str) -> str {
    let out = "{\"id\":\""
    out.push(id)
    out.push("\",\"status\":\"error\",\"error_category\":\"")
    out.push(variant)
    out.push("\",\"error\":\"")
    out.push(variant)
    out.push("\"}")
    out
}

/// Variant name of a `bml.core.Error`, reported in the cassette `error` field.
pub fn error_variant(e: bml.core.Error) -> str {
    match e {
        .ShapeMismatch { .. } => "ShapeMismatch"
        .DimensionMismatch { .. } => "DimensionMismatch"
        .BroadcastMismatch { .. } => "BroadcastMismatch"
        .InvalidShape { .. } => "InvalidShape"
        .InvalidConfig { .. } => "InvalidConfig"
        .IndexOutOfBounds { .. } => "IndexOutOfBounds"
        .NonFinite { .. } => "NonFinite"
        .Singular { .. } => "Singular"
        .NoConvergence { .. } => "NoConvergence"
        .InvalidLabels => "InvalidLabels"
        .UnsupportedMulticlass => "UnsupportedMulticlass"
        .EmptyInput => "EmptyInput"
        .InvalidFormat => "InvalidFormat"
        .ChecksumMismatch => "ChecksumMismatch"
    }
}

/// All cassette IDs emitted by this build, in fixture order.
pub fn case_ids() -> Vec<str> {
    let ids: Vec<str> = []
'''

FOOTER_MAIN = r'''
pub fn main() -> u8 {
    provide { std.sys.Host } {
        let outcome = try {
            let args = std.os.args()
            let path = if args.len() > 1 { args[1] } else { "stage1-actual.json" }
            let json = all_cases_json()
            std.sys.Fs.write(path, std.bytes.of_str(json))?
            let message = "wrote ${json.len()} bytes to $path\n"
            std.sys.Stdio.write_out(std.bytes.of_str(message))?
            0u8
        } catch {
            std.sys.IoError { .. } => {
                std.sys.Stdio.write_out(std.bytes.of_str("conformance: I/O error\n")) ?? ()
                2u8
            }
        }
        outcome
    }
}
'''


def main() -> int:
    fixtures: list[dict[str, Any]] = []
    for mod in MODULES:
        for path in sorted((FIXTURES / mod).glob("*.json")):
            fixtures.append(json.loads(path.read_text(encoding="utf-8")))

    parts = [HEADER]
    ids = []
    for fx in fixtures:
        fid = fx["id"]
        ids.append(fid)
        parts.append(f'    ids.push("{fid}")\n')
    parts.append("    ids\n}\n\n")

    cases: list[tuple[str, str]] = []
    for fx in fixtures:
        fid = fx["id"]
        code = emit_case(fx)
        fn_name = code.split("(", 1)[0].split()[-1]
        parts.append(code)
        parts.append("\n")
        if " fails { bml.core.Error } {" in code.split("\n", 1)[0]:
            safe_name = "safe_" + fn_name
            parts.append(
                f'priv fn {safe_name}() -> str {{\n'
                f'    try {{ {fn_name}()? }} catch {{ e => case_error("{fid}", error_variant(e)) }}\n'
                f"}}\n\n"
            )
            cases.append((fid, safe_name))
        else:
            parts.append("\n")
            cases.append((fid, fn_name))

    all_lines = ["pub fn all_cases_json() -> str {", "    let cases: Vec<str> = []"]
    for _, safe in cases:
        all_lines.append(f"    cases.push({safe}())")
    all_lines += [
        "    let out = \"{\\\"schema\\\":\\\"bml.conformance.v2\\\",\\\"cases\\\":[\"",
        "    out.push(std.text.join(cases, \",\"))",
        "    out.push(\"]}\")",
        "    out",
        "}",
        "",
    ]
    parts.append("\n".join(all_lines))
    parts.append(FOOTER_MAIN)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(parts), encoding="utf-8", newline="\n")
    print(f"wrote {OUT} with {len(fixtures)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
