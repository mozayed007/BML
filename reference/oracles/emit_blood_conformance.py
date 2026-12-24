#!/usr/bin/env python3
"""Emit packages/conformance/generated_cases.blood from the pinned Stage 1 cassettes.

This is dev-only code generation. The emitted Blood program embeds exact cassette inputs
and computes outputs with Blood packages only; it never calls Python.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "reference" / "fixtures"
OUT = ROOT / "packages" / "conformance" / "generated_cases.blood"
MODULES = ["array", "preprocessing", "linear", "logistic", "metrics", "selection", "pipeline", "linalg", "sci", "torch", "frame", "ml", "statsmodels", "vision", "audio"]


def flit(x: float, dtype: str) -> str:
    text = repr(float(x))
    if text in ("nan", "inf", "-inf"):
        raise ValueError(f"non-finite fixture value {x}")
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
    raise ValueError(f"unsupported torch tensor shape {shape}")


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
        if op == "ndarray_broadcast_3d":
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
        lines.append("let inv = fitted.inverse_transform(transformed.clone())?")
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
        lines.append(f"let fitted = model.fit({x}.clone(), {y}.clone())?")
        lines.append("let coef = fitted.coefficients()")
        lines.append("let intercept = fitted.intercept()")
        lines.append(f"let predict = fitted.predict({x}.clone())?")
        lines.append(f"let score = fitted.score({x}.clone(), {y}.clone())?")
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
        lines.append(f"let fitted = model.fit({x}.clone(), {y}.clone())?")
        lines.append("let classes = fitted.classes()")
        lines.append("let coef = fitted.coefficients()")
        lines.append("let intercept = fitted.intercept()")
        lines.append(f"let decision = fitted.decision_function({x}.clone())?")
        lines.append(f"let proba = fitted.predict_proba({x}.clone())?")
        lines.append(f"let predict = fitted.predict({x}.clone())?")
        lines.append(f"let score = fitted.score({x}.clone(), {y}.clone())?")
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
        lines.append(f"let score = bml.ml.{fn}({yt}.clone(), {yp}.clone())?")
        outputs.append(("score", "score", "jf64"))
    elif module == "selection":
        x, y = v["X"], v["y"]
        ts = flit(float(opts.get("test_size", 0.25)), "f64")
        sh = "true" if opts.get("shuffle", False) else "false"
        lines.append(f"let split = bml.ml.train_test_split({x}.clone(), {y}.clone(), {ts}, {sh}, 0u64)?")
        outputs += [
            ("X_train", "split.x_train", "jarray"),
            ("X_test", "split.x_test", "jarray"),
            ("y_train", "split.y_train", "jvec_i64"),
            ("y_test", "split.y_test", "jvec_i64"),
        ]
    elif module == "pipeline":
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
            lines.append(f"let fp_before = pipe.fit({xt}.clone(), {yt}.clone())?")
            lines.append("let before_pred = fp_before.predict(" + xe + ".clone())?")
            lines.append("let bytes = fp_before.to_bytes()")
            lines.append("let fp = bml.ml.FittedPipeline.from_bytes(bytes)?")
            lines.append(f"let predict = fp.predict({xe}.clone())?")
            lines.append("let identical = predict.len() == before_pred.len()")
            lines.append("for i in 0..predict.len() {")
            lines.append("    if std.f64.to_bits(predict.get(i)?) != std.f64.to_bits(before_pred.get(i)?) { identical = false }")
            lines.append("}")
            lines.append("if !identical { fail bml.core.Error.InvalidConfig { code: 900 } }")
            lines.append("let scaler_mean = fp.scaler_mean()?")
            lines.append("let scaler_scale = fp.scaler_scale()?")
            lines.append("let coef = fp.coefficients()?")
            lines.append("let intercept = fp.intercept()?")
            lines.append(f"let decision = fp.decision_function({xe}.clone())?")
            lines.append(f"let proba = fp.predict_proba({xe}.clone())?")
            lines.append(f"let score = fp.score({xe}.clone(), {ye}.clone())?")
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
            lines.append(f"let fp_before = pipe.fit({xt}.clone(), {yt}.clone())?")
            lines.append("let before_pred = fp_before.predict(" + xe + ".clone())?")
            lines.append("let bytes = fp_before.to_bytes()")
            lines.append("let fp = bml.ml.FittedPipeline.from_bytes(bytes)?")
            lines.append(f"let predict = fp.predict({xe}.clone())?")
            lines.append("let identical = predict.len() == before_pred.len()")
            lines.append("for i in 0..predict.len() {")
            lines.append("    if std.f64.to_bits(predict.get(i)?) != std.f64.to_bits(before_pred.get(i)?) { identical = false }")
            lines.append("}")
            lines.append("if !identical { fail bml.core.Error.InvalidConfig { code: 900 } }")
            lines.append("let scaler_mean = fp.scaler_mean()?")
            lines.append("let scaler_scale = fp.scaler_scale()?")
            lines.append("let coef = fp.coefficients()?")
            lines.append("let intercept = fp.intercept()?")
            lines.append(f"let score = fp.score({xe}.clone(), {ye}.clone())?")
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
            lines.append("let csum = ca.add(cb.clone())?")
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
            lines.append(f"let bins = bml.sci.fft({v['v']}.clone())?")
            lines.append("let re_vals: Vec<f64> = []")
            lines.append("let im_vals: Vec<f64> = []")
            lines.append("for z in bins.clone() { re_vals.push(z.re); im_vals.push(z.im) }")
            lines.append("let rre_vals: Vec<f64> = []")
            lines.append("let rim_vals: Vec<f64> = []")
            lines.append(f"for k in 0..{n_rfft}u64 {{ rre_vals.push(bins[k].re); rim_vals.push(bins[k].im) }}")
            lines.append("let fft_re = bml.array.Vector.from_f64(re_vals)")
            lines.append("let fft_im = bml.array.Vector.from_f64(im_vals)")
            lines.append("let rfft_re = bml.array.Vector.from_f64(rre_vals)")
            lines.append("let rfft_im = bml.array.Vector.from_f64(rim_vals)")
            lines.append(f"let magnitudes = bml.sci.fft_magnitudes({v['v']}.clone())?")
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
            lines.append("let fwd = bml.sci.fft_complex(cz.clone())?")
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
            lines.append(f"let integral = bml.sci.integrate_trapezoid({v['x']}.clone(), {v['y']}.clone())?")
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
            lines.append("let sqe = bml.sci.squareform(pe.clone())?")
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
        else:
            raise ValueError(f"unsupported sci operation {op}")
    elif module == "torch":
        lines.append("let s = bml.torch.Session.new()")
        if op in ("add", "sub", "mul", "matmul"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['b']}.clone())?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id, b_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("relu", "sigmoid", "tanh", "softmax_rows"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("mse", "bce_with_logits"):
            k1, k2 = ("pred", "target") if op == "mse" else ("logits", "target")
            lines.append(f"let p_id = bml.torch.Session.leaf(mut s, {v[k1]}.clone())?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v[k2]}.clone())?")
            lines.append(f"let loss_id = bml.torch.{op}(mut s, p_id, t_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            outputs.append(("loss", "loss", "jf64"))
        elif op == "backward_chain":
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['b']}.clone())?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']}.clone())?")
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
            lines.append(f"let A_id = bml.torch.Session.leaf(mut s, {v['A']}.clone())?")
            lines.append(f"let W_id = bml.torch.Session.leaf(mut s, {v['W']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['bias']}.clone())?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']}.clone())?")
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
            lines.append(f"let logits_id = bml.torch.Session.leaf(mut s, {v['logits']}.clone())?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']}.clone())?")
            lines.append("let sm_id = bml.torch.softmax_rows(mut s, logits_id)?")
            lines.append("let loss_id = bml.torch.mse(mut s, sm_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_logits = bml.torch.Session.grad(s, logits_id)?")
            outputs += [("loss", "loss", "jf64"), ("grad_logits", "grad_logits", "jarray")]
        elif op == "mlp_forward_backward":
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']}.clone())?")
            lines.append(f"let w1_id = bml.torch.Session.param(mut s, {v['W1']}.clone())?")
            lines.append(f"let b1_id = bml.torch.Session.param(mut s, {v['B1']}.clone())?")
            lines.append(f"let w2_id = bml.torch.Session.param(mut s, {v['W2']}.clone())?")
            lines.append(f"let b2_id = bml.torch.Session.param(mut s, {v['B2']}.clone())?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['target']}.clone())?")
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
            lines.append(f"let x_id = bml.torch.Session.leaf(mut s, {v['X']}.clone())?")
            lines.append(f"let w_id = bml.torch.Session.param(mut s, {v['W']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.param(mut s, {v['bias']}.clone())?")
            lines.append("let layer = bml.torch.Linear { weight: w_id, bias: b_id, in_features: 3u64, out_features: 2u64 }")
            lines.append("let out_id = bml.torch.Linear.forward(layer, mut s, x_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("sgd_two_steps", "adam_two_steps", "rmsprop_two_steps", "adagrad_two_steps"):
            lines.append(f"let w_id = bml.torch.Session.param(mut s, {v['W0']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.param(mut s, {v['b0']}.clone())?")
            lines.append("let params: Vec<u64> = []")
            lines.append("params.push(w_id)")
            lines.append("params.push(b_id)")
            if op == "sgd_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                mom = flit(float(opts["momentum"]), "f64")
                wd = flit(float(opts["weight_decay"]), "f64")
                lines.append(f"let opt = bml.torch.Sgd {{ lr: {lr}, momentum: {mom}, weight_decay: {wd} }}")
                lines.append("let state = bml.torch.Sgd.init(opt, s, params.clone())")
            elif op == "adam_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                b1 = flit(float(opts["beta1"]), "f64")
                b2 = flit(float(opts["beta2"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                wd = flit(float(opts["weight_decay"]), "f64")
                lines.append(f"let opt = bml.torch.Adam {{ lr: {lr}, beta1: {b1}, beta2: {b2}, eps: {eps}, weight_decay: {wd} }}")
                lines.append("let state = bml.torch.Adam.init(opt, s, params.clone())")
            elif op == "rmsprop_two_steps":
                lr = flit(float(opts["lr"]), "f64")
                alpha = flit(float(opts["alpha"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                lines.append(f"let opt = bml.torch.Rmsprop {{ lr: {lr}, alpha: {alpha}, eps: {eps}, weight_decay: 0.0f64 }}")
                lines.append("let state = bml.torch.Rmsprop.init(opt, s, params.clone())")
            else:
                lr = flit(float(opts["lr"]), "f64")
                eps = flit(float(opts["eps"]), "f64")
                lines.append(f"let opt = bml.torch.Adagrad {{ lr: {lr}, eps: {eps}, weight_decay: 0.0f64 }}")
                lines.append("let state = bml.torch.Adagrad.init(opt, s, params.clone())")
            lines.append("for _ in 0..2u64 {")
            lines.append(f"    let x_id = bml.torch.Session.leaf(mut s, {v['X']}.clone())?")
            lines.append(f"    let y_id = bml.torch.Session.leaf(mut s, {v['y']}.clone())?")
            lines.append("    let prod_id = bml.torch.matmul(mut s, x_id, w_id)?")
            lines.append("    let pred_id = bml.torch.add(mut s, prod_id, b_id)?")
            lines.append("    let loss_id = bml.torch.mse(mut s, pred_id, y_id)?")
            lines.append("    bml.torch.Session.backward(mut s, loss_id)?")
            if op == "sgd_two_steps":
                lines.append("    bml.torch.Sgd.step(opt, mut s, params.clone(), mut state)?")
            elif op == "adam_two_steps":
                lines.append("    bml.torch.Adam.step(opt, mut s, params.clone(), mut state)?")
            elif op == "rmsprop_two_steps":
                lines.append("    bml.torch.Rmsprop.step(opt, mut s, params.clone(), mut state)?")
            else:
                lines.append("    bml.torch.Adagrad.step(opt, mut s, params.clone(), mut state)?")
            lines.append("    bml.torch.Session.zero_grad(mut s)")
            lines.append("}")
            lines.append("let W_final = bml.torch.Session.tensor(s, w_id)?")
            lines.append("let b_final = bml.torch.Session.tensor(s, b_id)?")
            lines.append("let x_final = bml.torch.Session.leaf(mut s, " + v["X"] + ".clone())?")
            lines.append("let y_final = bml.torch.Session.leaf(mut s, " + v["y"] + ".clone())?")
            lines.append("let prod_final = bml.torch.matmul(mut s, x_final, w_id)?")
            lines.append("let pred_final = bml.torch.add(mut s, prod_final, b_id)?")
            lines.append("let loss_final_id = bml.torch.mse(mut s, pred_final, y_final)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_final_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            outputs += [("W", "W_final", "jarray"), ("b", "b_final", "jarray"), ("loss", "loss", "jf64")]
        elif op in ("exp", "log", "sqrt", "neg", "abs"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "power":
            exponent = flit(float(opts["exponent"]), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.power(mut s, a_id, {exponent})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "clamp":
            lo = flit(float(opts["lo"]), "f64")
            hi = flit(float(opts["hi"]), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.clamp(mut s, a_id, {lo}, {hi})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "div":
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['b']}.clone())?")
            lines.append("let out_id = bml.torch.div(mut s, a_id, b_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("sum_all", "mean_all", "sum_axis0", "mean_axis0", "sum_axis1", "mean_axis1", "transpose"):
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "reshape":
            r = int(opts["rows"]); c = int(opts["cols"])
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.reshape(mut s, a_id, {r}u64, {c}u64)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op in ("slice_rows", "slice_cols"):
            st = int(opts["start"]); en = int(opts["end"])
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.{op}(mut s, a_id, {st}u64, {en}u64)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "get_elem":
            r = int(opts["row"]); c = int(opts["col"])
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.get_elem(mut s, a_id, {r}u64, {c}u64)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "set_elem":
            r = int(opts["row"]); c = int(opts["col"]); val = flit(float(opts["value"]), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let v_id = bml.torch.Session.leaf(mut s, bml.array.Array.from_f64(1u64, 1u64, [{val}])?)?")
            lines.append(f"let out_id = bml.torch.set_elem(mut s, a_id, {r}u64, {c}u64, v_id)?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "cross_entropy_logits":
            lines.append(f"let z_id = bml.torch.Session.param(mut s, {v['logits']}.clone())?")
            lines.append(f"let t_id = bml.torch.Session.leaf(mut s, {v['targets']}.clone())?")
            lines.append("let loss_id = bml.torch.cross_entropy_logits(mut s, z_id, t_id)?")
            lines.append("bml.torch.Session.backward(mut s, loss_id)?")
            lines.append("let lv = bml.torch.Session.tensor(s, loss_id)?")
            lines.append("let loss = lv.get(0u64, 0u64)?")
            lines.append("let grad_logits = bml.torch.Session.grad(s, z_id)?")
            outputs += [("loss", "loss", "jf64"), ("grad_logits", "grad_logits", "jarray")]
        elif op == "layer_norm":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let out_id = bml.torch.layer_norm(mut s, a_id, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "layer_norm_affine":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let g_id = bml.torch.Session.leaf(mut s, {v['gamma']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['beta']}.clone())?")
            lines.append(f"let out_id = bml.torch.layer_norm_affine(mut s, a_id, g_id, b_id, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "batch_norm_train":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let g_id = bml.torch.Session.leaf(mut s, {v['gamma']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['beta']}.clone())?")
            lines.append(f"let out_id = bml.torch.batch_norm_train(mut s, a_id, g_id, b_id, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "batch_norm_infer":
            eps = flit(float(opts.get("eps", 1e-5)), "f64")
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let g_id = bml.torch.Session.leaf(mut s, {v['gamma']}.clone())?")
            lines.append(f"let b_id = bml.torch.Session.leaf(mut s, {v['beta']}.clone())?")
            lines.append(f"let m_id = bml.torch.Session.leaf(mut s, {v['mean']}.clone())?")
            lines.append(f"let v_id2 = bml.torch.Session.leaf(mut s, {v['var']}.clone())?")
            lines.append(f"let out_id = bml.torch.batch_norm_infer(mut s, a_id, g_id, b_id, m_id, v_id2, {eps})?")
            lines.append("let out = bml.torch.Session.tensor(s, out_id)?")
            outputs.append(("out", "out", "jarray"))
        elif op == "dropout_with_mask":
            lines.append(f"let a_id = bml.torch.Session.leaf(mut s, {v['a']}.clone())?")
            lines.append(f"let m_id = bml.torch.Session.leaf(mut s, {v['mask']}.clone())?")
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
            mask_expr = "bml.torch.AttentionMask.Causal" if opts.get("causal", False) else "bml.torch.AttentionMask.None"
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
        else:
            raise ValueError(f"unsupported torch operation {op}")
    elif module == "statsmodels":
        ai = "true" if opts.get("add_intercept", True) else "false"
        if op == "diagnostics_influence":
            lines.append(f"let ols = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}.clone(), {v['y']})?")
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
            lines.append(f"let ols = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}.clone(), {v['y']})?")
            lines.append("let resid = ols.residuals()")
            lines.append("let dw = bml.statsmodels.durbin_watson(resid.clone())?")
            lines.append("let jb = bml.statsmodels.jarque_bera(resid.clone())?")
            lines.append(f"let bp = bml.statsmodels.breusch_pagan(resid, {v['X']}.clone(), {ai})?")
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
            lines.append(f"let ols = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}.clone(), {v['y']})?")
            lines.append("let resid = ols.residuals()")
            lines.append(f"let n_r = {v['X']}.rows()")
            lines.append(f"let p_c = {v['X']}.cols()")
            lines.append("let d_vals: Vec<f64> = []")
            lines.append("for i in 0..n_r {")
            lines.append("    d_vals.push(1.0f64)")
            lines.append(f"    for j in 0..p_c {{ d_vals.push({v['X']}.get(i, j)?) }}")
            lines.append("}")
            lines.append("let design = bml.array.Array.from_f64(n_r, p_c + 1u64, d_vals)?")
            lines.append("let hc0_cov = bml.statsmodels.hc_covariance(resid.clone(), design.clone(), bml.statsmodels.HcKind.Hc0)?")
            lines.append("let hc3_cov = bml.statsmodels.hc_covariance(resid.clone(), design.clone(), bml.statsmodels.HcKind.Hc3)?")
            lines.append("let hc0_bse = bml.statsmodels.hc_bse(resid.clone(), design.clone(), bml.statsmodels.HcKind.Hc0)?")
            lines.append("let hc1_bse = bml.statsmodels.hc_bse(resid.clone(), design.clone(), bml.statsmodels.HcKind.Hc1)?")
            lines.append("let hc2_bse = bml.statsmodels.hc_bse(resid.clone(), design.clone(), bml.statsmodels.HcKind.Hc2)?")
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
            lines.append(f"let ses = bml.statsmodels.SimpleExpSmoothing.fit_fixed(bml.statsmodels.SimpleExpSmoothing {{}}, {v['y']}.clone(), {sa})?")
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
            lines.append(f"let acf_v = bml.statsmodels.acf({v['y']}.clone(), {nl}u64)?")
            lines.append(f"let pacf_v = bml.statsmodels.pacf({v['y']}.clone(), {nl}u64)?")
            lines.append(f"let lb = bml.statsmodels.ljung_box({v['y']}, {lbl}u64)?")
            outputs += [
                ("acf", "acf_v", "jvec_f64"),
                ("pacf", "pacf_v", "jvec_f64"),
                ("lb_stat", "lb.statistics()", "jvec_f64"),
                ("lb_pvalue", "lb.pvalues()", "jvec_f64"),
            ]
        elif op == "adfuller":
            lg = int(opts["lags"])
            lines.append(f"let adf_c = bml.statsmodels.adfuller({v['y']}.clone(), {lg}u64, bml.statsmodels.ArTrend.Constant)?")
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
        else:
            if op == "ols":
                lines.append(f"let fitted = bml.statsmodels.Ols.fit(bml.statsmodels.Ols {{ add_intercept: {ai} }}, {v['X']}.clone(), {v['y']}.clone())?")
            elif op == "wls":
                lines.append(f"let fitted = bml.statsmodels.Wls.fit(bml.statsmodels.Wls {{ add_intercept: {ai} }}, {v['X']}.clone(), {v['y']}.clone(), {v['weights']}.clone())?")
            elif op == "gls":
                lines.append(f"let fitted = bml.statsmodels.Gls.fit(bml.statsmodels.Gls {{ add_intercept: {ai} }}, {v['X']}.clone(), {v['y']}.clone(), {v['sigma']}.clone())?")
            elif op == "logit":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                lines.append(f"let fitted = bml.statsmodels.Logit.fit(bml.statsmodels.Logit {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol} }}, {v['X']}.clone(), {v['y']}.clone())?")
            elif op == "poisson":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                lines.append(f"let fitted = bml.statsmodels.Poisson.fit(bml.statsmodels.Poisson {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol} }}, {v['X']}.clone(), {v['y']}.clone())?")
            elif op == "probit":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 100))
                lines.append(f"let fitted = bml.statsmodels.Probit.fit(bml.statsmodels.Probit {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol} }}, {v['X']}.clone(), {v['y']}.clone())?")
            elif op == "negative_binomial":
                tol = flit(float(opts.get("tol", 1e-9)), "f64")
                mi = int(opts.get("max_iter", 200))
                alpha_nb = flit(float(opts.get("alpha", 1.0)), "f64")
                lines.append(
                    f"let fitted = bml.statsmodels.NegativeBinomial.fit(bml.statsmodels.NegativeBinomial {{ add_intercept: {ai}, max_iter: {mi}u64, tol: {tol}, alpha: {alpha_nb} }}, {v['X']}.clone(), {v['y']}.clone())?"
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
                    lines.append(f"let fitted = bml.statsmodels.Glm.fit(model, {v['X']}.clone(), {v['y']}.clone())?")
                else:
                    off_expr = f"{v['offset']}.clone()" if "offset" in v else "bml.array.Vector.from_f64([])"
                    exp_expr = f"{v['exposure']}.clone()" if "exposure" in v else "bml.array.Vector.from_f64([])"
                    lines.append(f"let fitted = bml.statsmodels.Glm.fit_offset(model, {v['X']}.clone(), {v['y']}.clone(), {off_expr}, {exp_expr})?")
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
            lines.append(f"let fitted = model.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
            lines.append(f"let score = fitted.score({v['X_eval']}.clone(), {v['y_eval']}.clone())?")
            outputs += [("classes", "classes", "jvec_i64"), ("predict_proba", "proba", "jarray"), ("predict", "predict", "jvec_i64"), ("score", "score", "jf64")]
        elif op == "knn_regressor":
            k = int(opts["k"])
            lines.append(f"let model = bml.ml.KNeighborsRegressor {{ k: {k}u64 }}")
            lines.append(f"let fitted = model.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
            lines.append(f"let score = fitted.score({v['X_eval']}.clone(), {v['y_eval']}.clone())?")
            outputs += [("predict", "predict", "jvec_f64"), ("score", "score", "jf64")]
        elif op == "gaussian_nb":
            vs = flit(float(opts.get("var_smoothing", 1e-9)), "f64")
            lines.append(f"let model = bml.ml.GaussianNB {{ var_smoothing: {vs} }}")
            lines.append(f"let fitted = model.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append("let classes = fitted.classes()")
            lines.append("let theta = fitted.theta()?")
            lines.append("let var = fitted.var()?")
            lines.append("let class_prior = fitted.class_prior()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
            lines.append(f"let score = fitted.score({v['X_eval']}.clone(), {v['y_eval']}.clone())?")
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
            lines.append(f"let fitted = model.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append("let classes = fitted.classes()")
            lines.append("let feature_log_prob = fitted.feature_log_prob()?")
            lines.append("let class_log_prior = fitted.class_log_prior()")
            lines.append(f"let proba = fitted.predict_proba({v['X_eval']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
            lines.append(f"let score = fitted.score({v['X_eval']}.clone(), {v['y_eval']}.clone())?")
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
            lines.append(f"let fitted = model.fit({v['X']}.clone())?")
            lines.append("let mean = fitted.mean()")
            lines.append("let components = fitted.components()?")
            lines.append("let explained_variance = fitted.explained_variance()")
            lines.append("let explained_variance_ratio = fitted.explained_variance_ratio()")
            lines.append(f"let z = fitted.transform({v['X']}.clone())?")
            lines.append("let inv = fitted.inverse_transform(z.clone())?")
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
            lines.append(f"let fitted = model.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append("let classes = fitted.classes()")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
            lines.append(f"let score = fitted.score({v['X_eval']}.clone(), {v['y_eval']}.clone())?")
            lines.append("let depth = fitted.depth().to_i64()")
            lines.append("let n_leaves = fitted.n_leaves().to_i64()")
            outputs += [("classes", "classes", "jvec_i64"), ("predict", "predict", "jvec_i64"), ("score", "score", "jf64"), ("depth", "depth", "ji64"), ("n_leaves", "n_leaves", "ji64")]
        elif op == "decision_tree_regressor":
            lines.append("let model = bml.ml.DecisionTreeRegressor { max_depth: 2u64, min_samples_split: 2u64, min_samples_leaf: 1u64 }")
            lines.append(f"let fitted = model.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
            lines.append(f"let score = fitted.score({v['X_eval']}.clone(), {v['y_eval']}.clone())?")
            lines.append("let depth = fitted.depth().to_i64()")
            lines.append("let n_leaves = fitted.n_leaves().to_i64()")
            outputs += [("predict", "predict", "jvec_f64"), ("score", "score", "jf64"), ("depth", "depth", "ji64"), ("n_leaves", "n_leaves", "ji64")]
        elif op == "kfold":
            ns = int(opts.get("n_splits", 5))
            sh = "true" if opts.get("shuffle", False) else "false"
            lines.append(f"let model = bml.ml.KFold {{ n_splits: {ns}u64, shuffle: {sh}, seed: 0u64 }}")
            lines.append("let folds = bml.ml.KFold.split(model, 10u64)?")
            for i in range(ns):
                lines.append(f"let fold{i}_train = folds[{i}u64].train_indices.clone()")
                lines.append(f"let fold{i}_test = folds[{i}u64].test_indices.clone()")
                outputs.append((f"fold{i}_train", f"fold{i}_train", "jvec_u64"))
                outputs.append((f"fold{i}_test", f"fold{i}_test", "jvec_u64"))
        elif op == "prf_scores":
            lines.append(f"let b_prf = bml.ml.precision_recall_f1_score({v['yb_true']}.clone(), {v['yb_pred']}.clone(), bml.ml.Average.Binary)?")
            lines.append(f"let ma_prf = bml.ml.precision_recall_f1_score({v['ym_true']}.clone(), {v['ym_pred']}.clone(), bml.ml.Average.Macro)?")
            lines.append(f"let mi_prf = bml.ml.precision_recall_f1_score({v['ym_true']}.clone(), {v['ym_pred']}.clone(), bml.ml.Average.Micro)?")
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
            lines.append(f"let labels = bml.ml.confusion_matrix_labels({v['y_true']}.clone(), {v['y_pred']}.clone())?")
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
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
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
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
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
            lines.append(f"let decision_function = fitted.decision_function({v['X_eval']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X_eval']}.clone())?")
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
            lines.append(f"let fitted = bml.ml.VarianceThreshold.fit(bml.ml.VarianceThreshold {{ threshold: {thr} }}, {v['X']}.clone())?")
            lines.append("let variances = fitted.variances()")
            lines.append("let support_indices = fitted.support_indices()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            outputs += [("variances", "variances", "jvec_f64"), ("support_indices", "support_indices", "jvec_i64"), ("transform", "transform", "jarray")]
        elif op == "select_k_best":
            k = int(opts["k"])
            sf = "bml.ml.ScoreFunc.Chi2" if opts["score_func"] == "chi2" else "bml.ml.ScoreFunc.FClassif"
            lines.append(f"let fitted = bml.ml.SelectKBest.fit(bml.ml.SelectKBest {{ score_func: {sf}, k: {k}u64 }}, {v['X']}.clone(), {v['y']})?")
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
                f"let fitted = bml.ml.RFE.fit(bml.ml.RFE {{ estimator: bml.ml.RfeEstimator.Linear(bml.ml.LinearRegression {{}}), n_features_to_select: {nfs}u64, step: {st}u64 }}, {v['X']}.clone(), {v['y']}.clone())?"
            )
            lines.append("let support_indices = fitted.support_indices()")
            lines.append("let ranking = fitted.ranking()")
            lines.append(f"let transform = fitted.transform({v['X']}.clone())?")
            lines.append(f"let predict = fitted.predict({v['X']}.clone())?")
            lines.append(f"let score = fitted.score({v['X']}, {v['y']})?")
            outputs += [
                ("support_indices", "support_indices", "jvec_i64"),
                ("ranking", "ranking", "jvec_i64"),
                ("transform", "transform", "jarray"),
                ("predict", "predict", "jvec_f64"),
                ("score", "score", "jf64"),
            ]
        elif op == "polynomial_features":
            lines.append(f"let deg2_full = bml.ml.PolynomialFeatures.fit_transform(bml.ml.PolynomialFeatures {{ degree: 2u64, interaction_only: false, include_bias: true }}, {v['X']}.clone())?")
            lines.append(f"let deg3_inter_nobias = bml.ml.PolynomialFeatures.fit_transform(bml.ml.PolynomialFeatures {{ degree: 3u64, interaction_only: true, include_bias: false }}, {v['X']})?")
            outputs += [("deg2_full", "deg2_full", "jarray"), ("deg3_inter_nobias", "deg3_inter_nobias", "jarray")]
        elif op == "one_hot_encoder":
            lines.append(f"let f_ign = bml.ml.OneHotEncoder.fit(bml.ml.OneHotEncoder {{ handle_unknown_ignore: true, drop_first: false }}, {v['X']}.clone())?")
            lines.append(f"let full_train = f_ign.transform({v['X']}.clone())?")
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
            lines.append(f"let fitted = bml.ml.MinMaxScaler.fit(bml.ml.MinMaxScaler {{ feature_min: {fmin}, feature_max: {fmax} }}, {v['X']}.clone())?")
            lines.append("let data_min = fitted.data_min()")
            lines.append("let data_max = fitted.data_max()")
            lines.append("let scale = fitted.scale()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            lines.append("let inverse_transform = fitted.inverse_transform(transform.clone())?")
            outputs += [
                ("data_min", "data_min", "jvec_f64"),
                ("data_max", "data_max", "jvec_f64"),
                ("scale", "scale", "jvec_f64"),
                ("transform", "transform", "jarray"),
                ("inverse_transform", "inverse_transform", "jarray"),
            ]
        elif op == "robust_scaler":
            lines.append(f"let fitted = bml.ml.RobustScaler.fit(bml.ml.RobustScaler {{}}, {v['X']}.clone())?")
            lines.append("let center = fitted.center()")
            lines.append("let scale = fitted.scale()")
            lines.append(f"let transform = fitted.transform({v['X']})?")
            lines.append("let inverse_transform = fitted.inverse_transform(transform.clone())?")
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
            lines.append("let f_mean = bml.ml.SimpleImputer.fit(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.Mean }, x_nan.clone())?")
            lines.append("let mean_stats = f_mean.statistics()")
            lines.append("let mean_transform = f_mean.transform(x_nan.clone())?")
            lines.append("let f_med = bml.ml.SimpleImputer.fit(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.Median }, x_nan.clone())?")
            lines.append("let median_stats = f_med.statistics()")
            lines.append("let median_transform = f_med.transform(x_nan.clone())?")
            lines.append("let f_freq = bml.ml.SimpleImputer.fit(bml.ml.SimpleImputer { strategy: bml.ml.ImputeStrategy.MostFrequent }, x_nan.clone())?")
            lines.append("let freq_stats = f_freq.statistics()")
            lines.append("let freq_transform = f_freq.transform(x_nan.clone())?")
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
            lines.append(f"let pred_pair = fitted.predict({v['X_eval']}.clone())?")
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
                f"let fitted = bml.ml.IsotonicRegression.fit(bml.ml.IsotonicRegression {{ increasing: {inc}, has_bounds: {hb}, y_min: {ymin}, y_max: {ymax}, out_of_bounds: bml.ml.OutOfBounds.Clip }}, {v['x']}.clone(), {v['y']}.clone())?"
            )
            lines.append("let x_thresholds = fitted.x_thresholds()")
            lines.append("let y_thresholds = fitted.y_thresholds()")
            lines.append(f"let train_pred = fitted.predict({v['x']}.clone())?")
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
            lines.append(f"let pipe_cv_scores = bml.ml.cross_val_score(pipe, {v['X']}.clone(), {v['y']}.clone(), cv)?")
            lines.append(
                f"let gs = bml.ml.GridSearchCV {{ space: bml.ml.SearchSpace.RidgeAlpha {{ alphas: [{a_lit}], fit_intercept: true }}, cv, standardize: true }}"
            )
            lines.append(f"let fitted_gs = gs.fit({v['X']}.clone(), {v['y']}.clone())?")
            lines.append("let grid_cv_scores = fitted_gs.cv_scores()")
            lines.append("let best_index = fitted_gs.best_index()")
            lines.append("let best_alpha = fitted_gs.best_param_value()")
            lines.append("let best_score = fitted_gs.best_score()")
            lines.append(f"let predict = fitted_gs.predict({v['X']}.clone())?")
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
            lines.append(f"let sa_col = bml.frame.col_add_scalar(ca.clone(), {add_s})?")
            lines.append(f"let sm_col = bml.frame.col_mul_scalar(ca, {mul_s})?")
            lines.append("let add_scalar = col_f64_vec(sa_col.clone())?")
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
            lines.append("let col_div = col_f64_vec(c_div.clone())?")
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
            lines.append(f"let rs = bml.frame.rolling_sum(cv.clone(), {w}u64, {mp}u64)?")
            lines.append(f"let rm = bml.frame.rolling_mean(cv.clone(), {w}u64, {mp}u64)?")
            lines.append(f"let rsd = bml.frame.rolling_std(cv.clone(), {w}u64, {mp}u64)?")
            lines.append(f"let rmin = bml.frame.rolling_min(cv.clone(), {w}u64, {mp}u64)?")
            lines.append(f"let rmax = bml.frame.rolling_max(cv, {w}u64, {mp}u64)?")
            lines.append("let rolling_sum = col_f64_vec(rs.clone())?")
            lines.append("let rolling_mean = col_f64_vec(rm)?")
            lines.append("let rolling_std = col_f64_vec(rsd.clone())?")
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
            lines.append(f"let es = bml.frame.expanding_sum(cv.clone(), {mp}u64)?")
            lines.append(f"let em = bml.frame.expanding_mean(cv.clone(), {mp}u64)?")
            lines.append(f"let esd = bml.frame.expanding_std(cv.clone(), {mp}u64)?")
            lines.append(f"let ew1 = bml.frame.ewm_mean(cv.clone(), {alpha}, true, false, 1u64)?")
            lines.append(f"let ew2 = bml.frame.ewm_mean(cv.clone(), {alpha}, false, true, {mp}u64)?")
            lines.append(f"let ewh = bml.frame.ewm_mean_halflife(cv, {hl}, true, false, 1u64)?")
            lines.append("let expanding_sum = col_f64_vec(es.clone())?")
            lines.append("let expanding_mean = col_f64_vec(em)?")
            lines.append("let expanding_std = col_f64_vec(esd)?")
            lines.append("let expanding_valid = col_mask(es)?")
            lines.append("let ewm_adj = col_f64_vec(ew1.clone())?")
            lines.append("let ewm_adj_valid = col_mask(ew1)?")
            lines.append("let ewm_unadj_ign = col_f64_vec(ew2.clone())?")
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
            lines.append(f"let ps = bml.frame.pivot_table({v['frame']}.clone(), {idx_nm}, {col_nm}, {val_nm}, bml.frame.Agg.Sum)?")
            lines.append(f"let pm = bml.frame.pivot_table({v['frame']}, {idx_nm}, {col_nm}, {val_nm}, bml.frame.Agg.Mean)?")
            lines.append("let columns = std.text.join(ps.columns(), \"|\")")
            lines.append(f"let reg_col = ps.column({idx_nm})?")
            lines.append("let regions = col_str_join(reg_col, \"|\")?")
            lines.append("let sq1_col = ps.column(\"Q1\")?")
            lines.append("let sq2_col = ps.column(\"Q2\")?")
            lines.append("let mq1_col = pm.column(\"Q1\")?")
            lines.append("let mq2_col = pm.column(\"Q2\")?")
            lines.append("let sum_q1 = col_f64_vec(sq1_col)?")
            lines.append("let sum_q2 = col_f64_vec(sq2_col.clone())?")
            lines.append("let sum_q2_valid = col_mask(sq2_col)?")
            lines.append("let mean_q1 = col_f64_vec(mq1_col)?")
            lines.append("let mean_q2 = col_f64_vec(mq2_col.clone())?")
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
            lines.append("let amounts = col_f64_vec(amt_col.clone())?")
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
            lines.append(f"let df_full = bml.frame.get_dummies({v['frame']}.clone(), [\"color\", \"tier\"], \"_\", false)?")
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
            lines.append("let cl = bml.frame.str_lower(ct.clone())?")
            lines.append("let cu = bml.frame.str_upper(ct.clone())?")
            lines.append(f"let cc = bml.frame.str_contains(ct.clone(), {pat})?")
            lines.append("let clen = bml.frame.str_len(ct.clone())?")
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
            lines.append("let dt_year = col_i64_vec(yc.clone())?")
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
            lines.append("let tsv = bml.frame.to_tsv(df.clone())")
            lines.append("let vc = df.column(\"val\")?")
            lines.append("let val_valid = col_mask(vc.clone())?")
            lines.append("let val_filled = col_f64_vec(vc)?")
            outputs += [
                ("schema", "schema", "jstr"),
                ("tsv", "tsv", "jstr"),
                ("val_valid", "val_valid", "jstr"),
                ("val_filled", "val_filled", "jvec_f64"),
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
            else:
                raise ValueError(f"unsupported audio operation {op}")
        else:
            raise ValueError(f"unsupported module {module}")

    expected_keys = list(fx["expected"]["outputs"].keys())
    produced_keys = [k for k, _, _ in outputs]
    if expected_keys != produced_keys:
        raise ValueError(f"{fid}: output keys mismatch {expected_keys} vs {produced_keys}")

    lines.append("let out_json = \"{\"")
    for idx, (key, expr, helper) in enumerate(outputs):
        if idx > 0:
            lines.append("out_json.push(\",\")")
        lines.append(f"out_json.push(\"\\\"{key}\\\":\")")
        lines.append(f"out_json.push({helper}({expr}))")
    lines.append("out_json.push(\"}\")")
    lines.append(f"case_ok(\"{fid}\", out_json)")
    body = "\n".join("    " + line for line in lines)
    digest = hashlib.sha1(fid.encode("utf-8")).hexdigest()[:8]
    return f"priv fn case_{digest}_{escape_id(fid)}() -> str fails {{ bml.core.Error }} {{\n{body}\n}}"


def escape_id(fid: str) -> str:
    return fid.replace("/", "_").replace("-", "_").replace(".", "_")


HEADER = r'''namespace bml.conformance

/// Emit a JSON number; non-finite values become null so the judge rejects them cleanly.
pub fn jf64(x: f64) -> str {
    if !std.f64.is_finite(x) { return "null" }
    let out = ""
    std.text.push_f64_shortest(mut out, x)
    out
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
    out.push("\",\"status\":\"error\",\"error\":\"")
    out.push(variant)
    out.push("\"}")
    out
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
        safe_name = "safe_" + fn_name
        parts.append(code)
        parts.append("\n")
        parts.append(
            f'priv fn {safe_name}() -> str {{\n'
            f'    try {{ {fn_name}()? }} catch {{ _ => case_error("{fid}", "Error") }}\n'
            f"}}\n\n"
        )
        cases.append((fid, safe_name))

    all_lines = ["pub fn all_cases_json() -> str {", "    let cases: Vec<str> = []"]
    for _, safe in cases:
        all_lines.append(f"    cases.push({safe}())")
    all_lines += [
        "    let out = \"{\\\"schema\\\":\\\"bml.conformance.v1\\\",\\\"cases\\\":[\"",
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
