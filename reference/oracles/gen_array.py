"""Generate Stage 1 array fixtures (NumPy oracle)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from common import (
    TOL_EXACT_COPY,
    TOL_F32,
    TOL_F32_MATMUL,
    TOL_F64,
    arr,
    make_fixture,
    package_version,
    scalar,
    write_module_fixtures,
)
from datasets import (
    ARRAY_A,
    ARRAY_B_COL,
    ARRAY_B_MIXED_F32,
    ARRAY_B_ROW,
    ARRAY_B_SAME,
    ARRAY_MM_B,
    ARRAY_MV_X,
)

MODULE = "array"
GENERATOR = "reference/oracles/gen_array.py"
UPSTREAM = "numpy"
VERSION = package_version("numpy")

BINARY_OPS = {
    "add": (np.add, "numpy.add"),
    "sub": (np.subtract, "numpy.subtract"),
    "mul": (np.multiply, "numpy.multiply"),
    "div": (np.divide, "numpy.divide"),
}
BROADCASTS = {
    "same": ARRAY_B_SAME,
    "bcast_row": ARRAY_B_ROW,
    "bcast_col": ARRAY_B_COL,
}


def _binary_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for op_name, (fn, fn_name) in BINARY_OPS.items():
        for dtype in ("f64", "f32"):
            np_dtype = np.float64 if dtype == "f64" else np.float32
            a_np = np.asarray(ARRAY_A, dtype=np_dtype)
            tol = TOL_F64 if dtype == "f64" else TOL_F32
            for shape_mode, b_data in BROADCASTS.items():
                b_np = np.asarray(b_data, dtype=np_dtype)
                out = fn(a_np, b_np)
                fid = f"{op_name}_{dtype}_{shape_mode}"
                fixtures.append(
                    make_fixture(
                        id=f"{MODULE}/{fid}",
                        upstream_package=UPSTREAM,
                        upstream_version=VERSION,
                        upstream_function=fn_name,
                        operation=op_name,
                        inputs={"a": arr(a_np, dtype), "b": arr(b_np, dtype)},
                        options={},
                        outputs={"out": arr(out, dtype)},
                        comparators={"out": {"kind": "close", **tol}},
                        tolerance=tol,
                        generator=GENERATOR,
                        recipe=(
                            f"Hard-coded a {ARRAY_A} and b {b_data} as {dtype}; "
                            f"{fn_name}(a, b) -> shape {list(out.shape)}."
                        ),
                        notes=f"shape mode: {shape_mode}",
                    )
                )
    return fixtures


def _mixed_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    a_np = np.asarray(ARRAY_A, dtype=np.float64)
    b_np = np.asarray(ARRAY_B_MIXED_F32, dtype=np.float32)
    for op_name, (fn, fn_name) in BINARY_OPS.items():
        out = fn(a_np, b_np)
        if out.dtype != np.float64:
            raise AssertionError(f"mixed {op_name} should promote to float64, got {out.dtype}")
        fid = f"{op_name}_mixed_f64_f32"
        fixtures.append(
            make_fixture(
                id=f"{MODULE}/{fid}",
                upstream_package=UPSTREAM,
                upstream_version=VERSION,
                upstream_function=fn_name,
                operation=op_name,
                inputs={"a": arr(a_np, "f64"), "b": arr(b_np, "f32")},
                options={"promotion": "numpy_result_type"},
                outputs={"out": arr(out, "f64")},
                comparators={"out": {"kind": "close", **TOL_F64}},
                tolerance=TOL_F64,
                generator=GENERATOR,
                recipe=(
                    f"Hard-coded a f64 {ARRAY_A} and b f32 {ARRAY_B_MIXED_F32}; "
                    f"{fn_name}(a_f64, b_f32) promotes to f64 (NumPy 2 promotion rules)."
                ),
                notes="mixed f64+f32 elementwise; result dtype f64",
            )
        )
    return fixtures


def _matmul_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for dtype in ("f64", "f32"):
        np_dtype = np.float64 if dtype == "f64" else np.float32
        a_np = np.asarray(ARRAY_A, dtype=np_dtype)
        b_np = np.asarray(ARRAY_MM_B, dtype=np_dtype)
        out = np.matmul(a_np, b_np)
        tol = TOL_F64 if dtype == "f64" else TOL_F32_MATMUL
        fixtures.append(
            make_fixture(
                id=f"{MODULE}/matmul_{dtype}",
                upstream_package=UPSTREAM,
                upstream_version=VERSION,
                upstream_function="numpy.matmul",
                operation="matmul",
                inputs={"a": arr(a_np, dtype), "b": arr(b_np, dtype)},
                options={},
                outputs={"out": arr(out, dtype)},
                comparators={"out": {"kind": "close", **tol}},
                tolerance=tol,
                generator=GENERATOR,
                recipe=(
                    f"Hard-coded a {ARRAY_A} (2,3) and b {ARRAY_MM_B} (3,2) as {dtype}; "
                    "numpy.matmul(a, b) -> (2,2)."
                ),
                notes=(
                    "Blood accumulates matmul in f64 then rounds f32; NumPy f32 matmul "
                    "rounds inside the kernel. Tolerance allows a few f32 ulps."
                ),
            )
        )
    return fixtures


def _matvec_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for dtype in ("f64", "f32"):
        np_dtype = np.float64 if dtype == "f64" else np.float32
        a_np = np.asarray(ARRAY_A, dtype=np_dtype)
        x_np = np.asarray(ARRAY_MV_X, dtype=np_dtype)
        out = np.matmul(a_np, x_np)
        tol = TOL_F64 if dtype == "f64" else TOL_F32
        fixtures.append(
            make_fixture(
                id=f"{MODULE}/matvec_{dtype}",
                upstream_package=UPSTREAM,
                upstream_version=VERSION,
                upstream_function="numpy.matmul",
                operation="matvec",
                inputs={"a": arr(a_np, dtype), "x": arr(x_np, dtype)},
                options={},
                outputs={"out": arr(out, dtype)},
                comparators={"out": {"kind": "close", **tol}},
                tolerance=tol,
                generator=GENERATOR,
                recipe=(
                    f"Hard-coded a {ARRAY_A} (2,3) and x {ARRAY_MV_X} (3,) as {dtype}; "
                    "numpy.matmul(a, x) -> (2,)."
                ),
                notes="matrix-vector product, vector input is 1-D",
            )
        )
    return fixtures


def _transpose_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for dtype in ("f64", "f32"):
        np_dtype = np.float64 if dtype == "f64" else np.float32
        a_np = np.asarray(ARRAY_A, dtype=np_dtype)
        out = np.transpose(a_np)
        fixtures.append(
            make_fixture(
                id=f"{MODULE}/transpose_{dtype}",
                upstream_package=UPSTREAM,
                upstream_version=VERSION,
                upstream_function="numpy.transpose",
                operation="transpose",
                inputs={"a": arr(a_np, dtype)},
                options={},
                outputs={"out": arr(out, dtype)},
                comparators={"out": {"kind": "close", **TOL_EXACT_COPY}},
                tolerance=TOL_EXACT_COPY,
                generator=GENERATOR,
                recipe=f"Hard-coded a {ARRAY_A} (2,3) as {dtype}; numpy.transpose(a) -> (3,2).",
                notes="pure data movement; zero tolerance",
            )
        )
    return fixtures


def _reduction_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    specs = [
        ("sum", np.sum, "numpy.sum", None, False, "all"),
        ("sum", np.sum, "numpy.sum", None, True, "all_keepdims"),
        ("sum", np.sum, "numpy.sum", 0, False, "axis0"),
        ("sum", np.sum, "numpy.sum", 1, False, "axis1"),
        ("sum", np.sum, "numpy.sum", 1, True, "axis1_keepdims"),
        ("mean", np.mean, "numpy.mean", None, False, "all"),
        ("mean", np.mean, "numpy.mean", None, True, "all_keepdims"),
        ("mean", np.mean, "numpy.mean", 0, False, "axis0"),
        ("mean", np.mean, "numpy.mean", 1, False, "axis1"),
        ("mean", np.mean, "numpy.mean", 1, True, "axis1_keepdims"),
    ]
    for dtype in ("f64", "f32"):
        np_dtype = np.float64 if dtype == "f64" else np.float32
        a_np = np.asarray(ARRAY_A, dtype=np_dtype)
        tol = TOL_F64 if dtype == "f64" else TOL_F32
        for op_name, fn, fn_name, axis, keepdims, suffix in specs:
            out = fn(a_np, axis=axis, keepdims=keepdims)
            fid = f"{op_name}_{dtype}_{suffix}"
            options = {"axis": axis, "keepdims": keepdims}
            if np.ndim(out) == 0:
                outputs = {"out": scalar(out, dtype)}
                out_desc = "scalar"
            else:
                outputs = {"out": arr(out, dtype)}
                out_desc = f"array shape {list(out.shape)}"
            fixtures.append(
                make_fixture(
                    id=f"{MODULE}/{fid}",
                    upstream_package=UPSTREAM,
                    upstream_version=VERSION,
                    upstream_function=fn_name,
                    operation=op_name,
                    inputs={"a": arr(a_np, dtype)},
                    options=options,
                    outputs=outputs,
                    comparators={"out": {"kind": "close", **tol}},
                    tolerance=tol,
                    generator=GENERATOR,
                    recipe=(
                        f"Hard-coded a {ARRAY_A} (2,3) as {dtype}; "
                        f"{fn_name}(a, axis={axis!r}, keepdims={keepdims}) -> {out_desc}."
                    ),
                    notes="reduction over 2-D array",
                )
            )
    return fixtures


def _ndarray_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []

    a3 = np.array([[[1.0, -2.0, 3.0]], [[0.5, 4.0, -1.5]]], dtype=np.float64)
    b3 = np.array([[2.0], [-1.0], [0.5], [3.0]], dtype=np.float64)
    c1 = np.array([0.25, -0.5, 1.25], dtype=np.float64)
    add3 = np.add(a3, b3)
    mul3 = np.multiply(a3, b3)
    sub1 = np.subtract(add3, c1)
    divs = add3 / 2.0
    fixtures.append(
        make_fixture(
            id=f"{MODULE}/ndarray_broadcast_3d",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="numpy.broadcast_arrays",
            operation="ndarray_broadcast_3d",
            inputs={"a": arr(a3, "f64"), "b": arr(b3, "f64"), "c": arr(c1, "f64")},
            options={"scalar_divisor": 2.0},
            outputs={
                "add_out": arr(add3, "f64"),
                "mul_out": arr(mul3, "f64"),
                "sub_1d_out": arr(sub1, "f64"),
                "div_scalar_out": arr(divs, "f64"),
            },
            comparators={
                "add_out": {"kind": "close", **TOL_F64},
                "mul_out": {"kind": "close", **TOL_F64},
                "sub_1d_out": {"kind": "close", **TOL_F64},
                "div_scalar_out": {"kind": "close", **TOL_F64},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="3-D NumPy broadcasting: (2,1,3) +/* (3,2,1) -> (3,2,3), minus (3,), and / 2.0.",
            notes="general N-D NdArray broadcasting",
        )
    )

    av = np.arange(1.0, 25.0, dtype=np.float64).reshape(3, 4, 2)
    sliced = av[0:2, 1:4, 0:2]
    transposed = sliced.T
    permuted = np.transpose(av, (2, 0, 1))
    reshaped = permuted.reshape(6, 4)
    fixtures.append(
        make_fixture(
            id=f"{MODULE}/ndarray_views_slice_permute_transpose",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="numpy.transpose",
            operation="ndarray_views",
            inputs={"a": arr(av, "f64")},
            options={
                "slice_starts": [0, 1, 0],
                "slice_ends": [2, 4, 2],
                "permute_axes": [2, 0, 1],
                "reshape_dims": [6, 4],
            },
            outputs={
                "sliced": arr(sliced, "f64"),
                "transposed": arr(transposed, "f64"),
                "permuted": arr(permuted, "f64"),
                "reshaped": arr(reshaped, "f64"),
            },
            comparators={
                "sliced": {"kind": "close", **TOL_EXACT_COPY},
                "transposed": {"kind": "close", **TOL_EXACT_COPY},
                "permuted": {"kind": "close", **TOL_EXACT_COPY},
                "reshaped": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="3-D slice [0:2, 1:4, 0:2], .T reverse-axes transpose, permute (2,0,1), and reshape (6,4).",
            notes="strided/offset NdArray views materialized to C-contiguous nested arrays",
        )
    )

    ar = np.array(
        [
            [[1.0, -2.0, 3.5, 0.5], [4.0, 0.0, -1.5, 2.5], [-3.0, 5.0, 1.0, -0.5]],
            [[2.0, 1.5, -4.0, 3.0], [-1.0, 2.5, 0.5, -2.0], [3.5, -0.5, 2.0, 1.0]],
        ],
        dtype=np.float64,
    )
    out_red = {
        "sum_all": scalar(np.sum(ar), "f64"),
        "mean_all": scalar(np.mean(ar), "f64"),
        "sum_ax0": arr(np.sum(ar, axis=0, keepdims=False), "f64"),
        "sum_ax2_keep": arr(np.sum(ar, axis=2, keepdims=True), "f64"),
        "mean_ax1": arr(np.mean(ar, axis=1, keepdims=False), "f64"),
        "mean_ax0_keep": arr(np.mean(ar, axis=0, keepdims=True), "f64"),
        "min_ax1": arr(np.min(ar, axis=1, keepdims=False), "f64"),
        "max_ax2_keep": arr(np.max(ar, axis=2, keepdims=True), "f64"),
    }
    fixtures.append(
        make_fixture(
            id=f"{MODULE}/ndarray_axis_reductions_3d",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="numpy.sum",
            operation="ndarray_reductions",
            inputs={"a": arr(ar, "f64")},
            options={},
            outputs=out_red,
            comparators={k: {"kind": "close", **TOL_F64} for k in out_red},
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="3-D (2,3,4) sum/mean/min/max reductions across axes 0, 1, 2 with keepdims False and True.",
            notes="NdArray axis reductions",
        )
    )

    num = np.array([[0.0, 2.5, -1.5], [4.0, 0.0, -3.0]], dtype=np.float64)
    den = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        quot = np.divide(num, den)
    nan_m = np.isnan(quot).astype(np.float64)
    pos_m = np.isposinf(quot).astype(np.float64)
    neg_m = np.isneginf(quot).astype(np.float64)
    nonfin_idx = int(np.flatnonzero(~np.isfinite(quot.ravel()))[0])
    fixtures.append(
        make_fixture(
            id=f"{MODULE}/ndarray_nonfinite_masks",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="numpy.isnan",
            operation="ndarray_nonfinite_masks",
            inputs={"num": arr(num, "f64"), "den": arr(den, "f64")},
            options={},
            outputs={
                "nan_mask": arr(nan_m, "f64"),
                "pos_inf_mask": arr(pos_m, "f64"),
                "neg_inf_mask": arr(neg_m, "f64"),
                "first_non_finite": nonfin_idx,
            },
            comparators={
                "nan_mask": {"kind": "close", **TOL_EXACT_COPY},
                "pos_inf_mask": {"kind": "close", **TOL_EXACT_COPY},
                "neg_inf_mask": {"kind": "close", **TOL_EXACT_COPY},
                "first_non_finite": {"kind": "int_exact"},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="IEEE-754 num / den producing NaN, +Inf, -Inf, finite values; isnan/isposinf/isneginf indicator masks.",
            notes="JSON inputs and expected masks remain finite while exercising IEEE-754 non-finite detection",
        )
    )
    return fixtures


def stable_sum_fixture() -> dict[str, Any]:
    values = [1e16, 1.0, -1e16, 1.0]
    return make_fixture(
        id="array/stable_sum", operation="stable_sum",
        upstream_package="python", upstream_version="3.12", upstream_function="math.fsum",
        inputs={"a": arr(values, "f64")}, options={},
        outputs={"out": math.fsum(values)},
        comparators={"out": {"kind": "close", "rtol": 0.0, "atol": 0.0}},
        tolerance={"rtol": 0.0, "atol": 0.0}, generator=GENERATOR,
        recipe="Sum two unit residuals around a cancelling pair with math.fsum.",
    )


def build() -> list[dict[str, Any]]:
    fixtures = (
        _binary_fixtures()
        + _mixed_fixtures()
        + _matmul_fixtures()
        + _matvec_fixtures()
        + _transpose_fixtures()
        + _reduction_fixtures()
        + _ndarray_fixtures()
    )
    fixtures.append(stable_sum_fixture())
    ids = [f["id"] for f in fixtures]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate array fixture ids")
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
