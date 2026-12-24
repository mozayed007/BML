"""Generate Stage 1 preprocessing fixtures (scikit-learn StandardScaler oracle)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from common import (
    TOL_F32,
    TOL_F64,
    arr,
    make_fixture,
    package_version,
    write_module_fixtures,
)
from datasets import scaler_data

MODULE = "preprocessing"
GENERATOR = "reference/oracles/gen_preprocessing.py"
UPSTREAM = "scikit-learn"
VERSION = package_version("scikit-learn")
NP_DTYPES = {"f64": np.float64, "f32": np.float32}


def _dtype_name(dt: np.dtype) -> str:
    dt = np.dtype(dt)
    if dt == np.float64:
        return "f64"
    if dt == np.float32:
        return "f32"
    raise AssertionError(f"unexpected dtype {dt}")


def build() -> list[dict[str, Any]]:
    X64 = scaler_data()
    zero_var_cols = [int(i) for i in np.where(np.var(X64, axis=0) == 0.0)[0]]
    assert zero_var_cols == [1], zero_var_cols

    fixtures: list[dict[str, Any]] = []
    for dtype in ("f64", "f32"):
        np_dtype = NP_DTYPES[dtype]
        X = X64.astype(np_dtype)
        tol = TOL_F64 if dtype == "f64" else TOL_F32

        # Population variance (ddof=0) in float64; all scaler_data entries are
        # exactly representable in float32, so X.astype(f64) == X64.
        X_f64 = X.astype(np.float64)
        var_full = np.var(X_f64, axis=0)
        scale_full = np.sqrt(var_full)
        scale_full = np.where(scale_full == 0.0, 1.0, scale_full)

        for with_mean, with_std in ((True, True), (False, True), (True, False)):
            scaler = StandardScaler(with_mean=with_mean, with_std=with_std)
            Xt = scaler.fit_transform(X)
            Xinv = scaler.inverse_transform(Xt)

            # scikit-learn 1.10 stores mean_/var_/scale_ as float64 even for
            # float32 input. It sets var_/scale_ to None when with_std=False, so
            # the fixture reports effective vectors instead of sklearn's None:
            #   mean  = mean_ if with_mean else zeros(n_features)
            #   var   = population variance (ddof=0), always
            #   scale = scale_ if with_std else ones(n_features)
            # A zero-variance column gets scale 1.0 (sklearn _handle_zeros_in_scale).
            mean = (
                np.asarray(scaler.mean_, dtype=np.float64)
                if with_mean
                else np.zeros(X.shape[1], dtype=np.float64)
            )
            if with_std:
                var = np.asarray(scaler.var_, dtype=np.float64)
                scale = np.asarray(scaler.scale_, dtype=np.float64)
                if not np.allclose(var, var_full, rtol=0.0, atol=1e-14):
                    raise AssertionError(f"sklearn var_ disagrees with numpy population variance: {var} vs {var_full}")
                if not np.allclose(scale, scale_full, rtol=0.0, atol=1e-14):
                    raise AssertionError(f"sklearn scale_ disagrees with effective scale: {scale} vs {scale_full}")
            else:
                var = var_full.copy()
                scale = np.ones(X.shape[1], dtype=np.float64)
                if scaler.var_ is not None or scaler.scale_ is not None:
                    raise AssertionError("expected sklearn var_/scale_ to be None when with_std=False")

            stats_dtype = "f64"
            transform_dtype = _dtype_name(Xt.dtype)
            inverse_dtype = _dtype_name(Xinv.dtype)
            if not np.allclose(Xinv, X.astype(Xinv.dtype), rtol=0.0, atol=1e-6 if dtype == "f32" else 1e-12):
                raise AssertionError(f"inverse_transform does not round-trip for {dtype}")

            fid = f"scaler_{dtype}_mean_{str(with_mean).lower()}_std_{str(with_std).lower()}"
            outputs = {
                "mean": arr(mean, stats_dtype),
                "var": arr(var, stats_dtype),
                "scale": arr(scale, stats_dtype),
                "transform": arr(Xt, transform_dtype),
                "inverse_transform": arr(Xinv, inverse_dtype),
            }
            comparators = {name: {"kind": "close", **tol} for name in outputs}
            fixtures.append(
                make_fixture(
                    id=f"{MODULE}/{fid}",
                    upstream_package=UPSTREAM,
                    upstream_version=VERSION,
                    upstream_function="sklearn.preprocessing.StandardScaler",
                    operation="standard_scaler",
                    inputs={"X": arr(X, dtype)},
                    options={"with_mean": with_mean, "with_std": with_std},
                    outputs=outputs,
                    comparators=comparators,
                    tolerance=tol,
                    generator=GENERATOR,
                    recipe=(
                        f"Hard-coded X {X64.tolist()} as {dtype}; "
                        f"StandardScaler(with_mean={with_mean}, with_std={with_std}).fit_transform(X); "
                        "inverse_transform(transform). mean/scale are reported as effective "
                        "centering/divisor vectors (zeros/ones when disabled); var is always the "
                        "float64 population variance (ddof=0)."
                    ),
                    notes=(
                        "Column 1 is constant (zero variance): sklearn sets its scale to 1.0, "
                        "so it is centered when with_mean=True but never divided by zero."
                    ),
                    metadata={
                        "zero_variance_columns": zero_var_cols,
                        "stats_dtype": stats_dtype,
                        "transform_dtype": transform_dtype,
                        "inverse_transform_dtype": inverse_dtype,
                        "effective_mean_definition": "sklearn mean_ if with_mean else zeros(n_features)",
                        "effective_scale_definition": "sklearn scale_ if with_std else ones(n_features)",
                        "sklearn_1_10_notes": (
                            "StandardScaler in scikit-learn 1.10 stores mean_/var_/scale_ as float64 "
                            "even for float32 X; transform/inverse_transform preserve float32 dtype. "
                            "When with_std=False sklearn sets var_ and scale_ to None, so var here is "
                            "numpy.var(X_f64, axis=0) and scale is the effective all-ones divisor. "
                            "When with_std=True the expected var/scale/mean values are sklearn's own "
                            "var_/scale_/mean_ attributes (verified equal to the numpy formulas)."
                        ),
                    },
                )
            )
    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 6, ids
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
