"""Shared helpers for the Blood Stage 1 reference oracle generators.

The generators are dev-only. They call pinned NumPy / SciPy / scikit-learn
inside ``reference/.venv`` and write deterministic ``bml.conformance.v1``
fixtures under ``reference/fixtures/<module>/<case>.json``.

Blood runtime never calls Python and never reads these fixtures at runtime.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA = "bml.conformance.v1"
GENERATED_ON = "2026-12-23"

REFERENCE_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REFERENCE_DIR / "fixtures"

NP_DTYPES = {
    "f64": np.float64,
    "f32": np.float32,
    "i64": np.int64,
}

# Tolerances used by the Stage 1 generators. Every fixture embeds its own
# concrete rtol/atol; these constants only keep the generators consistent.
TOL_F64 = {"rtol": 1e-12, "atol": 1e-12}
TOL_F32 = {"rtol": 1e-5, "atol": 1e-6}
TOL_F32_MATMUL = {"rtol": 2e-5, "atol": 1e-5}
TOL_EXACT_COPY = {"rtol": 0.0, "atol": 0.0}
TOL_LINEAR = {"rtol": 1e-8, "atol": 1e-9}
TOL_LOGISTIC = {"rtol": 1e-6, "atol": 1e-7}
TOL_LOGISTIC_SCORE = {"rtol": 1e-9, "atol": 1e-9}
TOL_METRICS = {"rtol": 1e-12, "atol": 1e-12}


def package_version(distribution: str) -> str:
    """Return the installed version of a distribution (importlib.metadata)."""
    return importlib.metadata.version(distribution)


def _scalar(value: Any, dtype: str) -> Any:
    if dtype in ("f64", "f32"):
        out = float(value) + 0.0  # normalise -0.0 to 0.0
        if not np.isfinite(out):
            raise ValueError(f"non-finite value in fixture data: {out!r}")
        return out
    if dtype == "i64":
        return int(value)
    if dtype == "bool":
        return bool(value)
    if dtype == "str":
        return str(value)
    raise ValueError(f"unknown dtype: {dtype!r}")


def _to_nested(a: np.ndarray, dtype: str) -> Any:
    """Convert an ndarray (ndim >= 1) to nested Python lists of JSON scalars."""
    if a.ndim == 1:
        return [_scalar(v, dtype) for v in a]
    return [_to_nested(sub, dtype) for sub in a]


def arr(value: Any, dtype: str) -> dict[str, Any]:
    """Build an array descriptor ``{dtype, shape, data}`` with nested-list data.

    For ``f32`` inputs/outputs the JSON numbers are the exact float64 widening
    of the float32 value (e.g. float(np.float32(0.3)) = 0.30000001192092896).
    Parsing such a number back to float32 reproduces the same 32 bits.
    """
    if dtype not in NP_DTYPES:
        raise ValueError(f"arr() supports {sorted(NP_DTYPES)}, got {dtype!r}")
    a = np.asarray(value, dtype=NP_DTYPES[dtype])
    if a.ndim < 1:
        raise ValueError("arr() expects an array with ndim >= 1; use scalar() for scalars")
    if dtype in ("f64", "f32") and not np.all(np.isfinite(a)):
        raise ValueError("arr() refuses non-finite float data")
    return {
        "dtype": dtype,
        "shape": [int(n) for n in a.shape],
        "data": _to_nested(a, dtype),
    }


def scalar(value: Any, dtype: str = "f64") -> Any:
    """Build a JSON scalar, rejecting non-finite floats."""
    if isinstance(value, np.generic):
        value = value.item()
    return _scalar(value, dtype)


def make_fixture(
    *,
    id: str,
    upstream_package: str,
    upstream_version: str,
    upstream_function: str,
    operation: str,
    inputs: dict[str, Any],
    options: dict[str, Any],
    outputs: dict[str, Any] | None,
    comparators: dict[str, dict[str, Any]],
    tolerance: dict[str, float],
    generator: str,
    recipe: str,
    notes: str = "",
    metadata: dict[str, Any] | None = None,
    expected_status: str = "ok",
    expected_error: str | None = None,
) -> dict[str, Any]:
    """Assemble a complete ``bml.conformance.v1`` fixture dictionary."""
    module, sep, case = id.partition("/")
    if not sep or not module or not case or "/" in case:
        raise ValueError(f"fixture id must look like '<module>/<case>': {id!r}")
    if expected_status == "ok":
        if outputs is None:
            raise ValueError("ok fixtures require outputs")
        expected: dict[str, Any] = {"status": "ok", "outputs": outputs}
    elif expected_status == "error":
        if not expected_error:
            raise ValueError("error fixtures require expected_error")
        expected = {"status": "error", "error": expected_error}
    else:
        raise ValueError(f"bad expected_status {expected_status!r}")

    fixture: dict[str, Any] = {
        "schema": SCHEMA,
        "id": id,
        "module": module,
        "upstream": {
            "package": upstream_package,
            "version": upstream_version,
            "function": upstream_function,
        },
        "operation": operation,
        "inputs": inputs,
        "options": options,
        "expected": expected,
        "comparators": comparators,
        "tolerance": {"rtol": float(tolerance["rtol"]), "atol": float(tolerance["atol"])},
        "provenance": {
            "generator": generator,
            "recipe": recipe,
            "notes": notes,
            "generated_on": GENERATED_ON,
        },
    }
    if metadata:
        fixture["metadata"] = metadata
    return fixture


def write_module_fixtures(module: str, fixtures: Iterable[dict[str, Any]], fixtures_dir: Path | None = None) -> int:
    """Write one JSON file per fixture to ``<fixtures_dir>/<module>/<case>.json``.

    Stale ``*.json`` files in the module directory are removed first so the
    generator output is a pure function of the generator code.
    """
    base = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    module_dir = base / module
    module_dir.mkdir(parents=True, exist_ok=True)
    for stale in module_dir.glob("*.json"):
        stale.unlink()

    seen: set[str] = set()
    count = 0
    for fixture in fixtures:
        fid = fixture["id"]
        if fid in seen:
            raise ValueError(f"duplicate fixture id {fid!r}")
        seen.add(fid)
        if fixture["module"] != module:
            raise ValueError(f"fixture {fid!r} has module {fixture['module']!r}, expected {module!r}")
        case = fid.split("/", 1)[1]
        path = module_dir / f"{case}.json"
        text = json.dumps(fixture, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        count += 1
    return count
