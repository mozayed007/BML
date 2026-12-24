"""Generate Stage 1 selection fixtures (scikit-learn train_test_split oracle)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from common import (
    TOL_EXACT_COPY,
    arr,
    make_fixture,
    package_version,
    write_module_fixtures,
)
from datasets import selection_data

MODULE = "selection"
GENERATOR = "reference/oracles/gen_selection.py"
UPSTREAM = "scikit-learn"
VERSION = package_version("scikit-learn")


def _case(n: int, X_all: np.ndarray, y_all: np.ndarray) -> dict[str, Any]:
    X = X_all[:n]
    y = y_all[:n]
    options = {
        "test_size": 0.25,
        "train_size": None,
        "shuffle": False,
        "stratify": None,
        "random_state": None,
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=False
    )
    # sklearn takes ceil(n * test_size) test samples when test_size is a float.
    expected_test = int(np.ceil(n * 0.25))
    assert X_test.shape[0] == expected_test, (n, X_test.shape)
    assert X_train.shape[0] == n - expected_test, (n, X_train.shape)

    train_idx = list(range(0, n - expected_test))
    test_idx = list(range(n - expected_test, n))
    assert np.array_equal(X_train, X[: n - expected_test])
    assert np.array_equal(X_test, X[n - expected_test :])

    outputs = {
        "X_train": arr(X_train, "f64"),
        "X_test": arr(X_test, "f64"),
        "y_train": arr(y_train, "i64"),
        "y_test": arr(y_test, "i64"),
    }
    comparators = {
        "X_train": {"kind": "close", **TOL_EXACT_COPY},
        "X_test": {"kind": "close", **TOL_EXACT_COPY},
        "y_train": {"kind": "int_exact"},
        "y_test": {"kind": "int_exact"},
    }
    return make_fixture(
        id=f"{MODULE}/train_test_split_shuffle_false_n{n}",
        upstream_package=UPSTREAM,
        upstream_version=VERSION,
        upstream_function="sklearn.model_selection.train_test_split",
        operation="train_test_split",
        inputs={"X": arr(X, "f64"), "y": arr(y, "i64")},
        options=options,
        outputs=outputs,
        comparators=comparators,
        tolerance=TOL_EXACT_COPY,
        generator=GENERATOR,
        recipe=(
            f"First {n} rows of hard-coded X (10x2) and y=[0..9]; "
            "train_test_split(X, y, test_size=0.25, shuffle=False) returns "
            "X_train, X_test, y_train, y_test; X rows are copied without modification."
        ),
        notes=(
            "shuffle=False preserves row order: train rows are the leading "
            f"{n - expected_test} indices, test rows are the trailing {expected_test}. "
            "sklearn rounds float test_size up with ceil(test_size * n_samples): "
            f"n={n} -> test={expected_test}, train={n - expected_test}."
        ),
        metadata={
            "n_samples": n,
            "n_train": n - expected_test,
            "n_test": expected_test,
            "train_indices": train_idx,
            "test_indices": test_idx,
            "test_count_rule": "ceil(test_size * n_samples) for float test_size",
            "return_order": ["X_train", "X_test", "y_train", "y_test"],
        },
    )


def build() -> list[dict[str, Any]]:
    data = selection_data()
    fixtures = [_case(8, data["X"], data["y"]), _case(10, data["X"], data["y"])]
    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 2, ids
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
