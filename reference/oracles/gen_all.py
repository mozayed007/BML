"""Regenerate every Stage 1 conformance fixture under reference/fixtures/."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from pathlib import Path

ORACLES_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ORACLES_DIR.parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import FIXTURES_DIR, write_module_fixtures  # noqa: E402

EXPECTED_PINS = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "scikit-learn": "1.10.0",
}
MODULES = ["array", "preprocessing", "linear", "logistic", "metrics", "selection", "pipeline", "linalg", "sci"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=FIXTURES_DIR,
        help="output fixtures directory (default: reference/fixtures)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run reference/check_fixtures.py after generating",
    )
    args = parser.parse_args(argv)

    for dist, expected in EXPECTED_PINS.items():
        actual = importlib.metadata.version(dist)
        if actual != expected:
            raise SystemExit(
                f"installed {dist}=={actual} does not match Stage 1 pin {expected}; "
                "install reference/requirements-stage1.lock first"
            )

    import gen_array
    import gen_linear
    import gen_logistic
    import gen_metrics
    import gen_numeric_core
    import gen_pipeline
    import gen_preprocessing
    import gen_selection

    builders = {
        "array": gen_array.build,
        "preprocessing": gen_preprocessing.build,
        "linear": gen_linear.build,
        "logistic": gen_logistic.build,
        "metrics": gen_metrics.build,
        "selection": gen_selection.build,
        "pipeline": gen_pipeline.build,
        "linalg": gen_numeric_core.linalg_fixtures,
        "sci": gen_numeric_core.sci_fixtures,
    }
    if list(builders) != MODULES:
        raise SystemExit("module order mismatch")

    total = 0
    for module in MODULES:
        fixtures = builders[module]()
        # Builders embed the default fixture path only in provenance; write to
        # the requested directory so --fixtures-dir can be used for dry runs.
        count = write_module_fixtures(module, fixtures, fixtures_dir=args.fixtures_dir)
        total += count
        print(f"[{module}] {count} fixtures")
    print(f"TOTAL {total} fixtures written to {args.fixtures_dir}")

    if args.check:
        if str(REFERENCE_DIR) not in sys.path:
            sys.path.insert(0, str(REFERENCE_DIR))
        import check_fixtures
        return check_fixtures.main(["--fixtures", str(args.fixtures_dir)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
