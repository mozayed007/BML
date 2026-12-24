# Contributing to Blood AI (BML)

Thank you for contributing to Blood AI (`bml.*`).

## Core principles

1. **Pure Blood default runtime**: Core production packages (`bml.core`, `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame`, `bml.statsmodels`, `bml.ml`, `bml.torch`, `bml.vision`, `bml.audio`), `bml.conformance`, and `bml.examples` must have zero Python, C extension, or vendor library dependencies (`caps: []` on libraries; only `libc.so.6` linked on binaries).
2. **Optional native acceleration**: Native backends such as `bml.gpu` stay isolated in their own opt-in package, off by default, loading vendor drivers dynamically at runtime (`dlopen`/`dlsym`) with automatic CPU fallback and zero link-time vendor dependencies.
3. **Clean room**: Upstream Python libraries (NumPy, SciPy, pandas, statsmodels, scikit-learn, PyTorch, torchvision, torchaudio) are used strictly as installed black-box test oracles under `reference/`. Implement algorithms from mathematical definitions and standards; never copy or adapt upstream source code, comments, tests, or docstrings.
4. **No pickle or dynamic code execution**: Persist fitted models and tensors through `bml.core.seal`/`unseal` (`BML1` CRC-32 envelope) with strict validation and corruption tests.
5. **Explicit determinism**: Use `bml.core.SplitMix64` for seeded operations and accept injected draws/permutations where oracle parity requires isolating RNG streams.

## Development setup

Install the pinned Blood `0.0.19` compiler in WSL2 Ubuntu or Linux (`x86_64` or `arm64`):

```sh
bash tools/bootstrap-blood.sh
export PATH="$HOME/.local/blood-0.0.19:$PATH"
blood --version
```

Check and test the workspace using an isolated store DB:

```sh
BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-dev-db check
BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-dev-db test
```

Check lint cleanliness on packages you modify:

```sh
blood --db /tmp/bml-dev-db lint packages/examples packages/gpu
```

## Oracle conformance and end-to-end proof

Reference Python environments are dev-only under `reference/` (`reference/.venv`, `.venv-frame`, `.venv-statsmodels`, `.venv-torch`, `.venv-vision-audio`). See [reference/README.md](reference/README.md) for setup.

When adding or changing public behavior:

1. Add unit tests covering normal behavior, edge cases, typed `bml.core.Error` failures, and (for codecs) corruption/truncation cases.
2. Add deterministic oracle cassettes under `reference/fixtures/` via the matching generator in `reference/oracles/` and wire emission in `reference/oracles/emit_blood_conformance.py`.
3. Update the relevant parity scorecard in `docs/parity/` using only `parity`, `adapted`, `excluded`, or `pending`.
4. Run the full proof:

```sh
bash tools/stage1-e2e.sh
```

`tools/stage1-e2e.sh` must exit `0` with `check_fixtures.py` passing, `blood check`/`blood test` passing in a fresh store, `reference/judge.py` reporting `0 failed, 0 missing, 0 unknown_actual`, and `artifacts/bml-examples` exiting `0`.

## Benchmarks

Follow [docs/benchmark-policy.md](docs/benchmark-policy.md) for all performance claims. Record hardware, compiler version, build flags, backend, thread counts, input seeds/shapes, warmup/sample counts, and reproducible commands using:

```sh
bash tools/run-benchmarks.sh
```

## Commits and pull requests

- Use Conventional Commits: `type(scope): imperative subject` (for example `feat(ml): add HuberRegressor IRLS fitting` or `docs(parity): record torch wave 3 cassettes`).
- Keep subjects concise (50 chars preferred, 72 max) with no trailing period.
- Explain *why*, compatibility impact, and exact verification commands run (plus anything not run).
- Do not commit `.blood/`, `artifacts/`, `stage1-actual.json`, Python venvs, or `__pycache__/`.
