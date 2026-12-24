# ADR 0005: Python reference is dev-only

- Status: Accepted

## Context

Mature Python libraries are useful black-box oracles for numerical behavior, but the runtime must be pure Blood. Differential testing also needs stable pins, reproducible fixtures, and a clean-room boundary that prevents upstream code from leaking into the implementation.

## Decision

Python is used only in the development harness under `reference/`. It is never imported, linked, or invoked by Blood packages, examples, or default tests at runtime.

- Pin oracle versions in the reference environment and lock their transitive dependencies. Current pins are NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0, scikit-learn 1.10.0, and PyTorch 2.16.0. torchvision and torchaudio versions are pinned before Stage 6.
- Use installed upstream packages as black-box oracles to generate checksummed cassettes.
- Implement Blood algorithms from mathematical definitions and designs. Do not copy upstream source, comments, tests, or docstrings.
- Keep comparator policy, non-identifiability rules, and exclusions in `docs/parity/`.

## Consequences

- Blood packages build and test without a Python installation. Only refreshing cassettes requires the reference environment.
- Oracle version changes require updated pins and regenerated cassettes where behavior changed.
- The clean-room boundary is explicit and reviewable.
- Python-only features such as pickle, notebook display, callbacks, and C extensions are adapted or excluded rather than pulled into the runtime.
- Reference fixtures are tracked as generated artifacts with checksums; large corpora and checkpoints stay out of git.
