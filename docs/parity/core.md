# `bml.core` scorecard

- Upstream reference: none. `bml.core` is project-defined. CRC-32 and little-endian helpers follow IEEE 802.3 and standard byte-order definitions; SplitMix64 is checked against known-answer vectors for the published algorithm.
- Pinned oracle version: no upstream Python package; CPython 3.12.3 `zlib` and `struct` serve only as dev spot-check references.
- Blood package state: built on Blood `0.0.30` (`caps: []`, zero FFI) with **4 passing unit tests** and exercised across all **434 conformance cassettes** and every sealed persistence codec (`BMML`, `BMS4`, `BMW3`, `BMDF`, `BMSM`, `BMTP`, `BMT2`, `BMV1`, `BMA1`, `BMLR`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

CRC-32 uses the standard IEEE 802.3 check value (`0xCBF43926` on `"123456789"`). Little-endian helpers compare exact byte layouts. SplitMix64 compares exact deterministic draws. Sealed envelope (`BML1`, version `1`, payload length `u64`, CRC-32 `u32`, payload) tests verify exact byte round-trips and rejection categories (`InvalidFormat`, `ChecksumMismatch`), not message strings.

## API families

| API family | Status | Implementation | Oracle / test evidence |
| --- | --- | --- | --- |
| Typed `Error` enum (14 variants) | adapted | built | 4 `bml.core` unit tests + error-variant checks across all 20 tested workspace packages (721 unit tests total across 22 workspace members) |
| `SplitMix64` explicit RNG (`next_u64`, `next_f64`) | adapted | built | deterministic & boundedness unit tests; drives seeded ML, Torch, Vision, and Audio ops |
| IEEE CRC-32 and little-endian `u32`/`u64` helpers | parity | built | standard IEEE check vector and byte-order unit tests |
| Sealed envelope codec (`seal` / `unseal`, magic `BML1`) | adapted | built | round-trip + bit-flip corruption rejection unit tests |
| Package payload schemas inside `BML1` | adapted | built across packages (`BMML`, `BMS4`, `BMW3`, `BMDF`, `BMSM`, `BMTP`, `BMT2`, `BMV1`, `BMA1`, `BMLR`) | round-trip and tampered-byte unit tests in `bml.ml`, `bml.frame`, `bml.statsmodels`, `bml.torch`, `bml.llm`, `bml.vision`, `bml.audio`, and `bml.examples` |

## Explicit exclusions

- Python pickle or arbitrary object serialization.
- Cryptographic authentication or signing (CRC-32 detects accidental corruption only, not adversarial tampering).
- Global, thread-local, or ambient OS random sources.
- NumPy or Python RNG stream equivalence.
- Matching error message text.
