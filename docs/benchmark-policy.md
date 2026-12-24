# Benchmark policy

Correctness comes before speed. A feature is benchmarked only after it is implemented, tested, and, where applicable, passing its conformance cassettes. Speed never justifies changing results outside the documented comparator tolerances.

At the time of writing, no performance claims are published for Blood AI. Early timing runs are engineering baselines only.

## Required record for any performance claim

A performance claim is incomplete unless it includes all of the following:

- **Command:** exact command, target, and arguments. Include the working directory and relevant environment variables.
- **Revision:** repository commit or tag, plus a note if the tree was modified.
- **Compiler and build:** full `blood --version` output, build mode, optimization flags, and any target flags.
- **Machine and OS:** CPU model, physical and logical core count, memory, OS and kernel, WSL version if applicable, and storage type for I/O-bound tests.
- **Threads:** thread count and all relevant environment variables, including vendor variables such as `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` when those libraries are present.
- **Backend:** `pure` or the named optional backend, including library or driver version and FFI configuration.
- **Inputs:** generator code or fixture identifier, dtype, shapes, seeds, and SHA-256 checksums of input files. Large corpora and checkpoints are not committed; record how to regenerate or obtain them.
- **Procedure:** warmup count, measured repetitions, statistic reported, and whether compile time, data loading, setup, and first-touch allocation are included or excluded. Report median and spread, such as median and p95 or min/max. Do not report a single best run.
- **Correctness:** cassette IDs, comparator profiles, and confirmation that they pass. If a benchmark uses a different tolerance, state it and why.
- **Result:** measured values with units and spread, plus the baseline result measured on the same setup.

Record the raw output in a repo artifact when possible. A summary table without the underlying record is not evidence.

## Measurement rules

- Use release builds for performance claims. Never compare a debug build with a release build.
- Compare like with like: same inputs, dtype, precision, algorithm, thread count, cache state, and machine. Label any cross-machine comparison explicitly and do not present it as a like-for-like speedup.
- Keep timed regions large enough to exceed timer noise. Separate parsing, setup, warmup, and measured compute when those costs matter, and say which is reported.
- Account for copies and allocations, including owned-array copies. Do not hide copies outside the timed region while claiming end-to-end speed.
- Use `blood bench` or an equivalent harness when it supports the required statistics. A regression gate needs evidence that the threshold exceeds observed run-to-run variance.
- Do not extrapolate microbenchmarks to untested shapes, dtypes, backends, or hardware.

## Thread-count invariance

Any path that may use more than one thread must be tested at several thread counts, at minimum 1, 2, 4, and the maximum available where hardware allows.

- Record the thread count for every sample. Set vendor thread controls explicitly; do not rely on machine defaults.
- Correctness must be invariant to thread count within the declared comparator tolerance. Shapes, error categories, and finite/non-finite masks must match exactly. Numerical differences from parallel reduction order are allowed only where the family comparator allows them.
- Parallel paths must not share mutable RNG state or make random draw order depend on scheduling. Use precomputed draws or independent per-task streams.
- If outputs change beyond tolerance across thread counts, treat it as a correctness defect or document it as an explicit `adapted` behavior. Do not publish a speedup from that path.
- Report scaling separately from single-thread performance. A single-thread number labeled with a different thread count is misleading and rejected.

## Pure baseline and optional native backend

The pure Blood path is the default, reference implementation. Native acceleration, such as OpenBLAS or CUDA through vendor drivers and FFI, is off by default and planned for later stages.

- Report pure Blood and native results separately. Never present a native speedup as a default-build result.
- State the optional backend name, version, driver, device, build flags, and precision. A GPU result includes the device model, driver version, and whether transfers and synchronization are in the timed region.
- A native backend must pass the same conformance cassettes as the pure baseline within the declared precision and tolerance. If it cannot, it is not an acceptable optimization.
- Record fallback behavior when the optional backend is unavailable. Default builds and tests must not require native libraries, CUDA, or vendor drivers.
- Do not mix pure and native timings in one aggregate speedup without showing both components and the exact boundary.
- FFI calls to vendor libraries are allowed for acceleration only. They do not make native code part of the pure algorithm definition.

## Claims to avoid

- Claiming speed without a command, revision, compiler version, machine, inputs, checksums, and thread count.
- Comparing different hardware, dtypes, precisions, or problem sizes without labeling the comparison.
- Comparing against a Python oracle as if it were the same runtime or setup unless the comparison is explicitly defined and reproducible.
- Claiming GPU or native acceleration while the default build depends on it or has not passed the same correctness cassettes.
- Hiding setup, allocation, copies, compilation, or data loading when claiming end-to-end performance.

## Change and regression gates

Performance changes use this loop: pass correctness first, measure the baseline and candidate on the same setup, record the full claim, then keep or revert. A regression gate must state the allowed slowdown, the measured variance, and the workload it protects. Correctness failures override any performance result.
