# Blood AI (BML)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/mozayed007/BML/actions/workflows/ci.yml/badge.svg)](https://github.com/mozayed007/BML/actions/workflows/ci.yml)

Blood AI (`BML`) is a pure-Blood machine learning, scientific computing, tabular analytics, statistical modeling, deep learning, computer vision, and audio stack built on the pinned Blood `0.0.19` compiler, plus an opt-in runtime-`dlopen` CUDA PTX backend (`bml.gpu`).

Default production packages (`bml.core`, `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame`, `bml.statsmodels`, `bml.ml`, `bml.torch`, `bml.vision`, `bml.audio`), `bml.conformance`, and `bml.examples` link solely against `libc.so.6` with zero Python, C extension, or vendor ML library runtime dependencies. Python is confined strictly to dev-only black-box oracle testing under `reference/`.

Blood AI is an independent project. It is not affiliated with or endorsed by the Blood language authors, Anomaly, or the upstream libraries named in the parity scorecards.

## Highlights

- **362/362 unit tests passing** in a fresh isolated store (`BLOOD_NO_VERDICT_CACHE=1`), **0 lint findings** on `packages/examples` and `packages/gpu`.
- **288/288 oracle parity cassettes passing** (`0 failed, 0 missing, 0 unknown_actual`) across **15 modules** verified against pinned NumPy `2.5.5`, SciPy `1.18.1`, pandas `3.1.2`, statsmodels `0.15.0`, scikit-learn `1.10.0`, PyTorch `2.16.0+cpu`, torchvision `0.29.2+cpu`, and torchaudio `2.11.1+cpu`.
- **Real classic datasets bundled offline** under [datasets/](datasets/README.md) (`<100 KB`): Fisher's Iris, Diabetes progression, UCI Wine, Box-Jenkins Air Passengers, UCI Digits (8x8 PGM), and 3-class PCM16 WAV clips.
- **Pickle-free sealed persistence**: CRC-32 checksummed binary formats (`BML1` envelope with `BMML`, `BMS4`, `BMW3`, `BMDF`, `BMSM`, `BMTP`, `BMT2`, `BMV1`, `BMA1`) with strict validation and corruption tests.
- **Optional CUDA PTX acceleration**: `bml.gpu` (off by default) dynamically loads `libcuda.so.1` via `dlopen`/`dlsym` with zero `-lcuda` link dependency, running PTX ISA 7.0 kernels on CUDA GPUs with transparent CPU fallback.

## Package architecture

```mermaid
flowchart TD
    core["bml.core (errors, RNG, CRC-32, BML1)"]
    array["bml.array (Vector, Array, NdArray)"]
    linalg["bml.linalg (LU, QR, SVD, eig, expm)"]
    sci["bml.sci (special, dists, FFT, signal, sparse)"]
    frame["bml.frame (DataFrame, joins, windows, CSV/TSV)"]
    sm["bml.statsmodels (OLS, GLM, RLM, TSA, KM)"]
    ml["bml.ml (linear, RF, SVM, GP, GMM, CV)"]
    torch["bml.torch (Session/Tape, Conv2d, RNN, Transformer)"]
    vision["bml.vision (ImageTensor, PPM/PGM, NMS, CNN)"]
    audio["bml.audio (Waveform, WAV, STFT, Mel, MFCC)"]
    gpu["bml.gpu (optional dlopen CUDA PTX)"]

    core --> array
    array --> linalg
    linalg --> sci
    array --> frame
    sci --> sm
    sci --> ml
    sci --> torch
    torch --> vision
    torch --> audio
    sci --> audio
    array --> gpu
```

## Quickstart

Prerequisites: Linux `x86_64` or `arm64` (or WSL2 Ubuntu) with `bash`, `curl`, `tar`, `sha256sum`, and `gcc`/`libc`. Python 3.12 is only required for regenerating or judging dev-only oracle fixtures under `reference/`.

```sh
git clone https://github.com/mozayed007/BML.git
cd BML

# Install pinned Blood 0.0.19 (SHA-256 verified)
bash tools/bootstrap-blood.sh
mkdir -p "$HOME/.local/bin"
ln -sfn "$HOME/.local/blood-0.0.19/blood" "$HOME/.local/bin/blood"
export PATH="$HOME/.local/bin:$PATH"
blood --version

# Typecheck and run all 362 unit tests
BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-dev-db check
BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-dev-db test

# Build and run all pure-Blood synthetic + real-dataset examples
blood --db /tmp/bml-dev-db build bml.examples.main -o artifacts/bml-examples
./artifacts/bml-examples
```

Full end-to-end oracle proof (regenerates all 288 fixtures across dev venvs, emits `packages/conformance/generated_cases.blood`, runs fresh `check`/`test`, judges `bml-conformance`, and runs `bml-examples`):

```sh
bash tools/stage1-e2e.sh
```

Reproducible `--release --opt 3` CPU + optional CUDA PTX benchmark suite:

```sh
bash tools/run-benchmarks.sh
```

## Real-dataset examples

All six compact datasets are tracked directly in [datasets/](datasets/README.md) with licensing and attribution. Full code snippets and captured stdout live in [docs/examples.md](docs/examples.md).

| Dataset | Workflow | Verified output |
| --- | --- | --- |
| `datasets/iris.csv` (150 rows) | `bml.frame` `groupby_agg` + `BMDF` reload, `RandomForestClassifier`, RBF `SvmClassifier`, `BMW3` reload | RF `0.9667`, SVM `1.0`, reload bit-identical |
| `datasets/diabetes.csv` (442 rows) | `Ridge`, `Lasso`, 5-fold `GridSearchCV`, `Ols`, `durbin_watson`, Huber `Rlm`, `BMSM` reload | Ridge R2 `0.5413`, Lasso R2 `0.5371`, DW `1.9978`, reload bit-identical |
| `datasets/wine.csv` (178 rows) | `bml.torch` `13 -> 16 -> 3` MLP + `DataLoader` + `cross_entropy_logits` + `Adam` + `BMT2` reload | Loss `1.1929 -> 0.000406`, test acc `1.0`, reload bit-identical |
| `datasets/air_passengers.csv` (144 rows) | `parse_iso_date_column`, 12-month `rolling_mean`, `ewm_mean`, `seasonal_decompose`, `AutoReg`, `adfuller`, `ljung_box` | `ar_lag=12`, `fc6=583.57`, `roll12=476.17`, `adf=-1.5094` |
| `datasets/digits/` (60 8x8 PGM) | Pure-Blood `decode_pgm`, `resize_bilinear`, `SmallConvNet`, `BMV1` reload | Loss `1.0743 -> 0.000401`, test acc `1.0`, reload bit-identical |
| `datasets/audio/` (12 PCM16 WAV) | Pure-Blood `decode_wav_pcm16`, `periodogram`, `mfcc`, `AudioClassifier`, `BMA1` reload | Peak `440.0 Hz`, loss `44.2723 -> 2.13e-5`, train acc `1.0`, reload bit-identical |

## Benchmark highlights (`--release --opt 3`)

Measured via `bash tools/run-benchmarks.sh` on `AMD Ryzen 7 9800X3D` (WSL2 Linux, `BLOOD_THREADS=1`, thread-count invariance verified bit-identical across `{1, 2, 4, 16}`) and optional `NVIDIA GeForce RTX 4070 Ti SUPER` (driver `621.47`, CUDA Driver API `13050`). Full methodology, SHA-256 record, p95/min/max latencies, and transfer overhead accounting are in [docs/benchmarks.md](docs/benchmarks.md).

| Workload | Shape / dtype | Pure-Blood CPU median | Optional `bml.gpu` CUDA PTX median | `max_abs_err` |
| --- | --- | ---: | ---: | ---: |
| `array.matmul` | `128x128` `f64` | `1.740 ms` | - | - |
| `array.matmul` | `256x256` `f64` | `18.231 ms` | `2.194 ms` | `1.066e-14` |
| `array.matmul` | `256x256` `f32` | `19.498 ms` | `3.385 ms` | `0.0` |
| `array.matmul` | `512x512` `f64` | `313.916 ms` | `15.031 ms` | `2.132e-14` |
| `array.matmul` | `512x512` `f32` | `230.741 ms` | `11.982 ms` | `0.0` |
| `linalg.solve` / `qr` / `svd` | `64x64` `f64` | `0.038 / 0.406 / 3.044 ms` | - | - |
| `ml.Ridge` (`fit` + `predict`) | `512x16` `f64` | `0.127 ms` | - | - |
| `ml.RandomForestClassifier` | `128x8`, 25 trees | `2.491 ms` | - | - |
| `torch.Mlp` / `Conv2d` step | `64x16` / `4x3x16x16` | `0.147 / 0.972 ms` | - | - |
| `audio.stft` / `mfcc` | 1 s @ 16 kHz | `0.916 / 1.895 ms` | - | - |

`bml.gpu` timings include per-call host extraction, `cuMemAlloc_v2`, H2D/D2H PCIe transfers, `cuCtxSynchronize`, and `cuMemFree_v2`.

## Repository layout and verified counts

| Path | Package / Role | Tests | Parity cassettes |
| --- | --- | ---: | ---: |
| `packages/core` | `bml.core`: typed `Error`, `SplitMix64`, CRC-32, `BML1` sealed envelope | 4 | indirect |
| `packages/array` | `bml.array`: 1D `Vector`, 2D `Array`, strided N-D `NdArray` | 12 | 58 (NumPy 2.5.5) |
| `packages/linalg` | `bml.linalg`: `solve`, `inv`, `det`, `lu`, `cholesky`, `qr`, `eigh`, `eig`, `svd`, `lstsq`, `pinv`, `expm` | 39 | 14 (NumPy / SciPy) |
| `packages/sci` | `bml.sci`: special, 8 distributions, 5 tests, `quad`/`solve_ivp_rk4`, `brentq`/opt, spline, FFT, signal, spatial, CSR CG | 40 | 48 (SciPy 1.18.1) |
| `packages/frame` | `bml.frame`: masked typed `DataFrame`, arithmetic, joins, groupby, windows, reshape, strings/dates, CSV/TSV, `BMDF` | 27 | 18 (pandas 3.1.2) |
| `packages/statsmodels` | `bml.statsmodels`: OLS/WLS/GLS, 6-family GLM, Huber RLM, diagnostics/HC0-3, AutoReg/ETS/decompose/ADF, KM, `BMSM` | 39 | 25 (statsmodels 0.15.0) |
| `packages/ml` | `bml.ml`: scalers, imputer, feature selection, linear/sparse/SGD, KNN, NB, CART/RF/Bagging/Ada/GBR, SVM, GP, KMeans, PCA, GMM, Isotonic, CV/GridSearch, `BMML`/`BMS4`/`BMW3` | 116 | 52 (scikit-learn 1.10.0) |
| `packages/torch` | `bml.torch`: N-D `Session`/`Tape`, MLP/Conv2d/Pool/Norm/Dropout/Embedding/RNN/GRU/LSTM/MHA/Transformer, optim, schedulers, `DataLoader`, `BMTP`/`BMT2` | 44 | 58 (PyTorch 2.16.0+cpu) |
| `packages/vision` | `bml.vision`: `ImageTensor`, PPM/PGM codecs, transforms, `box_iou`/`nms`, `ImageDataset`, `SmallConvNet` (`BMV1`) | 8 | 8 (torchvision 0.29.2+cpu) |
| `packages/audio` | `bml.audio`: `Waveform`, WAV PCM16 codec, STFT/ISTFT, Mel/MFCC, sinc `resample`, SpecAugment, `AudioClassifier` (`BMA1`) | 7 | 7 (torchaudio 2.11.1+cpu) |
| `packages/gpu` | `bml.gpu`: opt-in runtime `dlopen("libcuda.so.1")` PTX backend with CPU fallback (0 lint findings) | 8 | CPU/CUDA hardware parity |
| `packages/conformance` | `bml.conformance`: pure-Blood replay binary for all 288 fixtures | replay | **288/288 passing** |
| `packages/examples` | `bml.examples`: pure-Blood synthetic + 6 real-dataset demos (0 lint findings) | 18 | - |
| `datasets/` | Compact offline classic datasets + attribution | - | `<100 KB` |
| `reference/` | Dev-only Python oracle generators, 288 JSON fixtures, `check_fixtures.py`, `judge.py` | - | 5 pinned venvs |
| `tools/` | `bootstrap-blood.sh`, `stage1-e2e.sh`, `run-benchmarks.sh` | - | - |
| **Total** | **13 workspace packages, 15 conformance modules** | **362/362** | **288/288** |

## Documentation

- [Examples guide](docs/examples.md) and [Bundled datasets](datasets/README.md)
- [Architecture](docs/architecture.md) and ADRs: [pure Blood runtime](docs/adr/0001-pure-blood-runtime.md), [Blood-native API](docs/adr/0002-blood-native-api.md), [Session/Tape autograd](docs/adr/0003-explicit-session-and-tape-for-autograd.md), [owned contiguous arrays](docs/adr/0004-owned-contiguous-arrays-first.md), [dev-only Python reference](docs/adr/0005-python-reference-is-dev-only.md)
- [Roadmap](docs/roadmap.md) (Stages 0 to 6 exit gates)
- [Parity program](docs/parity/README.md) and per-package scorecards under `docs/parity/`
- [Benchmarks](docs/benchmarks.md) and [Benchmark policy](docs/benchmark-policy.md)
- [Contributing](CONTRIBUTING.md)

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for the clean-room policy, isolated `--db` workflow, oracle fixture updates, and commit conventions.

Licensed under the [MIT License](LICENSE). Upstream reference libraries are not vendored and remain under their respective licenses; bundled datasets retain their original licenses noted in [datasets/README.md](datasets/README.md).
