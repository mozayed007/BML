#!/usr/bin/env python3
"""Generate bml.audio conformance fixtures from torchaudio 2.11.1+cpu / torch 2.16.0+cpu."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as AT

from common import (
    arr,
    make_fixture,
    package_version,
    write_module_fixtures,
)

torch.set_default_dtype(torch.float64)

MODULE = "audio"
GENERATOR = "reference/oracles/gen_audio.py"
TA_VERSION = package_version("torchaudio")
TORCH_VERSION = package_version("torch")
TOL_AUDIO = {"rtol": 1e-8, "atol": 1e-9}
TOL_MEL = {"rtol": 1e-6, "atol": 1e-7}


def _composite_signal(length: int, sr: float) -> torch.Tensor:
    t = np.arange(length, dtype=np.float64) / sr
    sig = (
        0.55 * np.sin(2.0 * np.pi * 440.0 * t + 0.2)
        + 0.30 * np.cos(2.0 * np.pi * 1100.0 * t - 0.4)
        + 0.15 * np.sin(2.0 * np.pi * 2300.0 * t + 0.7)
    )
    return torch.from_numpy(sig)


def build() -> list[dict[str, Any]]:
    _ = torchaudio.__version__
    fx: list[dict[str, Any]] = []

    sig64 = _composite_signal(64, 8000.0)
    sig96 = _composite_signal(96, 8000.0)

    # 1. stft (center=True & center=False, Hann periodic window, win_length < n_fft) + istft
    n_fft_1, hop_1, win_1 = 16, 4, 12
    win_t = torch.hann_window(win_1, periodic=True, dtype=torch.float64)
    st_c = torch.stft(
        sig64,
        n_fft=n_fft_1,
        hop_length=hop_1,
        win_length=win_1,
        window=win_t,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    st_nc = torch.stft(
        sig64,
        n_fft=n_fft_1,
        hop_length=hop_1,
        win_length=win_1,
        window=win_t,
        center=False,
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    rec_c = torch.istft(
        st_c,
        n_fft=n_fft_1,
        hop_length=hop_1,
        win_length=win_1,
        window=win_t,
        center=True,
        normalized=False,
        onesided=True,
        length=64,
    )
    fx.append(
        make_fixture(
            id="audio/stft_center_true_and_false",
            upstream_package="torch",
            upstream_version=TORCH_VERSION,
            upstream_function="torch.stft",
            operation="stft_istft",
            inputs={"signal": arr(sig64.numpy(), "f64")},
            options={"n_fft": n_fft_1, "hop_length": hop_1, "win_length": win_1, "length": 64},
            outputs={
                "re_center": arr(st_c.real.numpy(), "f64"),
                "im_center": arr(st_c.imag.numpy(), "f64"),
                "re_nocenter": arr(st_nc.real.numpy(), "f64"),
                "im_nocenter": arr(st_nc.imag.numpy(), "f64"),
                "istft_roundtrip": arr(rec_c.numpy(), "f64"),
            },
            comparators={
                "re_center": {"kind": "close", **TOL_AUDIO},
                "im_center": {"kind": "close", **TOL_AUDIO},
                "re_nocenter": {"kind": "close", **TOL_AUDIO},
                "im_nocenter": {"kind": "close", **TOL_AUDIO},
                "istft_roundtrip": {"kind": "close", **TOL_AUDIO},
            },
            tolerance=TOL_AUDIO,
            generator=GENERATOR,
            recipe="torch.stft(signal, n_fft=16, hop_length=4, win_length=12, periodic Hann, center=True/False) and torch.istft.",
            notes="centered window padding inside n_fft, reflect boundary padding, and NOLA overlap-add inverse",
        )
    )

    # 2. spectrogram (power=2.0 center=True & power=1.0 center=False)
    sp_pow = AT.Spectrogram(n_fft=16, win_length=16, hop_length=8, power=2.0, center=True)(sig64)
    sp_mag = AT.Spectrogram(n_fft=16, win_length=16, hop_length=8, power=1.0, center=False)(sig64)
    fx.append(
        make_fixture(
            id="audio/spectrogram_power_and_magnitude",
            upstream_package="torchaudio",
            upstream_version=TA_VERSION,
            upstream_function="torchaudio.transforms.Spectrogram",
            operation="spectrogram",
            inputs={"signal": arr(sig64.numpy(), "f64")},
            options={"n_fft": 16, "hop_length": 8, "win_length": 16},
            outputs={
                "power_center": arr(sp_pow.numpy(), "f64"),
                "mag_nocenter": arr(sp_mag.numpy(), "f64"),
            },
            comparators={
                "power_center": {"kind": "close", **TOL_AUDIO},
                "mag_nocenter": {"kind": "close", **TOL_AUDIO},
            },
            tolerance=TOL_AUDIO,
            generator=GENERATOR,
            recipe="torchaudio.transforms.Spectrogram(n_fft=16, hop_length=8, power=2.0 center=True and power=1.0 center=False).",
            notes="power and magnitude spectrograms",
        )
    )

    # 3. mel_filterbank (HTK unnormalized & Slaney unit-area normalized)
    # torchaudio returns (n_freqs, n_mels); bml.audio returns (n_mels, n_freqs)
    fb_htk = AF.melscale_fbanks(
        n_freqs=33,
        f_min=50.0,
        f_max=7600.0,
        n_mels=10,
        sample_rate=16000,
        norm=None,
        mel_scale="htk",
    ).T
    fb_slaney = AF.melscale_fbanks(
        n_freqs=33,
        f_min=50.0,
        f_max=7600.0,
        n_mels=10,
        sample_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    ).T
    fx.append(
        make_fixture(
            id="audio/mel_filterbank_htk_and_slaney",
            upstream_package="torchaudio",
            upstream_version=TA_VERSION,
            upstream_function="torchaudio.functional.melscale_fbanks",
            operation="mel_filterbank",
            inputs={"freq_bounds": arr(np.array([50.0, 7600.0], dtype=np.float64), "f64")},
            options={"f_min": 50.0, "f_max": 7600.0, "n_mels": 10, "n_fft": 64, "sample_rate": 16000},
            outputs={
                "fb_htk": arr(fb_htk.numpy(), "f64"),
                "fb_slaney": arr(fb_slaney.numpy(), "f64"),
            },
            comparators={
                "fb_htk": {"kind": "close", **TOL_MEL},
                "fb_slaney": {"kind": "close", **TOL_MEL},
            },
            tolerance=TOL_MEL,
            generator=GENERATOR,
            recipe="torchaudio.functional.melscale_fbanks(33, 50, 7600, 10, 16000, htk/None and slaney/slaney).T -> (10, 33).",
            notes="HTK and Slaney triangular mel filterbanks transposed to (n_mels, n_freqs)",
        )
    )

    # 4. mel_spectrogram
    mel_tf = AT.MelSpectrogram(
        sample_rate=8000,
        n_fft=32,
        win_length=32,
        hop_length=16,
        f_min=0.0,
        f_max=4000.0,
        n_mels=8,
        power=2.0,
        center=True,
        norm=None,
        mel_scale="htk",
    )
    mel_out = mel_tf(sig96)
    fx.append(
        make_fixture(
            id="audio/mel_spectrogram_htk",
            upstream_package="torchaudio",
            upstream_version=TA_VERSION,
            upstream_function="torchaudio.transforms.MelSpectrogram",
            operation="mel_spectrogram",
            inputs={"signal": arr(sig96.numpy(), "f64")},
            options={
                "sample_rate": 8000,
                "n_fft": 32,
                "hop_length": 16,
                "win_length": 32,
                "n_mels": 8,
                "f_min": 0.0,
                "f_max": 4000.0,
                "power": 2.0,
                "center": True,
            },
            outputs={"mel_spec": arr(mel_out.numpy(), "f64")},
            comparators={"mel_spec": {"kind": "close", **TOL_MEL}},
            tolerance=TOL_MEL,
            generator=GENERATOR,
            recipe="torchaudio.transforms.MelSpectrogram(sr=8000, n_fft=32, hop=16, n_mels=8, htk, power=2.0)(signal).",
            notes="(n_mels, n_frames) power mel spectrogram",
        )
    )

    # 5. amplitude_to_db (power & magnitude, with and without top_db)
    spec_in = torch.tensor(
        [
            [25.0, 4.0, 1.0, 0.01, 1.0e-12],
            [10.0, 0.5, 0.001, 1.0e-6, 1.0e-9],
            [2.0, 0.25, 0.05, 1.0e-4, 0.0],
        ],
        dtype=torch.float64,
    )
    db_pow_top = AT.AmplitudeToDB(stype="power", top_db=40.0)(spec_in)
    db_pow_none = AT.AmplitudeToDB(stype="power", top_db=None)(spec_in)
    db_mag_top = AT.AmplitudeToDB(stype="magnitude", top_db=60.0)(spec_in)
    fx.append(
        make_fixture(
            id="audio/amplitude_to_db_power_and_mag",
            upstream_package="torchaudio",
            upstream_version=TA_VERSION,
            upstream_function="torchaudio.transforms.AmplitudeToDB",
            operation="amplitude_to_db",
            inputs={"spec": arr(spec_in.numpy(), "f64")},
            options={"power_top_db": 40.0, "mag_top_db": 60.0},
            outputs={
                "power_db_top40": arr(db_pow_top.numpy(), "f64"),
                "power_db_unclamped": arr(db_pow_none.numpy(), "f64"),
                "mag_db_top60": arr(db_mag_top.numpy(), "f64"),
            },
            comparators={
                "power_db_top40": {"kind": "close", **TOL_AUDIO},
                "power_db_unclamped": {"kind": "close", **TOL_AUDIO},
                "mag_db_top60": {"kind": "close", **TOL_AUDIO},
            },
            tolerance=TOL_AUDIO,
            generator=GENERATOR,
            recipe="torchaudio.transforms.AmplitudeToDB(stype='power' top_db=40/None, stype='magnitude' top_db=60).",
            notes="amin clamping (1e-10 power, 1e-5 magnitude) and top_db dynamic range floor",
        )
    )

    # 6. mfcc & ortho dct_matrix
    dct_t = AF.create_dct(n_mfcc=6, n_mels=10, norm="ortho").T
    mfcc_tf = AT.MFCC(
        sample_rate=8000,
        n_mfcc=6,
        dct_type=2,
        norm="ortho",
        log_mels=False,
        melkwargs={
            "n_fft": 32,
            "win_length": 32,
            "hop_length": 16,
            "f_min": 0.0,
            "f_max": 4000.0,
            "n_mels": 10,
            "power": 2.0,
            "center": True,
            "norm": None,
            "mel_scale": "htk",
        },
    )
    mfcc_out = mfcc_tf(sig96)
    fx.append(
        make_fixture(
            id="audio/mfcc_and_dct_ortho",
            upstream_package="torchaudio",
            upstream_version=TA_VERSION,
            upstream_function="torchaudio.transforms.MFCC",
            operation="mfcc",
            inputs={"signal": arr(sig96.numpy(), "f64")},
            options={
                "sample_rate": 8000,
                "n_mfcc": 6,
                "n_fft": 32,
                "hop_length": 16,
                "win_length": 32,
                "n_mels": 10,
                "f_min": 0.0,
                "f_max": 4000.0,
                "top_db": 80.0,
                "center": True,
            },
            outputs={
                "dct": arr(dct_t.numpy(), "f64"),
                "mfcc": arr(mfcc_out.numpy(), "f64"),
            },
            comparators={
                "dct": {"kind": "close", **TOL_AUDIO},
                "mfcc": {"kind": "close", **TOL_MEL},
            },
            tolerance=TOL_MEL,
            generator=GENERATOR,
            recipe="torchaudio.functional.create_dct(6, 10, norm='ortho').T and torchaudio.transforms.MFCC(sr=8000, n_mfcc=6, n_mels=10).",
            notes="orthonormal DCT-II cepstral projection of dB power mel spectrogram (top_db=80)",
        )
    )

    # 7. resample (Hann-windowed sinc downsampling 12k->8k and upsampling 12k->16k on stereo [2, 48])
    t_wf = np.arange(48, dtype=np.float64) / 12000.0
    wf_np = np.vstack(
        [
            0.7 * np.sin(2.0 * np.pi * 500.0 * t_wf) + 0.2 * np.cos(2.0 * np.pi * 1500.0 * t_wf),
            0.5 * np.cos(2.0 * np.pi * 750.0 * t_wf - 0.3) - 0.25 * np.sin(2.0 * np.pi * 1800.0 * t_wf),
        ]
    )
    wf_t = torch.from_numpy(wf_np)
    down_8k = AF.resample(
        wf_t,
        orig_freq=12000,
        new_freq=8000,
        lowpass_filter_width=6,
        rolloff=0.99,
        resampling_method="sinc_interp_hann",
    )
    up_16k = AF.resample(
        wf_t,
        orig_freq=12000,
        new_freq=16000,
        lowpass_filter_width=6,
        rolloff=0.99,
        resampling_method="sinc_interp_hann",
    )
    fx.append(
        make_fixture(
            id="audio/resample_sinc_down_and_up",
            upstream_package="torchaudio",
            upstream_version=TA_VERSION,
            upstream_function="torchaudio.functional.resample",
            operation="resample",
            inputs={"waveform": arr(wf_t.numpy(), "f64")},
            options={"orig_sr": 12000, "down_sr": 8000, "up_sr": 16000},
            outputs={
                "down_8k": arr(down_8k.numpy(), "f64"),
                "up_16k": arr(up_16k.numpy(), "f64"),
            },
            comparators={
                "down_8k": {"kind": "close", **TOL_MEL},
                "up_16k": {"kind": "close", **TOL_MEL},
            },
            tolerance=TOL_MEL,
            generator=GENERATOR,
            recipe="torchaudio.functional.resample([2,48] @ 12kHz -> 8kHz and 16kHz, lowpass_filter_width=6, rolloff=0.99, sinc_interp_hann).",
            notes="multi-channel bandlimited Hann-windowed sinc resampling",
        )
    )

    return fx


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
