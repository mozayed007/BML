# `bml.audio` scorecard

- Upstream reference: `torchaudio` (`torchaudio.functional`, `torchaudio.transforms`, and `torch.stft`/`torch.istft`).
- Pinned oracle version: `torchaudio==2.11.1+cpu` (paired with `torch==2.16.0+cpu` in `reference/.venv-vision-audio`).
- Blood package state: built with **7 passing unit tests** and **7 passing torchaudio 2.11.1+cpu cassettes** (`audio/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

`Waveform` stores multi-channel planar samples `(channels, num_frames)` with explicit `sample_rate: u64`. Pure-Blood RIFF/WAVE PCM16 encode/decode handles mono and stereo streams and skips word-aligned non-audio RIFF metadata chunks cleanly. Spectral transforms (`stft`, `spectrogram`, `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, orthonormal DCT-II `mfcc`, Kaiser-approximated Hann-windowed sinc `resample_sinc`) match `torchaudio` frame counts, reflect center-padding, HTK and Slaney mel scales, and decibel clamping.

## API families

| API family | Status | Implementation | Oracle evidence (7 cassettes) |
| --- | --- | --- | --- |
| `Waveform` & pure-Blood RIFF/WAVE PCM16 I/O (`encode_wav_pcm16`, `decode_wav_pcm16`) | adapted | built (mono/stereo, metadata chunk skipping, corruption/truncation rejection) | `audio_tests.blood` stereo/corruption tests + `bml.examples` WAV round-trip |
| Windowing, STFT, ISTFT, and spectrogram (`hann_window`, `stft`, `stft_windowed`, `istft`, `istft_windowed`, `spectrogram`) | parity | built (reflect padding when `center=true`, exact Cola overlap-add `istft`) | 2 cassettes pass (`stft_center_true_and_false`, `spectrogram_power_and_magnitude`) |
| Mel filterbanks, mel spectrogram, dB scaling, and MFCC (`mel_filterbank`, `mel_filterbank_ex` `Htk`/`Slaney` + Slaney area norm, `mel_spectrogram`, `amplitude_to_db`, `dct_matrix`, `mfcc`) | parity | built | 4 cassettes pass (`mel_filterbank_htk_and_slaney`, `mel_spectrogram_htk`, `amplitude_to_db_power_and_mag`, `mfcc_and_dct_ortho`) |
| Resampling (`resample`, `resample_sinc`, `resample_linear`) | adapted | built (bandlimited windowed-sinc polyphase resampling + fast linear option) | `resample_sinc_down_and_up` passes |
| Audio augmentation (`time_masking`, `freq_masking`, `add_noise` + deterministic range/injected helpers) | adapted | built (`SplitMix64` seeded wrappers over deterministic kernels) | `audio_tests.blood` unit tests |
| Local dataset batching & classifier (`AudioFeatureConfig`, `extract_mfcc_summary`, `AudioDataset`, `AudioBatch`, `AudioClassifier` MLP with sealed `BMA1` persistence) | adapted | built | `audio_tests.blood` training & bit-exact `BMA1` reload test |
| FLAC/MP3/Opus codecs, RNN-T/Conformer speech models, optional FFmpeg FFI | pending | not started | none yet |

## Explicit exclusions

- Python SoX/FFmpeg bindings and `torchaudio` runtime backend dispatch.
- Network dataset/model downloads, pickle checkpoints, notebook audio widgets, and plotting.
