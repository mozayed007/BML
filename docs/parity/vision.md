# `bml.vision` scorecard

- Upstream reference: `torchvision` (`torchvision.transforms.functional`, `torchvision.ops`).
- Pinned oracle version: `torchvision==0.29.2+cpu` (paired with `torch==2.16.0+cpu` and `pillow==13.0.0` in `reference/.venv-vision-audio`).
- Blood package state: built with **8 passing unit tests** and **8 passing torchvision 0.29.2+cpu cassettes** (`vision/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

`ImageTensor` stores floating pixel planes in planar `CHW` order (`f64` in `[0, 1]` for standard image conversion from `u8` HWC buffers). Deterministic spatial and color transforms compare directly against `torchvision.transforms.functional` tensor paths (`antialias=False` on bilinear/nearest resize). Stochastic transforms expose deterministic parameter/draw entry points (`random_crop_at`, `random_horizontal_flip_draw`, `color_jitter_factors`) alongside `SplitMix64`-seeded wrappers. Detection NMS breaks score ties deterministically by lowest box index.

## API families

| API family | Status | Implementation | Oracle evidence (8 cassettes) |
| --- | --- | --- | --- |
| `ImageTensor` (`CHW` planar f64, `u8` HWC conversion, pure-Blood binary/ASCII `PPM` P6/P3 and `PGM` P5/P2 encode/decode, `to_nchw_leaf` `bml.torch` bridge) | adapted | built (zero Pillow/libpng runtime dependency) | `vision_tests.blood` round-trip/corruption tests + `bml.examples` exact PPM round-trip |
| Deterministic spatial transforms (`resize_nearest`, `resize_bilinear`, `crop`, `center_crop`, `pad_constant`, `horizontal_flip`, `vertical_flip`) | parity | built (matches torchvision tensor `align_corners=False`, `antialias=False`) | 4 cassettes pass (`resize_nearest_up_and_down`, `resize_bilinear_up_and_down`, `crop_center_crop_and_pad`, `normalize_and_flips`) |
| Photometric & channel transforms (`normalize`, `to_grayscale`, `to_grayscale_channels`, `adjust_brightness`, `adjust_contrast`, `adjust_saturation`, `color_jitter_factors`) | parity | built (ITU-R BT.601 luminance weights `0.2989, 0.5870, 0.1140`) | 3 cassettes pass (`normalize_and_flips`, `to_grayscale_1ch_and_3ch`, `color_jitter_factors`) |
| Seeded random augmentations (`random_crop`, `random_horizontal_flip`, `color_jitter`) | adapted | built (`SplitMix64` draws delegating to parity-checked deterministic kernels) | unit tests + deterministic draw helpers covered by cassettes |
| Detection ops (`Box`, `box_area`, pairwise `box_iou`, `nms` with lowest-index tie-break) | parity | built | 2 cassettes pass (`box_iou_pairwise`, `nms_with_score_ties`) |
| Local dataset batching & CNN model (`ImageDataset`, `ImageBatch`, `SmallConvNet` over `bml.torch` `Conv2d` + `MaxPool2d` + `Linear`, sealed `BMV1` weights) | adapted | built | `vision_tests.blood` end-to-end training & bit-exact `BMV1` reload test |
| PNG/JPEG compressed codecs, large ResNet/ViT backbones, video decoding | pending | not started | none yet |

## Explicit exclusions

- PIL/Pillow, C++/CUDA `torchvision` extensions, and Python dataset/DataLoader classes at runtime.
- Network dataset/checkpoint downloads, pickle serialization, and plotting.
