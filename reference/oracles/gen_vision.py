#!/usr/bin/env python3
"""Generate bml.vision conformance fixtures from torchvision 0.29.2+cpu."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torchvision
import torchvision.ops as tv_ops
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from common import (
    TOL_EXACT_COPY,
    TOL_F64,
    arr,
    make_fixture,
    package_version,
    write_module_fixtures,
)

torch.set_default_dtype(torch.float64)

MODULE = "vision"
GENERATOR = "reference/oracles/gen_vision.py"
UPSTREAM = "torchvision"
VERSION = package_version("torchvision")
TOL_VISION = {"rtol": 1e-10, "atol": 1e-11}
TOL_GRAY = {"rtol": 1e-6, "atol": 1e-7}


def _sample_rgb_4x5() -> torch.Tensor:
    vals = np.array(
        [
            # R
            [
                [0.10, 0.25, 0.40, 0.75, 0.90],
                [0.15, 0.50, 0.35, 0.60, 0.80],
                [0.85, 0.30, 0.20, 0.45, 0.55],
                [0.05, 0.65, 0.95, 0.25, 0.70],
            ],
            # G
            [
                [0.20, 0.35, 0.55, 0.30, 0.60],
                [0.45, 0.10, 0.80, 0.50, 0.25],
                [0.30, 0.70, 0.65, 0.15, 0.85],
                [0.90, 0.40, 0.20, 0.75, 0.35],
            ],
            # B
            [
                [0.80, 0.15, 0.25, 0.50, 0.30],
                [0.60, 0.75, 0.10, 0.40, 0.95],
                [0.20, 0.55, 0.90, 0.70, 0.15],
                [0.35, 0.25, 0.45, 0.85, 0.50],
            ],
        ],
        dtype=np.float64,
    )
    return torch.from_numpy(vals)


def _sample_rgb_5x6() -> torch.Tensor:
    grid = np.linspace(0.05, 0.95, 3 * 5 * 6, dtype=np.float64).reshape(3, 5, 6)
    # Permute deterministically so channels and spatial axes are non-separable
    perm = ((np.arange(90) * 17 + 7) % 90)
    vals = grid.ravel()[perm].reshape(3, 5, 6)
    return torch.from_numpy(vals)


def build() -> list[dict[str, Any]]:
    _ = torchvision.__version__
    fx: list[dict[str, Any]] = []
    img45 = _sample_rgb_4x5()
    img56 = _sample_rgb_5x6()

    # 1. resize_nearest
    near_up = TF.resize(img45, [7, 8], interpolation=InterpolationMode.NEAREST, antialias=False)
    near_dn = TF.resize(img45, [2, 3], interpolation=InterpolationMode.NEAREST, antialias=False)
    fx.append(
        make_fixture(
            id="vision/resize_nearest_up_and_down",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.transforms.functional.resize",
            operation="resize_nearest",
            inputs={"img": arr(img45.numpy(), "f64")},
            options={"up_h": 7, "up_w": 8, "down_h": 2, "down_w": 3},
            outputs={
                "upsampled": arr(near_up.numpy(), "f64"),
                "downsampled": arr(near_dn.numpy(), "f64"),
            },
            comparators={
                "upsampled": {"kind": "close", **TOL_EXACT_COPY},
                "downsampled": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="TF.resize(img [3,4,5], [7,8] and [2,3], interpolation=NEAREST, antialias=False).",
            notes="floor(dst * in_dim / out_dim) nearest-neighbor coordinate mapping",
        )
    )

    # 2. resize_bilinear
    bil_up = TF.resize(img45, [6, 7], interpolation=InterpolationMode.BILINEAR, antialias=False)
    bil_dn = TF.resize(img45, [2, 3], interpolation=InterpolationMode.BILINEAR, antialias=False)
    fx.append(
        make_fixture(
            id="vision/resize_bilinear_up_and_down",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.transforms.functional.resize",
            operation="resize_bilinear",
            inputs={"img": arr(img45.numpy(), "f64")},
            options={"up_h": 6, "up_w": 7, "down_h": 2, "down_w": 3},
            outputs={
                "upsampled": arr(bil_up.numpy(), "f64"),
                "downsampled": arr(bil_dn.numpy(), "f64"),
            },
            comparators={
                "upsampled": {"kind": "close", **TOL_VISION},
                "downsampled": {"kind": "close", **TOL_VISION},
            },
            tolerance=TOL_VISION,
            generator=GENERATOR,
            recipe="TF.resize(img [3,4,5], [6,7] and [2,3], interpolation=BILINEAR, antialias=False).",
            notes="align_corners=False half-pixel center bilinear interpolation",
        )
    )

    # 3. crop, center_crop, pad_constant
    cropped = TF.crop(img56, top=1, left=2, height=3, width=3)
    cc_inner = TF.center_crop(img56, [2, 3])
    cc_padded = TF.center_crop(img56, [7, 8])
    # TF.pad order is [left, top, right, bottom]; bml.vision.pad_constant takes (top, bottom, left, right)
    padded = TF.pad(img56, [2, 1, 1, 2], fill=0.25)
    fx.append(
        make_fixture(
            id="vision/crop_center_crop_and_pad",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.transforms.functional.center_crop",
            operation="crop_center_pad",
            inputs={"img": arr(img56.numpy(), "f64")},
            options={
                "crop_top": 1,
                "crop_left": 2,
                "crop_h": 3,
                "crop_w": 3,
                "cc_inner_h": 2,
                "cc_inner_w": 3,
                "cc_pad_h": 7,
                "cc_pad_w": 8,
                "pad_top": 1,
                "pad_bottom": 2,
                "pad_left": 2,
                "pad_right": 1,
                "pad_fill": 0.25,
            },
            outputs={
                "cropped": arr(cropped.numpy(), "f64"),
                "center_inner": arr(cc_inner.numpy(), "f64"),
                "center_padded": arr(cc_padded.numpy(), "f64"),
                "padded": arr(padded.numpy(), "f64"),
            },
            comparators={
                "cropped": {"kind": "close", **TOL_EXACT_COPY},
                "center_inner": {"kind": "close", **TOL_EXACT_COPY},
                "center_padded": {"kind": "close", **TOL_EXACT_COPY},
                "padded": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="TF.crop, TF.center_crop ([2,3] round-half-to-even and [7,8] zero-padded), and TF.pad constant 0.25.",
            notes="spatial crop, center_crop, and asymmetric constant padding",
        )
    )

    # 4. normalize, horizontal_flip, vertical_flip
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    normed = TF.normalize(img45, mean=mean, std=std)
    hflip = TF.hflip(img45)
    vflip = TF.vflip(img45)
    fx.append(
        make_fixture(
            id="vision/normalize_and_flips",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.transforms.functional.normalize",
            operation="normalize_flips",
            inputs={"img": arr(img45.numpy(), "f64")},
            options={"mean": mean, "std": std},
            outputs={
                "normalized": arr(normed.numpy(), "f64"),
                "hflipped": arr(hflip.numpy(), "f64"),
                "vflipped": arr(vflip.numpy(), "f64"),
            },
            comparators={
                "normalized": {"kind": "close", **TOL_F64},
                "hflipped": {"kind": "close", **TOL_EXACT_COPY},
                "vflipped": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="TF.normalize(ImageNet mean/std), TF.hflip, and TF.vflip on [3,4,5] RGB tensor.",
            notes="channelwise standardization and spatial flips",
        )
    )

    # 5. to_grayscale (1-channel and 3-channel)
    g1 = TF.rgb_to_grayscale(img45, num_output_channels=1)
    g3 = TF.rgb_to_grayscale(img45, num_output_channels=3)
    fx.append(
        make_fixture(
            id="vision/to_grayscale_1ch_and_3ch",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.transforms.functional.rgb_to_grayscale",
            operation="to_grayscale",
            inputs={"img": arr(img45.numpy(), "f64")},
            options={},
            outputs={
                "gray_1ch": arr(g1.numpy(), "f64"),
                "gray_3ch": arr(g3.numpy(), "f64"),
            },
            comparators={
                "gray_1ch": {"kind": "close", **TOL_GRAY},
                "gray_3ch": {"kind": "close", **TOL_GRAY},
            },
            tolerance=TOL_GRAY,
            generator=GENERATOR,
            recipe="TF.rgb_to_grayscale(img, num_output_channels=1 and 3) using ITU-R BT.601 weights.",
            notes="0.2989*R + 0.5870*G + 0.1140*B luminance projection",
        )
    )

    # 6. color_jitter_factors (brightness, contrast, saturation)
    b_only = TF.adjust_brightness(img45, 1.25)
    c_only = TF.adjust_contrast(img45, 0.75)
    s_only = TF.adjust_saturation(img45, 1.40)
    jit = TF.adjust_saturation(TF.adjust_contrast(TF.adjust_brightness(img45, 1.15), 0.85), 1.30)
    fx.append(
        make_fixture(
            id="vision/color_jitter_factors",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.transforms.functional.adjust_contrast",
            operation="color_jitter_factors",
            inputs={"img": arr(img45.numpy(), "f64")},
            options={
                "bright_only": 1.25,
                "contrast_only": 0.75,
                "sat_only": 1.40,
                "jitter_b": 1.15,
                "jitter_c": 0.85,
                "jitter_s": 1.30,
            },
            outputs={
                "bright": arr(b_only.numpy(), "f64"),
                "contrast": arr(c_only.numpy(), "f64"),
                "saturation": arr(s_only.numpy(), "f64"),
                "jittered": arr(jit.numpy(), "f64"),
            },
            comparators={
                "bright": {"kind": "close", **TOL_GRAY},
                "contrast": {"kind": "close", **TOL_GRAY},
                "saturation": {"kind": "close", **TOL_GRAY},
                "jittered": {"kind": "close", **TOL_GRAY},
            },
            tolerance=TOL_GRAY,
            generator=GENERATOR,
            recipe="TF.adjust_{brightness, contrast, saturation} individually and chained in canonical brightness->contrast->saturation order.",
            notes="clamped [0, 1] photometric transforms",
        )
    )

    # 7. box_iou
    b1 = torch.tensor(
        [
            [0.0, 0.0, 10.0, 10.0],
            [5.0, 5.0, 15.0, 15.0],
            [2.0, 2.0, 8.0, 8.0],
            [20.0, 20.0, 30.0, 30.0],
        ],
        dtype=torch.float64,
    )
    b2 = torch.tensor(
        [
            [0.0, 0.0, 10.0, 10.0],
            [10.0, 0.0, 20.0, 10.0],
            [4.0, 4.0, 12.0, 12.0],
        ],
        dtype=torch.float64,
    )
    iou = tv_ops.box_iou(b1, b2)
    fx.append(
        make_fixture(
            id="vision/box_iou_pairwise",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.ops.box_iou",
            operation="box_iou",
            inputs={"boxes1": arr(b1.numpy(), "f64"), "boxes2": arr(b2.numpy(), "f64")},
            options={},
            outputs={"iou": arr(iou.numpy(), "f64")},
            comparators={"iou": {"kind": "close", **TOL_F64}},
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="torchvision.ops.box_iou(boxes1 [4,4], boxes2 [3,4]) covering identical, overlapping, touching-edge, and disjoint boxes.",
            notes="pairwise intersection-over-union matrix",
        )
    )

    # 8. nms (including exact score ties broken by lowest index)
    nms_boxes = torch.tensor(
        [
            [0.0, 0.0, 10.0, 10.0],    # idx 0: score 0.90 (kept)
            [1.0, 1.0, 10.5, 10.5],    # idx 1: score 0.75 (overlaps idx 0 strongly -> suppressed at 0.5 & 0.3)
            [20.0, 20.0, 30.0, 30.0],  # idx 2: score 0.75 (tied! disjoint from 0 -> kept before idx 3)
            [21.0, 21.0, 30.0, 30.0],  # idx 3: score 0.75 (tied! IoU with idx 2 = 81/100 = 0.81 -> suppressed)
            [24.0, 24.0, 34.0, 34.0],  # idx 4: score 0.60 (IoU with idx 2 = 36/164 = 0.2195 -> kept at 0.3 & 0.5)
            [22.0, 22.0, 32.0, 32.0],  # idx 5: score 0.40 (IoU with idx 2 = 64/136 = 0.4706 -> kept at 0.5, suppressed at 0.3)
        ],
        dtype=torch.float64,
    )
    nms_scores = torch.tensor([0.90, 0.75, 0.75, 0.75, 0.60, 0.40], dtype=torch.float64)
    keep_05 = tv_ops.nms(nms_boxes, nms_scores, 0.5).to(torch.int64)
    keep_03 = tv_ops.nms(nms_boxes, nms_scores, 0.3).to(torch.int64)
    fx.append(
        make_fixture(
            id="vision/nms_with_score_ties",
            upstream_package=UPSTREAM,
            upstream_version=VERSION,
            upstream_function="torchvision.ops.nms",
            operation="nms",
            inputs={"boxes": arr(nms_boxes.numpy(), "f64"), "scores": arr(nms_scores.numpy(), "f64")},
            options={"thr_hi": 0.5, "thr_lo": 0.3},
            outputs={
                "keep_0p5": arr(keep_05.numpy(), "i64"),
                "keep_0p3": arr(keep_03.numpy(), "i64"),
            },
            comparators={
                "keep_0p5": {"kind": "int_exact"},
                "keep_0p3": {"kind": "int_exact"},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="torchvision.ops.nms(boxes, scores, iou_threshold=0.5 and 0.3) with tied scores [0.90, 0.75, 0.75, 0.75, 0.60, 0.40].",
            notes="greedy NMS with stable lowest-index tie-breaking",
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
