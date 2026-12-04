# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy observation helpers shared by VLA adapters and preprocessors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from physicalai.inference.constants import IMAGES, TASK

_IMAGES_PREFIX = f"{IMAGES}."
_OBSERVATION_IMAGES_PREFIX = f"observation.{IMAGES}."
_BATCH_IMAGE_NDIM = 4
_IMAGE_NDIM = 3
_GRAYSCALE_CHANNELS = 1
_RGB_CHANNELS = 3
_RGBA_CHANNELS = 4
_CHANNEL_COUNTS = frozenset({_GRAYSCALE_CHANNELS, _RGB_CHANNELS, _RGBA_CHANNELS})
_UNIT_SCALE_MAX = 1.0
_UINT8_MAX = 255.0


def extract_images(
    inputs: Mapping[str, Any],
    *,
    default_camera: str | None = None,
) -> dict[str, Any]:
    """Collect camera images from nested and dotted observation keys.

    Reads ``inputs.get("images")`` when it is a mapping (or maps a lone
    non-mapping value to ``default_camera`` when provided), then merges any
    top-level ``images.<camera>`` and ``observation.images.<camera>`` entries.

    Args:
        inputs: Raw observation mapping.
        default_camera: Camera name assigned to a lone non-mapping ``"images"``
            value. Ignored when ``None``.

    Returns:
        Dictionary mapping camera names to their image values.
    """
    images: dict[str, Any] = {}
    nested = inputs.get(IMAGES)
    if isinstance(nested, Mapping):
        for camera, image in nested.items():
            images[str(camera)] = image
    elif nested is not None and default_camera is not None:
        images[default_camera] = nested

    for key, value in inputs.items():
        if key.startswith(_IMAGES_PREFIX):
            camera = key.removeprefix(_IMAGES_PREFIX)
            if camera:
                images[camera] = value
        elif key.startswith(_OBSERVATION_IMAGES_PREFIX):
            camera = key.removeprefix(_OBSERVATION_IMAGES_PREFIX)
            if camera:
                images[camera] = value

    return images


def to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize an image array into contiguous ``(H, W, 3)`` ``uint8`` RGB.

    Squeezes a leading batch dimension of size 1 for 4D inputs, validates that
    the result is 3D, transposes ``CHW`` to ``HWC`` when
    ``shape[0] in {1, 3, 4}`` and ``shape[-1] not in {1, 3, 4}``, converts
    non-``uint8`` values (scaling floats with ``nanmax <= 1.0`` by 255,
    clipping to ``[0, 255]``, rounding with ``np.rint``, and casting to
    ``uint8``), expands 1-channel grayscale to 3 channels, drops alpha
    channels, and returns a C-contiguous array.

    Args:
        image: Input image array in HWC or CHW layout (optionally with batch
            dimension 1).

    Returns:
        Contiguous ``(H, W, 3)`` ``np.uint8`` image array.

    Raises:
        ValueError: If the image is not 3D (after squeezing a unit batch
            dimension) or does not have 1, 3, or 4 channels.
    """
    arr = np.asarray(image)
    if arr.ndim == _BATCH_IMAGE_NDIM and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != _IMAGE_NDIM:
        msg = f"Expected a 3D image (or 4D with batch size 1), got shape {arr.shape}"
        raise ValueError(msg)

    if arr.shape[0] in _CHANNEL_COUNTS and arr.shape[-1] not in _CHANNEL_COUNTS:
        arr = np.transpose(arr, (1, 2, 0))

    if arr.dtype != np.uint8:
        if arr.size == 0:
            arr = arr.astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.floating):
            scale = _UINT8_MAX if float(np.nanmax(arr)) <= _UNIT_SCALE_MAX else 1.0
            arr = np.rint(np.clip(arr * scale, 0.0, _UINT8_MAX)).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, int(_UINT8_MAX)).astype(np.uint8)

    channels = arr.shape[-1]
    if channels == _GRAYSCALE_CHANNELS:
        arr = np.repeat(arr, _RGB_CHANNELS, axis=-1)
    elif channels == _RGBA_CHANNELS:
        arr = arr[..., :_RGB_CHANNELS]
    elif channels != _RGB_CHANNELS:
        msg = f"Expected 1, 3, or 4 image channels, got {channels} (shape {arr.shape})"
        raise ValueError(msg)

    return np.ascontiguousarray(arr)


def extract_task(inputs: Mapping[str, Any]) -> str:
    """Extract a task prompt string from ``inputs["task"]``.

    Unwraps a single-element :class:`numpy.ndarray` or non-string sequence.

    Args:
        inputs: Raw observation mapping.

    Returns:
        The task prompt string.

    Raises:
        KeyError: If ``"task"`` is missing or does not unwrap to a ``str``.
    """
    raw: Any = inputs.get(TASK)
    if isinstance(raw, np.ndarray):
        if raw.size == 1:
            raw = raw.item()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) and len(raw) == 1:
        raw = raw[0]

    if not isinstance(raw, str):
        msg = f"Expected string {TASK!r} in inputs"
        raise KeyError(msg)

    return str(raw)


__all__ = ["extract_images", "extract_task", "to_hwc_uint8"]
