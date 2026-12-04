# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy observation helpers shared by VLA adapters and preprocessors."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from physicalai.inference.constants import IMAGES, STATE, TASK

_IMAGES_PREFIX = f"{IMAGES}."
_OBSERVATION_IMAGES_PREFIX = f"observation.{IMAGES}."
_OBSERVATION_STATE = f"observation.{STATE}"
_BATCH_IMAGE_NDIM = 4
_IMAGE_NDIM = 3
_VECTOR_BATCH_NDIM = 2
_SLICE_BOUNDS = 2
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


def _parse_slices(
    value: object,
    *,
    label: str,
    prefix: str | None = None,
    require_non_empty: bool = False,
    non_overlapping: bool = False,
    contiguous: bool = False,
) -> dict[str, tuple[int, int]]:
    if not isinstance(value, Mapping) or (require_non_empty and not value):
        msg = f"Invalid {label} mapping."
        raise ValueError(msg)
    slices: dict[str, tuple[int, int]] = {}
    for key, bounds in value.items():
        if not isinstance(key, str) or (prefix is not None and not key.startswith(prefix)):
            msg = f"Invalid {label} key {key!r}."
            raise ValueError(msg)
        if isinstance(bounds, Mapping):
            if "start" not in bounds or "end" not in bounds:
                msg = f"Invalid slice for {key!r}: {bounds!r}."
                raise ValueError(msg)
            raw_start, raw_end = bounds["start"], bounds["end"]
        elif isinstance(bounds, (list, tuple)) and len(bounds) == _SLICE_BOUNDS:
            raw_start, raw_end = bounds
        else:
            msg = f"Invalid slice for {key!r}: {bounds!r}."
            raise ValueError(msg)
        if type(raw_start) is not int or type(raw_end) is not int or not 0 <= raw_start < raw_end:
            msg = f"Invalid slice for {key!r}: {bounds!r}."
            raise ValueError(msg)
        slices[key] = (raw_start, raw_end)
    if non_overlapping or contiguous:
        end = 0
        for start, stop in sorted(slices.values()):
            if start < end or (contiguous and start != end):
                msg = f"Overlapping or incomplete {label} slices."
                raise ValueError(msg)
            end = stop
    return slices


@dataclass(frozen=True)
class ModalityIoSpec:
    """Map named camera, state, and action modalities to Runtime channels and vector slices.

    Attributes:
        cameras: Policy video key to Runtime camera name.
        state: Policy state key to its ``[start, end)`` slice of the Runtime state vector.
        action: Policy action key to its ``[start, end)`` slice of the flat Runtime action.
    """

    cameras: dict[str, str]
    state: dict[str, tuple[int, int]]
    action: dict[str, tuple[int, int]]

    def __post_init__(self) -> None:
        """Normalize camera, state, and action mappings and validate slice bounds.

        Raises:
            ValueError: If any camera mapping or slice bound is malformed.
        """
        if not isinstance(self.cameras, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in self.cameras.items()
        ):
            msg = "Cameras must map string video keys to string Runtime camera names."
            raise ValueError(msg)
        object.__setattr__(self, "cameras", dict(self.cameras))
        object.__setattr__(self, "state", _parse_slices(self.state, label="state"))
        object.__setattr__(self, "action", _parse_slices(self.action, label="action"))

    @property
    def state_dim(self) -> int:
        """Length of the Runtime state vector (``0`` when *state* is empty)."""
        return max((end for _, end in self.state.values()), default=0)

    @property
    def action_dim(self) -> int:
        """Length of one flat Runtime action vector (``0`` when *action* is empty)."""
        return max((end for _, end in self.action.values()), default=0)

    def validate(
        self,
        *,
        require_prefixes: bool = False,
        allow_empty_state: bool = True,
        contiguous_action: bool = False,
    ) -> None:
        """Enforce stricter modality naming and slice coverage rules.

        Raises:
            ValueError: If any enabled constraint is violated.
        """
        if require_prefixes:
            if not self.cameras:
                msg = "At least one explicit camera mapping is required."
                raise ValueError(msg)
            if any(not k.startswith("video.") or not v for k, v in self.cameras.items()):
                msg = "Cameras must map video.<key> names to non-empty Runtime camera names."
                raise ValueError(msg)
        _parse_slices(
            self.state,
            label="state",
            prefix="state." if require_prefixes else None,
            require_non_empty=not allow_empty_state,
            non_overlapping=require_prefixes or contiguous_action,
            contiguous=False,
        )
        _parse_slices(
            self.action,
            label="action",
            prefix="action." if require_prefixes else None,
            require_non_empty=require_prefixes or contiguous_action,
            non_overlapping=require_prefixes or contiguous_action,
            contiguous=contiguous_action,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping.

        Returns:
            Dictionary with ``cameras``, ``state``, and ``action`` entries.
        """
        return {
            "cameras": dict(self.cameras),
            "state": {key: list(bounds) for key, bounds in self.state.items()},
            "action": {key: list(bounds) for key, bounds in self.action.items()},
        }

    @classmethod
    def from_dict(
        cls,
        data: Any,  # noqa: ANN401  # ruff: ignore[noqa-comments] - validates untrusted JSON input.
        *,
        require_prefixes: bool = False,
        allow_empty_state: bool = True,
        contiguous_action: bool = False,
    ) -> ModalityIoSpec:
        """Build and validate a :class:`ModalityIoSpec` from a JSON-like mapping.

        Args:
            data: Mapping containing ``cameras``, ``state``, and ``action``.
            require_prefixes: Enforce ``video.``, ``state.``, and ``action.`` prefixes and non-empty cameras.
            allow_empty_state: Allow an empty ``state`` mapping when ``True``.
            contiguous_action: Require non-empty, contiguous ``[0, action_dim)`` action slices.

        Returns:
            Validated :class:`ModalityIoSpec`.

        Raises:
            ValueError: If *data* is not a valid mapping or fails validation.
        """
        if not isinstance(data, Mapping) or set(data) != {"cameras", "state", "action"}:
            msg = "I/O mapping needs cameras, state, and action entries."
            raise ValueError(msg)
        spec = cls(
            cameras=data["cameras"],
            state=_parse_slices(data["state"], label="state"),
            action=_parse_slices(data["action"], label="action"),
        )
        spec.validate(
            require_prefixes=require_prefixes,
            allow_empty_state=allow_empty_state,
            contiguous_action=contiguous_action,
        )
        return spec

    @classmethod
    def from_modality_json(cls, path: Path) -> ModalityIoSpec:
        """Derive a :class:`ModalityIoSpec` from a dataset's ``meta/modality.json``.

        Returns:
            The I/O mapping recorded in *path*.
        """
        modality = json.loads(Path(path).read_text(encoding="utf-8"))
        cameras = {
            str(key): str(spec.get("original_key", f"{_OBSERVATION_IMAGES_PREFIX}{key}")).removeprefix(
                _OBSERVATION_IMAGES_PREFIX
            )
            for key, spec in modality["video"].items()
        }
        return cls(
            cameras=cameras,
            state=_parse_slices(modality["state"], label="state"),
            action=_parse_slices(modality["action"], label="action"),
        )


def _normalize_video_frame(raw_image: object, *, strict_unit_float: bool) -> np.ndarray:
    if not strict_unit_float:
        return to_hwc_uint8(np.asarray(raw_image))
    arr = np.asarray(raw_image)
    if not arr.size or not np.isfinite(arr).all():
        msg = "Camera images need finite pixel values and 1, 3, or 4 channels."
        raise ValueError(msg)
    if arr.dtype != np.uint8 and (
        not np.issubdtype(arr.dtype, np.floating) or float(arr.min()) < 0.0 or float(arr.max()) > _UNIT_SCALE_MAX
    ):
        msg = "Images must be uint8 [0,255] or floating point [0,1]."
        raise ValueError(msg)
    try:
        return to_hwc_uint8(arr)
    except ValueError as exc:
        msg = f"Invalid camera images: {exc}"
        raise ValueError(msg) from exc


def _split_state(
    inputs: Mapping[str, Any],
    io: ModalityIoSpec,
    *,
    strict_unit_float: bool,
) -> dict[str, np.ndarray]:
    if not io.state:
        return {}
    raw_state = inputs.get(STATE, inputs.get(_OBSERVATION_STATE))
    if raw_state is None:
        msg = "Observation is missing 'state'."
        raise KeyError(msg)
    vector = np.asarray(raw_state, dtype=np.float32)
    if strict_unit_float:
        if vector.ndim == _VECTOR_BATCH_NDIM and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1 or vector.size < io.state_dim or not np.isfinite(vector).all():
            msg = f"Observation state must be a finite single vector covering {io.state_dim} values."
            raise ValueError(msg)
    else:
        vector = vector.reshape(-1)
        if vector.size < io.state_dim:
            msg = f"State has {vector.size} values; mapping needs {io.state_dim}."
            raise ValueError(msg)
    return {key: vector[start:end][np.newaxis].copy() for key, (start, end) in io.state.items()}


def split_observation(
    inputs: Mapping[str, Any],
    io: ModalityIoSpec,
    *,
    video_batch_axis: bool = False,
    single_camera_fallback: bool = False,
    strict_unit_float: bool = False,
) -> dict[str, Any]:
    """Split a Runtime observation dict into named ``video``, ``state``, and ``task`` groups.

    Args:
        inputs: Raw Runtime observation mapping.
        io: Modality I/O mapping defining cameras and state slices.
        video_batch_axis: Prepend a leading batch axis of 1 to each video frame (``(1, H, W, 3)``).
        single_camera_fallback: Map a lone non-mapping ``inputs["images"]`` value to the single
            configured camera when ``len(io.cameras) == 1``.
        strict_unit_float: Enforce finite pixels in uint8 or float ``[0, 1]``, finite 1D (or
            batched-1) state vectors, and raise :class:`ValueError` for invalid tasks.

    Returns:
        Dictionary ``{"video": ..., "state": ..., "task": ...}``.

    Raises:
        KeyError: If a required camera, state, or task (when ``strict_unit_float=False``) is missing.
        ValueError: If image, state, or task values are invalid.
    """
    default_camera = next(iter(io.cameras.values())) if single_camera_fallback and len(io.cameras) == 1 else None
    images = extract_images(inputs, default_camera=default_camera)
    video: dict[str, np.ndarray] = {}
    for key, camera in io.cameras.items():
        if camera not in images:
            msg = f"Observation is missing camera {camera!r} for video key {key!r}."
            raise KeyError(msg)
        frame = _normalize_video_frame(images[camera], strict_unit_float=strict_unit_float)
        video[key] = frame[np.newaxis] if video_batch_axis else frame

    state = _split_state(inputs, io, strict_unit_float=strict_unit_float)

    if strict_unit_float:
        try:
            task = extract_task(inputs)
        except KeyError as exc:
            msg = "Observation requires a task instruction string."
            raise ValueError(msg) from exc
    else:
        task = extract_task(inputs)

    return {"video": video, "state": state, "task": task}


def pack_action_chunk(
    actions: Mapping[str, Any],
    io: ModalityIoSpec,
    *,
    strict_finite: bool = False,
) -> np.ndarray:
    """Pack per-key policy actions into one flat Runtime action chunk.

    Args:
        actions: Mapping from action modality key to ``(horizon, width)`` arrays.
        io: Modality I/O mapping defining action slices.
        strict_finite: Require exact key match with ``io.action`` and finite float32 values.

    Returns:
        Float32 array with shape ``(1, horizon, io.action_dim)``.

    Raises:
        KeyError: If a mapped action key is missing (when ``strict_finite=False``).
        ValueError: If keys, shapes, horizons, or values are invalid.
    """
    if not io.action:
        msg = "Action mapping is empty."
        raise ValueError(msg)
    if strict_finite and set(actions) != set(io.action):
        msg = f"Worker action keys {sorted(actions)} differ from the package mapping {sorted(io.action)}."
        raise ValueError(msg)

    horizon: int | None = None
    chunk: np.ndarray | None = None
    for key, (start, end) in io.action.items():
        if key not in actions:
            msg = f"Worker did not return action {key!r}."
            raise KeyError(msg)
        value = np.asarray(actions[key], dtype=np.float32)
        expected_width = end - start
        if value.ndim != _VECTOR_BATCH_NDIM or value.shape[0] == 0 or value.shape[1] != expected_width:
            msg = (
                f"Action {key!r} has invalid shape or values: got {value.shape}, "
                f"expected ({horizon or 'horizon'}, {expected_width})."
            )
            raise ValueError(msg)
        if strict_finite and not np.isfinite(value).all():
            msg = f"Action {key!r} has invalid shape or values: non-finite values."
            raise ValueError(msg)
        if horizon is None:
            horizon = value.shape[0]
            chunk = np.zeros((1, horizon, io.action_dim), dtype=np.float32)
        elif value.shape[0] != horizon:
            msg = f"Action groups have different horizons: {key!r} has {value.shape[0]}, expected {horizon}."
            raise ValueError(msg)
        chunk[0, :, start:end] = value  # type: ignore[index]

    assert chunk is not None  # noqa: S101  # Guaranteed non-empty by check above.
    return chunk


__all__ = [
    "ModalityIoSpec",
    "extract_images",
    "extract_task",
    "pack_action_chunk",
    "split_observation",
    "to_hwc_uint8",
]
