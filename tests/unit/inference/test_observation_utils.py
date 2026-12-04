# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physicalai.inference.utils import (
    ModalityIoSpec,
    contained_path,
    extract_images,
    extract_task,
    pack_action_chunk,
    split_observation,
    to_hwc_uint8,
)


class TestExtractImages:
    def test_nested_images_mapping(self) -> None:
        front = np.zeros((4, 4, 3), dtype=np.uint8)
        wrist = np.ones((4, 4, 3), dtype=np.uint8)

        result = extract_images({"images": {"front": front, "wrist": wrist}})

        assert list(result) == ["front", "wrist"]
        assert result["front"] is front
        assert result["wrist"] is wrist

    def test_lone_image_with_default_camera(self) -> None:
        img = np.zeros((8, 8, 3), dtype=np.uint8)

        assert extract_images({"images": img}, default_camera="main") == {"main": img}
        assert extract_images({"images": img}) == {}
        assert extract_images({"images": None}, default_camera="main") == {}

    def test_dotted_image_keys_merged_with_nested(self) -> None:
        nested_img = np.zeros((4, 4, 3), dtype=np.uint8)
        direct_img = np.full((4, 4, 3), 1, dtype=np.uint8)
        obs_img = np.full((4, 4, 3), 2, dtype=np.uint8)

        result = extract_images(
            {
                "images": {"base": nested_img},
                "images.wrist": direct_img,
                "observation.images.overhead": obs_img,
                "state": np.zeros(6, dtype=np.float32),
            }
        )

        assert result == {
            "base": nested_img,
            "wrist": direct_img,
            "overhead": obs_img,
        }


class TestToHwcUint8:
    def test_hwc_uint8_passthrough_and_contiguity(self) -> None:
        raw = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        non_contiguous = raw[:, ::2, :]
        assert not non_contiguous.flags["C_CONTIGUOUS"]

        out = to_hwc_uint8(non_contiguous)

        assert out.shape == (8, 5, 3)
        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(out, non_contiguous)

    def test_squeezes_leading_unit_batch_dim(self) -> None:
        batched = np.full((1, 3, 6, 8), 120, dtype=np.uint8)

        out = to_hwc_uint8(batched)

        assert out.shape == (6, 8, 3)
        assert out.dtype == np.uint8
        assert np.all(out == 120)

    def test_rejects_invalid_ndim(self) -> None:
        with pytest.raises(ValueError, match="Expected a 3D image"):
            to_hwc_uint8(np.zeros((6, 8), dtype=np.uint8))

        with pytest.raises(ValueError, match="Expected a 3D image"):
            to_hwc_uint8(np.zeros((2, 3, 6, 8), dtype=np.uint8))

    def test_transposes_chw_to_hwc(self) -> None:
        chw = np.stack(
            [
                np.full((6, 8), 10, dtype=np.uint8),
                np.full((6, 8), 20, dtype=np.uint8),
                np.full((6, 8), 30, dtype=np.uint8),
            ],
            axis=0,
        )

        out = to_hwc_uint8(chw)

        assert out.shape == (6, 8, 3)
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(out[..., 0], 10)
        np.testing.assert_array_equal(out[..., 1], 20)
        np.testing.assert_array_equal(out[..., 2], 30)

    def test_float_unit_range_scaled_and_rounded(self) -> None:
        img = np.array([[[0.0, 0.5, 1.0], [-0.2, 0.25, 0.75]]], dtype=np.float32)

        out = to_hwc_uint8(img)

        assert out.dtype == np.uint8
        expected = np.array([[[0, 128, 255], [0, 64, 191]]], dtype=np.uint8)
        np.testing.assert_array_equal(out, expected)

    def test_float_255_range_clipped_and_rounded(self) -> None:
        img = np.array([[[-5.0, 12.6, 300.0]]], dtype=np.float32)

        out = to_hwc_uint8(img)

        assert out.dtype == np.uint8
        np.testing.assert_array_equal(out, np.array([[[0, 13, 255]]], dtype=np.uint8))

    def test_non_uint8_int_clipped(self) -> None:
        img = np.array([[[-10, 1, 300]]], dtype=np.int32)

        out = to_hwc_uint8(img)

        assert out.dtype == np.uint8
        np.testing.assert_array_equal(out, np.array([[[0, 1, 255]]], dtype=np.uint8))

    def test_expands_grayscale_and_drops_alpha(self) -> None:
        gray_chw = np.full((1, 6, 8), 77, dtype=np.uint8)
        gray_out = to_hwc_uint8(gray_chw)
        assert gray_out.shape == (6, 8, 3)
        assert np.all(gray_out == 77)

        rgba = np.zeros((6, 8, 4), dtype=np.uint8)
        rgba[..., 0] = 1
        rgba[..., 1] = 2
        rgba[..., 2] = 3
        rgba[..., 3] = 255
        rgb_out = to_hwc_uint8(rgba)
        assert rgb_out.shape == (6, 8, 3)
        assert rgb_out.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(rgb_out[..., 0], 1)
        np.testing.assert_array_equal(rgb_out[..., 1], 2)
        np.testing.assert_array_equal(rgb_out[..., 2], 3)

    def test_rejects_unsupported_channel_count(self) -> None:
        with pytest.raises(ValueError, match="Expected 1, 3, or 4 image channels"):
            to_hwc_uint8(np.zeros((6, 8, 2), dtype=np.uint8))


class TestExtractTask:
    def test_extracts_plain_string(self) -> None:
        assert extract_task({"task": "pick up the cube"}) == "pick up the cube"

    def test_unwraps_single_element_ndarray(self) -> None:
        assert extract_task({"task": np.array("stack blocks")}) == "stack blocks"
        assert extract_task({"task": np.array(["stack blocks"])}) == "stack blocks"
        assert extract_task({"task": np.array([["stack blocks"]])}) == "stack blocks"

    def test_unwraps_single_element_sequence(self) -> None:
        assert extract_task({"task": ["open drawer"]}) == "open drawer"
        assert extract_task({"task": ("close drawer",)}) == "close drawer"

    @pytest.mark.parametrize(
        "inputs",
        [
            {},
            {"task": None},
            {"task": 123},
            {"task": b"bytes"},
            {"task": []},
            {"task": ["a", "b"]},
            {"task": [123]},
            {"task": np.array([])},
            {"task": np.array(["a", "b"])},
            {"task": np.array([42])},
        ],
    )
    def test_raises_key_error_when_missing_or_invalid(self, inputs: dict[str, object]) -> None:
        with pytest.raises(KeyError):
            extract_task(inputs)


def test_utils_and_postprocessors_keep_isolate_out_of_sys_modules() -> None:
    source_root = Path(__file__).resolve().parents[3] / "src"
    python_path = os.pathsep.join(
        part for part in (str(source_root), os.environ.get("PYTHONPATH", "")) if part
    )
    script = """
import sys
import physicalai.inference
import physicalai.inference.postprocessors
import physicalai.inference.utils
import physicalai.inference.utils.paths

loaded_isolate = [
    name for name in sys.modules if name == "physicalai.isolate" or name.startswith("physicalai.isolate.")
]
assert not loaded_isolate, loaded_isolate
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": python_path},
    )
    assert result.returncode == 0, result.stderr


class TestModalityIoSpec:
    def test_dims_and_roundtrip(self, tmp_path: Path) -> None:
        modality = tmp_path / "modality.json"
        modality.write_text(
            json.dumps(
                {
                    "video": {
                        "image": {"original_key": "observation.images.front"},
                        "wrist": {},
                    },
                    "state": {"arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 8}},
                    "action": {"arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}},
                }
            ),
            encoding="utf-8",
        )
        spec = ModalityIoSpec.from_modality_json(modality)
        assert spec.cameras == {"image": "front", "wrist": "wrist"}
        assert spec.state_dim == 8
        assert spec.action_dim == 7
        assert ModalityIoSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec

        empty_state = ModalityIoSpec(cameras={"video.front": "front"}, state={}, action={"action.a": (0, 2)})
        assert empty_state.state_dim == 0
        assert empty_state.action_dim == 2

    def test_validation_constraints(self) -> None:
        with pytest.raises(ValueError, match="Invalid slice"):
            ModalityIoSpec.from_dict({"cameras": {}, "state": {"x": [2, 1]}, "action": {}})
        with pytest.raises(ValueError, match="Invalid slice"):
            ModalityIoSpec.from_dict({"cameras": {}, "state": {}, "action": {"a": [False, 1]}})
        with pytest.raises(ValueError, match="video."):
            ModalityIoSpec.from_dict(
                {"cameras": {"front": "front"}, "state": {}, "action": {"action.a": [0, 2]}},
                require_prefixes=True,
            )
        with pytest.raises(ValueError, match="Overlapping or incomplete"):
            ModalityIoSpec.from_dict(
                {"cameras": {"video.front": "front"}, "state": {}, "action": {"action.a": [1, 3]}},
                require_prefixes=True,
                contiguous_action=True,
            )
        with pytest.raises(ValueError, match="Invalid state mapping"):
            ModalityIoSpec.from_dict(
                {"cameras": {"video.front": "front"}, "state": {}, "action": {"action.a": [0, 2]}},
                allow_empty_state=False,
            )


class TestSplitObservationAndPackActionChunk:
    def test_split_observation_gr00t_and_starvla_modes(self) -> None:
        spec = ModalityIoSpec(
            cameras={"image": "front"},
            state={"arm": (0, 2), "gripper": (2, 3)},
            action={"arm": (0, 2), "gripper": (2, 3)},
        )
        frame = np.full((4, 5, 3), 0.5, dtype=np.float32)
        out_batched = split_observation(
            {"images": frame, "state": np.array([1.0, 2.0, 3.0]), "task": ["pick"]},
            spec,
            video_batch_axis=True,
            single_camera_fallback=True,
        )
        assert out_batched["video"]["image"].shape == (1, 4, 5, 3)
        assert out_batched["video"]["image"].dtype == np.uint8
        np.testing.assert_allclose(out_batched["state"]["arm"], [[1.0, 2.0]])
        assert out_batched["task"] == "pick"

        out_strict = split_observation(
            {"images": {"front": frame}, "state": np.array([[1.0, 2.0, 3.0]], dtype=np.float32), "task": "pick"},
            spec,
            strict_unit_float=True,
        )
        assert out_strict["video"]["image"].shape == (4, 5, 3)
        with pytest.raises(ValueError, match="Images must be uint8"):
            split_observation(
                {"images": {"front": np.full((2, 2, 3), 2.0, dtype=np.float32)}, "state": np.zeros(3), "task": "t"},
                spec,
                strict_unit_float=True,
            )
        with pytest.raises(ValueError, match="task instruction string"):
            split_observation(
                {"images": {"front": frame}, "state": np.zeros(3), "task": 123},
                spec,
                strict_unit_float=True,
            )

    def test_pack_action_chunk(self) -> None:
        spec = ModalityIoSpec(cameras={"c": "c"}, state={}, action={"x": (0, 1), "g": (1, 3)})
        chunk = pack_action_chunk(
            {"x": np.ones((4, 1)), "g": np.full((4, 2), 5.0)},
            spec,
            strict_finite=True,
        )
        assert chunk.shape == (1, 4, 3)
        assert chunk.dtype == np.float32
        np.testing.assert_array_equal(chunk[0, 0], [1.0, 5.0, 5.0])

        with pytest.raises(ValueError, match="non-finite"):
            pack_action_chunk({"x": np.full((2, 1), np.nan), "g": np.zeros((2, 2))}, spec, strict_finite=True)
        with pytest.raises(ValueError, match="different horizons"):
            pack_action_chunk({"x": np.zeros((2, 1)), "g": np.zeros((3, 2))}, spec)


class TestContainedPath:
    def test_valid_files_and_dirs(self, tmp_path: Path) -> None:
        sub = tmp_path / "sub"
        sub.mkdir()
        target = sub / "model.bin"
        target.write_bytes(b"ok")

        assert contained_path(tmp_path, "sub/model.bin", kind="file") == target.resolve()
        assert contained_path(tmp_path, "sub", kind="dir") == sub.resolve()
        assert contained_path(tmp_path, Path("sub/model.bin"), kind="any") == target.resolve()

    def test_rejects_escape_symlink_and_wrong_kind(self, tmp_path: Path) -> None:
        outside = tmp_path.parent / "outside_escape_test.txt"
        outside.write_text("secret", encoding="utf-8")
        try:
            root = tmp_path / "pkg"
            root.mkdir()
            inner = root / "inner.txt"
            inner.write_text("hi", encoding="utf-8")
            link_out = root / "out_link.txt"
            link_out.symlink_to(outside)
            link_in = root / "in_link.txt"
            link_in.symlink_to(inner)

            with pytest.raises(ValueError, match="escapes"):
                contained_path(root, "../outside_escape_test.txt", kind="file")
            with pytest.raises(ValueError, match="escapes"):
                contained_path(root, "out_link.txt", kind="file")
            with pytest.raises(ValueError, match="Symbolic link"):
                contained_path(root, "in_link.txt", kind="file")
            assert contained_path(root, "in_link.txt", kind="file", allow_symlinks=True) == inner.resolve()
            with pytest.raises(ValueError, match="relative"):
                contained_path(root, "/etc/passwd", kind="file")
            with pytest.raises(ValueError, match="non-empty"):
                contained_path(root, "", kind="file")
            with pytest.raises(ValueError, match="Expected directory"):
                contained_path(root, "inner.txt", kind="dir")
            with pytest.raises(ValueError, match="Expected file"):
                contained_path(root, "missing.txt", kind="file")
        finally:
            outside.unlink(missing_ok=True)
