# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np

from physicalai.inference.component_factory import component_registry, instantiate_component
from physicalai.inference.constants import ACTION
from physicalai.inference.manifest import ComponentSpec
from physicalai.inference.postprocessors import BinaryGripperPostprocessor, Postprocessor


class TestBinaryGripperPostprocessor:
    def test_is_postprocessor(self) -> None:
        processor = BinaryGripperPostprocessor(
            index=-1,
            threshold=0.5,
            open_command=1.0,
            close_command=0.0,
        )
        assert isinstance(processor, Postprocessor)

    def test_thresholds_above_below_and_exact(self) -> None:
        processor = BinaryGripperPostprocessor(
            index=2,
            threshold=0.5,
            open_command=1.0,
            close_command=-1.0,
        )
        actions = np.array(
            [
                [
                    [0.1, 0.2, 0.9],
                    [0.3, 0.4, 0.1],
                    [0.5, 0.6, 0.5],
                ]
            ],
            dtype=np.float32,
        )
        outputs = {ACTION: actions, "other": np.array([42.0])}

        result = processor(outputs)

        expected = np.array(
            [
                [
                    [0.1, 0.2, 1.0],
                    [0.3, 0.4, -1.0],
                    [0.5, 0.6, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(result[ACTION], expected)
        np.testing.assert_array_equal(result["other"], outputs["other"])

    def test_does_not_mutate_input_array_or_dict(self) -> None:
        processor = BinaryGripperPostprocessor(
            index=-1,
            threshold=0.0,
            open_command=10.0,
            close_command=2.0,
        )
        original = np.array([[1.0, -0.5], [2.0, 0.0], [3.0, 0.5]], dtype=np.float32)
        snapshot = original.copy()
        outputs = {ACTION: original}

        result = processor(outputs)

        assert result is not outputs
        assert result[ACTION] is not original
        np.testing.assert_array_equal(original, snapshot)
        np.testing.assert_array_equal(outputs[ACTION], snapshot)
        np.testing.assert_allclose(result[ACTION][:, -1], [2.0, 6.0, 10.0])

    def test_supports_1d_action_vector(self) -> None:
        processor = BinaryGripperPostprocessor(
            index=1,
            threshold=0.5,
            open_command=1.0,
            close_command=0.0,
        )
        result = processor({ACTION: np.array([0.25, 0.5], dtype=np.float32)})
        np.testing.assert_allclose(result[ACTION], [0.25, 0.5])

    def test_repr(self) -> None:
        processor = BinaryGripperPostprocessor(
            index=6,
            threshold=0.5,
            open_command=1.0,
            close_command=0.0,
        )
        assert (
            repr(processor)
            == "BinaryGripperPostprocessor(index=6, threshold=0.5, open_command=1.0, close_command=0.0)"
        )

    def test_component_registry_resolution_and_instantiation(self) -> None:
        assert (
            component_registry.resolve("binary_gripper")
            == "physicalai.inference.postprocessors.BinaryGripperPostprocessor"
        )
        assert component_registry.get_class("binary_gripper") is BinaryGripperPostprocessor

        instance = instantiate_component(
            Postprocessor,
            ComponentSpec(
                type="binary_gripper",
                index=-1,
                threshold=0.5,
                open_command=1.0,
                close_command=0.0,
            ),
        )
        assert isinstance(instance, BinaryGripperPostprocessor)
        result = instance({ACTION: np.array([[0.1, 0.8], [0.2, 0.2], [0.3, 0.5]], dtype=np.float32)})
        np.testing.assert_allclose(result[ACTION][:, -1], [1.0, 0.0, 0.5])
