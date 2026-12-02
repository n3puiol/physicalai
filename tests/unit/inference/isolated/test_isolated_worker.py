# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import struct
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

from physicalai import isolate
from physicalai.inference.isolated import IsolatedWorker, ProtocolError, WorkerError
from physicalai.inference.isolated import physicalai_inference_worker as frames

_WORKER = """\
import sys
import numpy as np
import physicalai_inference_worker as worker

state = {"scale": None}


def load(message):
    state["scale"] = float(message["scale"])
    return {"argv": sys.argv[1:]}


def predict(message):
    if state["scale"] is None:
        raise RuntimeError("load first")
    return {"action": message["state"] * state["scale"], "task": message["task"]}


def fail(message):
    return {"value": object()}


raise SystemExit(worker.serve({"load": load, "predict": predict, "fail": fail}, package="numpy"))
"""


@pytest.fixture
def worker_script(tmp_path: Path) -> Path:
    script = tmp_path / "infer_worker.py"
    script.write_text(_WORKER, encoding="utf-8")
    return script


def test_frames_round_trip_arrays_scalars_and_nested_values() -> None:
    message = {
        "op": "predict",
        "state": np.arange(6, dtype=">f4").reshape(2, 3),
        "images": {"top": np.zeros((2, 2, 3), dtype=np.uint8)},
        "flags": [np.bool_(True), np.float64(0.5), None, "task"],
    }
    stream = io.BytesIO(frames.encode(message))

    decoded = frames.read_frame(stream)

    assert decoded is not None
    np.testing.assert_array_equal(decoded["state"], message["state"])
    assert decoded["state"].dtype == np.dtype("<f4")
    assert decoded["images"]["top"].shape == (2, 2, 3)
    assert decoded["flags"] == [True, 0.5, None, "task"]
    assert frames.read_frame(stream) is None


@pytest.mark.parametrize(
    "value",
    [np.array(["text"]), np.array([object()]), object(), {1: "key"}],
)
def test_frames_reject_values_that_cannot_cross_safely(value: object) -> None:
    with pytest.raises(ProtocolError):
        frames.encode({"value": value})


def test_frames_reject_malformed_input() -> None:
    header = json.dumps({"body": {"a": {"__ndarray__": 0, "dtype": "|O", "shape": [1]}}, "sizes": [8]}).encode()
    object_array = struct.pack(">4sI", frames.MAGIC, len(header)) + header + bytes(8)

    for payload, match in (
        (b"XXXX\x00\x00\x00\x02{}", "prefix"),
        (frames.encode({"a": 1})[:-1], "middle of a frame"),
        (object_array, "dtype"),
    ):
        with pytest.raises(ProtocolError, match=match):
            frames.read_frame(io.BytesIO(payload))


def test_isolated_worker_serves_requests_until_closed(worker_script: Path) -> None:
    with IsolatedWorker(isolate.ExternalInterpreter(sys.executable), worker_script, ("--flag",)) as worker:
        identity = worker.hello(package="numpy", version=version("numpy"))
        loaded = worker.request({"op": "load", "scale": 2})
        response = worker.request({"op": "predict", "state": np.ones(3, dtype=np.float32), "task": "pick"})

        assert identity["protocol"] == frames.PROTOCOL_VERSION
        assert loaded == {"argv": ["--flag"]}
        np.testing.assert_array_equal(response["action"], np.full(3, 2, dtype=np.float32))
        assert response["task"] == "pick"
    assert worker.closed
    assert worker.session.poll() == 0
    with pytest.raises(RuntimeError, match="closed"):
        worker.request({"op": "reset"})


def test_worker_errors_are_raised_and_the_worker_keeps_serving(worker_script: Path) -> None:
    with IsolatedWorker(isolate.ExternalInterpreter(sys.executable), worker_script) as worker:
        with pytest.raises(WorkerError, match="RuntimeError: load first") as raised:
            worker.request({"op": "predict", "state": np.ones(1), "task": ""})
        with pytest.raises(WorkerError, match="ProtocolError"):
            worker.request({"op": "fail"})
        with pytest.raises(WorkerError, match="Unknown worker operation 'missing'"):
            worker.request({"op": "missing"})
        with pytest.raises(RuntimeError, match="not 'torch'"):
            worker.hello(package="torch")

        assert raised.value.error == "RuntimeError"
        assert worker.request({"op": "load", "scale": 1}) == {"argv": []}


def test_a_worker_that_exits_closes_the_session(tmp_path: Path) -> None:
    script = tmp_path / "exiting_worker.py"
    script.write_text("raise SystemExit(3)\n", encoding="utf-8")
    worker = IsolatedWorker(isolate.ExternalInterpreter(sys.executable), script)

    with pytest.raises(RuntimeError, match="exited with status 3|exchange failed"):
        worker.request({"op": "hello"})

    assert worker.closed
