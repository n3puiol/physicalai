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
import os
import sys
import physicalai_inference_worker as worker

state = {"scale": None, "calls": 0}


def load(message):
    state["scale"] = float(message["scale"])
    return {"argv": sys.argv[1:]}


def predict(message):
    if state["scale"] is None:
        raise RuntimeError("load first")
    state["calls"] += 1
    return {"action": message["state"] * state["scale"], "calls": state["calls"], "echo": message["echo"]}


def reset(message):
    state["calls"] = 0


def fail(message):
    return {"value": object()}


def crash(message):
    os._exit(3)


handlers = {"load": load, "predict": predict, "reset": reset, "fail": fail, "crash": crash}
raise SystemExit(worker.serve(handlers, package="numpy"))
"""


def test_isolated_worker_keeps_state_across_requests_and_survives_handler_errors(tmp_path: Path) -> None:
    """A real worker process: load, predict, reset, handler errors, a clean close, then a crash."""
    script = tmp_path / "infer_worker.py"
    script.write_text(_WORKER, encoding="utf-8")
    echo = {
        "big_endian": np.arange(6, dtype=">f4").reshape(2, 3),
        "images": {"top": np.zeros((2, 2, 3), dtype=np.uint8)},
        "flags": [np.bool_(True), np.float64(0.5), None, "task"],
    }
    target = isolate.ExternalInterpreter(sys.executable)

    with IsolatedWorker(target, script, ("--flag",)) as worker:
        identity = worker.hello(package="numpy", version=version("numpy"))
        with pytest.raises(WorkerError, match="RuntimeError: load first") as raised:
            worker.request({"op": "predict", "state": np.ones(1), "echo": None})
        assert raised.value.error == "RuntimeError"
        assert worker.request({"op": "load", "scale": 2}) == {"argv": ["--flag"]}
        first = worker.request({"op": "predict", "state": np.ones(3, dtype=np.float32), "echo": echo})
        second = worker.request({"op": "predict", "state": np.ones(3, dtype=np.float32), "echo": None})
        assert worker.request({"op": "reset"}) == {}
        after_reset = worker.request({"op": "predict", "state": np.ones(3, dtype=np.float32), "echo": None})
        with pytest.raises(WorkerError, match="ProtocolError"):
            worker.request({"op": "fail"})
        with pytest.raises(WorkerError, match="Unknown worker operation 'missing'"):
            worker.request({"op": "missing"})
        with pytest.raises(RuntimeError, match="not 'torch'"):
            worker.hello(package="torch")

    assert identity["protocol"] == frames.PROTOCOL_VERSION
    np.testing.assert_array_equal(first["action"], np.full(3, 2, dtype=np.float32))
    assert (first["calls"], second["calls"], after_reset["calls"]) == (1, 2, 1)
    np.testing.assert_array_equal(first["echo"]["big_endian"], echo["big_endian"])
    assert first["echo"]["big_endian"].dtype == np.dtype("<f4")
    assert first["echo"]["images"]["top"].shape == (2, 2, 3)
    assert first["echo"]["flags"] == [True, 0.5, None, "task"]
    assert worker.closed
    assert worker.session.poll() == 0
    with pytest.raises(RuntimeError, match="closed"):
        worker.request({"op": "reset"})

    crashing = IsolatedWorker(target, script)
    with pytest.raises(RuntimeError, match="exited with status 3|exchange failed"):
        crashing.request({"op": "crash"})
    assert crashing.closed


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
