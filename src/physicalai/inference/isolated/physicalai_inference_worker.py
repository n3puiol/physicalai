# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Worker side of isolated inference, and the pickle-free frames both sides exchange.

:class:`physicalai.inference.isolated.IsolatedWorker` makes this module importable as
``physicalai_inference_worker`` in the worker it starts, so worker environments need nothing
installed for it. It runs on both sides of the process boundary, so it uses only the standard
library and NumPy, and stays compatible with Python 3.10 and NumPy 1.26::

    import physicalai_inference_worker as worker

    policy = None


    def load(message):
        global policy
        policy = Policy.load(message["path"], device=message["device"])
        return {"device": policy.device}


    def predict(message):
        return {"action": policy.predict(message["observation"])}


    raise SystemExit(worker.serve({"load": load, "predict": predict, "reset": lambda _: policy.reset()}))

A frame is ``MAGIC | header length | JSON header | raw array buffers``. The JSON header carries
the message with NumPy arrays replaced by indexed placeholders. Only fixed-size numeric and
boolean dtypes are accepted, so decoding a frame never runs code from the peer.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import struct
import sys
import traceback
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    Handler = Callable[[dict[str, Any]], Mapping[str, Any] | None]

MAGIC = b"PIW1"
PROTOCOL_VERSION = 1
REQUEST_FD_VARIABLE = "PHYSICALAI_INFERENCE_REQUEST_FD"
RESPONSE_FD_VARIABLE = "PHYSICALAI_INFERENCE_RESPONSE_FD"
_PREFIX = struct.Struct(">4sI")
_ARRAY_KEY = "__ndarray__"
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024 * 1024
_ALLOWED_DTYPES = frozenset({"|b1", "|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f2", "<f4", "<f8"})


class ProtocolError(RuntimeError):
    """Raised when a frame is malformed or holds a value that cannot cross the boundary."""


def encode(message: Mapping[str, Any]) -> bytes:
    """Serialize *message* into one frame.

    Args:
        message: JSON-compatible mapping that may hold NumPy arrays and scalars.

    Returns:
        The frame bytes.

    Raises:
        ProtocolError: If the message holds a disallowed value or is too large.
    """
    arrays: list[np.ndarray] = []
    body = _pack(dict(message), arrays)
    header = json.dumps({"body": body, "sizes": [array.nbytes for array in arrays]}, separators=(",", ":"))
    encoded = header.encode("utf-8")
    if len(encoded) > _MAX_HEADER_BYTES or sum(array.nbytes for array in arrays) > _MAX_PAYLOAD_BYTES:
        msg = "Frame exceeds the protocol size limit."
        raise ProtocolError(msg)
    return b"".join([_PREFIX.pack(MAGIC, len(encoded)), encoded, *(array.tobytes() for array in arrays)])


def write_frame(stream: BinaryIO, message: Mapping[str, Any]) -> None:
    """Write one frame to *stream* and flush it."""
    stream.write(encode(message))
    stream.flush()


def read_frame(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one frame from *stream*.

    Returns:
        The decoded message, or ``None`` when the peer closed the stream between frames.

    Raises:
        ProtocolError: If the frame is malformed or the stream ends inside it.
    """
    first = stream.read(1)
    if not first:
        return None
    magic, header_size = _PREFIX.unpack(first + _read_exact(stream, _PREFIX.size - 1))
    if magic != MAGIC or header_size > _MAX_HEADER_BYTES:
        msg = "Invalid frame prefix."
        raise ProtocolError(msg)
    try:
        header = json.loads(_read_exact(stream, header_size).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = "Frame header is not JSON."
        raise ProtocolError(msg) from exc
    sizes = header.get("sizes") if isinstance(header, dict) else None
    if not isinstance(sizes, list) or not all(
        isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in sizes
    ):
        msg = "Frame header must be an object with a list of non-negative buffer sizes."
        raise ProtocolError(msg)
    if sum(sizes) > _MAX_PAYLOAD_BYTES:
        msg = "Frame payload exceeds the protocol limit."
        raise ProtocolError(msg)
    body = _unpack(header.get("body"), [_read_exact(stream, size) for size in sizes])
    if not isinstance(body, dict):
        msg = "Frame body must be an object."
        raise ProtocolError(msg)
    return body


def serve(handlers: Mapping[str, Handler], package: str | None = None) -> int:
    """Answer the host's requests until it sends ``close`` or closes the request pipe.

    Each request is a message whose ``op`` selects a handler; the handler's mapping (or nothing)
    becomes the response. A handler's exception is reported to the host, which raises it, and the
    worker keeps serving. ``hello`` answers with the protocol version and, when *package* is given,
    that distribution's installed version, unless the handlers define it.

    Args:
        handlers: Operation name to handler, for example ``load``, ``predict`` and ``reset``.
        package: Distribution whose version ``hello`` reports, such as the framework the worker runs.

    Returns:
        The worker's exit status.
    """
    with (
        os.fdopen(int(os.environ[REQUEST_FD_VARIABLE]), "rb") as requests,
        os.fdopen(int(os.environ[RESPONSE_FD_VARIABLE]), "wb") as responses,
    ):
        while (message := read_frame(requests)) is not None:
            operation = message.get("op")
            if operation == "close":
                break
            try:
                frame = encode({"ok": True, **(_handle(handlers, operation, message, package) or {})})
            except Exception as exc:  # noqa: BLE001  # ruff: ignore[noqa-comments] - every failure goes back to the host.
                traceback.print_exc(file=sys.stderr)
                frame = encode({"ok": False, "error": type(exc).__name__, "message": str(exc)})
            responses.write(frame)
            responses.flush()
    return 0


def _handle(
    handlers: Mapping[str, Handler],
    operation: object,
    message: dict[str, Any],
    package: str | None,
) -> Mapping[str, Any] | None:
    handler = handlers.get(operation) if isinstance(operation, str) else None
    if handler is not None:
        return handler(message)
    if operation == "hello":
        return _hello(package)
    msg = f"Unknown worker operation {operation!r}."
    raise ValueError(msg)


def _hello(package: str | None) -> dict[str, Any]:
    identity: dict[str, Any] = {"protocol": PROTOCOL_VERSION, "python": platform.python_version()}
    if package is not None:
        identity.update(package=package, version=importlib.metadata.version(package))
    return identity


def _pack(value: Any, arrays: list[np.ndarray]) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - JSON-shaped values.
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        if array.dtype.byteorder == ">":
            array = array.astype(array.dtype.newbyteorder("<"))
        if array.dtype.str not in _ALLOWED_DTYPES:
            msg = f"Arrays of dtype {array.dtype} cannot cross the worker boundary."
            raise ProtocolError(msg)
        arrays.append(array)
        return {_ARRAY_KEY: len(arrays) - 1, "dtype": array.dtype.str, "shape": list(array.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        if not all(isinstance(key, str) and key != _ARRAY_KEY for key in value):
            msg = "Message keys must be strings."
            raise ProtocolError(msg)
        return {key: _pack(item, arrays) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_pack(item, arrays) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    msg = f"Values of type {type(value).__name__} cannot cross the worker boundary."
    raise ProtocolError(msg)


def _unpack(value: Any, buffers: list[bytes]) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - JSON-shaped values.
    if isinstance(value, dict):
        if _ARRAY_KEY in value:
            return _array(value, buffers)
        return {key: _unpack(item, buffers) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item, buffers) for item in value]
    return value


def _array(spec: dict[str, Any], buffers: list[bytes]) -> np.ndarray:
    index, dtype, shape = spec.get(_ARRAY_KEY), spec.get("dtype"), spec.get("shape")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(buffers):
        msg = "Array placeholder references a missing buffer."
        raise ProtocolError(msg)
    if dtype not in _ALLOWED_DTYPES:
        msg = f"Disallowed array dtype {dtype!r}."
        raise ProtocolError(msg)
    if not isinstance(shape, list) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
    ):
        msg = "Array shape must be a list of non-negative integers."
        raise ProtocolError(msg)
    array = np.frombuffer(buffers[index], dtype=np.dtype(dtype))
    expected = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if array.size != expected:
        msg = f"Array buffer holds {array.size} items, but shape {shape} needs {expected}."
        raise ProtocolError(msg)
    return array.reshape(shape).copy()


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = stream.read(size - len(chunks))
        if not chunk:
            msg = "Peer closed the stream in the middle of a frame."
            raise ProtocolError(msg)
        chunks.extend(chunk)
    return bytes(chunks)
