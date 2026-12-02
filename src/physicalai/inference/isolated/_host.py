# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host side of isolated inference."""

from __future__ import annotations

import contextlib
import os
import subprocess  # noqa: S404  # nosec B404  # ruff: ignore[noqa-comments] - DEVNULL only; isolate launches the worker.
import threading
import weakref

# nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
from importlib import resources
from typing import TYPE_CHECKING, Any, BinaryIO, Self

from physicalai import isolate

from . import physicalai_inference_worker as _frames
from .physicalai_inference_worker import ProtocolError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
    from importlib.resources.abc import Traversable
    from types import TracebackType

WORKER_MODULE = resources.files("physicalai.inference.isolated") / "physicalai_inference_worker.py"
"""The worker-side module, made importable as ``physicalai_inference_worker`` in every worker."""
_CLOSE_TIMEOUT_SECONDS = 30.0


class WorkerError(RuntimeError):
    """Raised when the worker reports that a request failed; the worker keeps serving.

    Attributes:
        error: Name of the exception type raised in the worker.
    """

    def __init__(self, error: str, message: str) -> None:
        """Record the worker's exception type and message."""
        super().__init__(f"Worker raised {error}: {message}")
        self.error = error


class IsolatedWorker:
    """One inference worker process and its private request and response pipes.

    The worker starts in its own process group through :func:`physicalai.isolate.start`; from a
    prepared environment it imports only its own code, the environment's packages, and
    ``physicalai_inference_worker``. Its standard output and error stay free for framework logs.
    Requests are serialized. A failed exchange, such as the worker exiting, closes the worker.
    """

    def __init__(
        self,
        target: isolate.PreparedEnvironment | isolate.ExternalInterpreter,
        entrypoint: str | os.PathLike[str] | Traversable,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        helpers: Sequence[str | os.PathLike[str] | Traversable] = (),
        close_timeout: float = _CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        """Start the worker.

        Args:
            target: Prepared environment or user-managed interpreter that runs the worker.
            entrypoint: Worker script or folder with ``__main__.py``.
            args: Arguments passed to the worker.
            env: Base environment of the worker; defaults to the host environment.
            helpers: Further single-file modules the worker imports; see :func:`physicalai.isolate.start`.
            close_timeout: Seconds :meth:`close` waits for the worker to exit before stopping it.
        """
        request_read, request_write = os.pipe()
        response_read, response_write = os.pipe()
        variables = {
            **(os.environ if env is None else env),
            _frames.REQUEST_FD_VARIABLE: str(request_read),
            _frames.RESPONSE_FD_VARIABLE: str(response_write),
        }
        try:
            self.session = isolate.start(
                target,
                entrypoint,
                args,
                env=variables,
                stdin=subprocess.DEVNULL,
                pass_fds=(request_read, response_write),
                helpers=(WORKER_MODULE, *helpers),
            )
        except BaseException:
            os.close(request_write)
            os.close(response_read)
            raise
        finally:
            os.close(request_read)
            os.close(response_write)
        self._requests = os.fdopen(request_write, "wb")
        self._responses = os.fdopen(response_read, "rb")
        self._lock = threading.Lock()
        self._finalizer = weakref.finalize(self, _stop, self.session, self._requests, self._responses, close_timeout)

    @property
    def closed(self) -> bool:
        """Whether the worker has been closed."""
        return not self._finalizer.alive

    def request(self, message: Mapping[str, Any]) -> dict[str, Any]:
        """Send one request and return the worker's response.

        Args:
            message: Request whose ``op`` names the worker operation; may hold NumPy arrays.

        Returns:
            The response fields, without the ``ok`` status.

        Raises:
            WorkerError: If the worker reports that the request failed.
            RuntimeError: If the worker is closed or exits, or the exchange fails; the worker is then closed.
        """
        with self._lock:
            if self.closed:
                msg = "The isolated worker is closed."
                raise RuntimeError(msg)
            try:
                _frames.write_frame(self._requests, message)
                response = _frames.read_frame(self._responses)
            except (OSError, ProtocolError) as exc:
                self.close()
                msg = f"The isolated worker exchange failed: {exc}"
                raise RuntimeError(msg) from exc
            except BaseException:
                # An interrupted exchange leaves the stream out of step; never reuse it.
                self.close()
                raise
            if response is None:
                self.close()
                msg = f"The isolated worker exited with status {self.session.poll()}."
                raise RuntimeError(msg)
        if response.pop("ok", None) is not True:
            raise WorkerError(str(response.get("error")), str(response.get("message")))
        return response

    def hello(self, *, package: str | None = None, version: str | None = None) -> dict[str, Any]:
        """Ask the worker to identify itself, and check what it runs.

        Args:
            package: Distribution the worker must report, as passed to its ``serve``.
            version: Exact version of *package* the worker must report, such as the locked one.

        Returns:
            The worker's identity: protocol version, Python version, and package and version.

        Raises:
            RuntimeError: If the worker speaks another protocol or reports another package or version.
        """
        identity = self.request({"op": "hello"})
        if identity.get("protocol") != _frames.PROTOCOL_VERSION:
            msg = f"The isolated worker speaks protocol {identity.get('protocol')!r}, not {_frames.PROTOCOL_VERSION}."
            raise RuntimeError(msg)
        if package is not None and identity.get("package") != package:
            msg = f"The isolated worker runs {identity.get('package')!r}, not {package!r}."
            raise RuntimeError(msg)
        if version is not None and identity.get("version") != version:
            msg = f"The isolated worker runs {package} {identity.get('version')}, but {version} is required."
            raise RuntimeError(msg)
        return identity

    def close(self) -> None:
        """Ask the worker to exit, then stop it and its subprocesses if it does not."""
        self._finalizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()


def _stop(session: isolate.Session, requests: BinaryIO, responses: BinaryIO, timeout: float) -> None:
    with contextlib.suppress(OSError, ValueError, ProtocolError):
        if session.poll() is None:
            _frames.write_frame(requests, {"op": "close"})
    for stream in (requests, responses):
        with contextlib.suppress(OSError):
            stream.close()
    # Session.close() waits before SIGTERM only for a worker whose stdin it owns; this one's is /dev/null.
    with contextlib.suppress(subprocess.TimeoutExpired):
        session.wait(timeout=timeout)
    session.close()


__all__ = ["WORKER_MODULE", "IsolatedWorker", "ProtocolError", "WorkerError"]
