# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in base adapter for policies served from an isolated worker process.

This is a leaf module: core ``physicalai.inference`` never imports it so
torch-free edge deployments and non-isolated adapters never pull in
``physicalai.isolate``.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from loguru import logger

from physicalai import isolate
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.callbacks.base import Callback

if TYPE_CHECKING:
    from collections.abc import Iterable

    # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
    from importlib.resources.abc import Traversable

    import numpy as np

    from physicalai.inference.model import InferenceModel

_KNOWN_ACCELERATORS = frozenset({"cpu", "cuda", "cu128", "cu132", "xpu"})


def _device_accelerator(device: str) -> str:
    base = device.split(":", 1)[0].strip().lower()
    return base if base in _KNOWN_ACCELERATORS else "auto"


def environment_record(env: isolate.Environment, accelerator: str | None = None) -> dict[str, str]:
    """Return a ``{"name", "key"}`` descriptor for embedding in exported packages.

    Args:
        env: Environment declaration to record.
        accelerator: Explicit accelerator profile when *env* declares multiple profiles.

    Returns:
        Mapping containing the environment's ``name`` and SHA-256 ``key``.
    """
    return {"name": env.name or "default", "key": env.key(accelerator)}


def require_environment(
    record: Mapping[str, Any],
    declared: Iterable[isolate.Environment],
) -> isolate.Environment:
    """Resolve an exported ``{"name", "key"}`` record against declared environments.

    Checks every declared profile's :meth:`~physicalai.isolate.Environment.key`
    before any ``uv`` preparation occurs and returns the concrete single-profile
    :class:`~physicalai.isolate.Environment`.

    Args:
        record: Saved descriptor mapping containing ``"name"`` and ``"key"``.
        declared: Candidate environments declared by the plugin.

    Returns:
        The matching concrete single-profile :class:`~physicalai.isolate.Environment`.

    Raises:
        TypeError: If *record* is not a mapping.
        ValueError: If *record* is malformed or no declared profile matches ``(name, key)``.
    """
    if not isinstance(record, Mapping):
        msg = "Environment record must be a mapping with 'name' and 'key'."
        raise TypeError(msg)
    wanted_name = record.get("name")
    wanted_key = record.get("key")
    if not isinstance(wanted_name, str) or not wanted_name or not isinstance(wanted_key, str) or not wanted_key:
        msg = f"Environment record must contain non-empty string 'name' and 'key', got {dict(record)!r}."
        raise ValueError(msg)

    declared_names: list[str] = []
    for env in declared:
        env_name = env.name or "default"
        declared_names.append(env_name)
        if env_name != wanted_name:
            continue
        if env.profiles is None:
            if env.key() == wanted_key:
                return env
        else:
            for accel in env.accelerators:
                if env.key(accel) == wanted_key:
                    return env.for_accelerator(accel)

    available = ", ".join(sorted(set(declared_names))) or "<none>"
    msg = (
        f"Exported environment {wanted_name!r} (key {wanted_key[:12]}...) does not match any "
        f"declared environment profile (available: {available})."
    )
    raise ValueError(msg)


class IsolatedRuntimeAdapter(RuntimeAdapter):
    """Base :class:`RuntimeAdapter` that hosts a policy inside a :class:`physicalai.isolate.Worker`.

    Subclasses set :attr:`entrypoint` (and optionally :attr:`handler`) and implement
    :meth:`environment`. Simple plugins only need those declarations; complex plugins
    can override :meth:`load_kwargs`, :meth:`worker_env`, :meth:`prepare_inputs`,
    :meth:`format_outputs`, and :meth:`on_loaded`, or compose :meth:`open_worker`,
    :meth:`attach_worker`, and :meth:`call` directly.
    """

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable]
    handler: ClassVar[str | None] = None

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        offline: bool = False,
        **kwargs: Any,  # noqa: ANN401  # ruff: ignore[noqa-comments] - forwarded to RuntimeAdapter.
    ) -> None:
        """Initialize the isolated runtime adapter.

        Args:
            device: Target inference device (for example ``"auto"``, ``"cpu"``, ``"cuda"``).
            interpreter: Optional user-managed Python interpreter path bypassing ``uv`` preparation.
            offline: Forward ``offline=True`` to :meth:`~physicalai.isolate.Environment.prepare`.
            **kwargs: Extra backend-specific configuration stored in :attr:`config`.
        """
        super().__init__(device, **kwargs)
        self._interpreter: str | Path | None = interpreter
        self._offline: bool = offline
        self._worker: isolate.Worker | None = None
        self.model_path: Path | None = None

    @abstractmethod
    def environment(self, artifact: Path) -> isolate.Environment:
        """Return the :class:`~physicalai.isolate.Environment` required to serve *artifact*."""

    def load_kwargs(self, artifact: Path) -> dict[str, Any]:
        """Build keyword arguments passed to the worker's ``load`` handler.

        Returns:
            Keyword arguments for ``worker.call("load", ...)``.
        """
        return {"model_path": str(artifact), "device": self.device}

    def worker_env(self, artifact: Path) -> Mapping[str, str] | None:  # noqa: ARG002, PLR6301  # ruff: ignore[noqa-comments] - subclass hook.
        """Return extra environment variables merged into the worker process environment."""
        return None

    def prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR6301  # ruff: ignore[noqa-comments] - subclass hook.
        """Transform adapter inputs into keyword arguments for the worker's ``predict`` handler.

        Returns:
            Keyword arguments unpacked into ``worker.call("predict", ...)``.
        """
        return {"inputs": inputs}

    def format_outputs(self, result: Any) -> dict[str, np.ndarray]:  # noqa: ANN401, PLR6301  # ruff: ignore[noqa-comments] - subclass hook.
        """Convert the worker's ``predict`` return value into an output dict.

        Returns:
            Dictionary mapping output names to NumPy arrays.

        Raises:
            TypeError: If the worker did not return a mapping.
        """
        if isinstance(result, Mapping):
            return dict(result)
        msg = f"Isolated worker predict() must return a mapping, got {type(result).__name__}."
        raise TypeError(msg)

    def on_loaded(self, artifact: Path, info: Any) -> None:  # noqa: ANN401  # ruff: ignore[noqa-comments] - subclass hook.
        """Optional hook called after ``worker.call("load", ...)`` succeeds and before swap."""

    def open_worker(
        self,
        env: isolate.Environment,
        *,
        accelerator: str = "auto",
        extra_env: Mapping[str, str] | None = None,
    ) -> isolate.Worker:
        """Prepare *env* (or attach to the configured external interpreter) and start a worker.

        Args:
            env: Environment declaration to launch.
            accelerator: Accelerator profile passed to :meth:`~physicalai.isolate.Environment.prepare`.
            extra_env: Optional environment variables merged on top of ``os.environ``.

        Returns:
            A started :class:`~physicalai.isolate.Worker` after handshake completion.
        """
        target: isolate.PreparedEnvironment | isolate.ExternalInterpreter
        if self._interpreter is not None:
            logger.warning(
                "Using external interpreter {}; skipping uv.lock verification for environment {!r}.",
                self._interpreter,
                env.name or "default",
            )
            target = isolate.ExternalInterpreter(self._interpreter)
        else:
            target = env.prepare(accelerator, offline=self._offline)
        worker_env = None if not extra_env else {**os.environ, **extra_env}
        return isolate.Worker(
            target,
            self.entrypoint,
            handler=self.handler,
            package=env.package,
            env=worker_env,
            capture_stderr=True,
            log_label=type(self).__name__,
        )

    def attach_worker(
        self,
        worker: isolate.Worker,
        *,
        model_path: Path,
        load_info: Any = None,  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary worker load metadata.
    ) -> None:
        """Atomically swap in *worker* and close any previously attached worker."""
        previous = self._worker
        self._worker = worker
        self.model_path = Path(model_path)
        self.model = load_info
        if previous is not None and previous is not worker:
            previous.close()

    def call(self, method: str, /, **kwargs: Any) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary RPC payload.
        """Invoke *method* on the active worker.

        Returns:
            The value returned by the worker handler.

        Raises:
            RuntimeError: If no worker is loaded or the worker handler raises an error.
        """
        if self._worker is None or self._worker.closed:
            msg = f"{type(self).__name__} is not loaded. Call load() first."
            raise RuntimeError(msg)
        return self._invoke_worker(self._worker, method, **kwargs)

    def load(self, model_path: Path | str) -> None:
        """Resolve the artifact's environment, start a worker, load the policy, and swap atomically."""
        artifact = Path(model_path)
        env = self.environment(artifact)
        extra_env = self.worker_env(artifact)
        worker = self.open_worker(env, accelerator=_device_accelerator(self.device), extra_env=extra_env)
        try:
            load_info = self._invoke_worker(worker, "load", **self.load_kwargs(artifact))
            self.on_loaded(artifact, load_info)
        except BaseException:
            worker.close()
            raise
        self.attach_worker(worker, model_path=artifact, load_info=load_info)

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run inference in the active isolated worker.

        Returns:
            Dictionary mapping output names to NumPy arrays.
        """
        return self.format_outputs(self.call("predict", **self.prepare_inputs(inputs)))

    def reset(self) -> None:
        """Forward ``reset`` to the active worker when loaded."""
        if self._worker is not None and not self._worker.closed:
            self.call("reset")

    def close(self) -> None:
        """Close the active worker if running (idempotent)."""
        worker = self._worker
        self._worker = None
        self.model = None
        self.model_path = None
        if worker is not None:
            worker.close()

    def default_device(self) -> str:  # noqa: PLR6301  # ruff: ignore[noqa-comments] - RuntimeAdapter override.
        """Return ``"auto"`` so device selection happens inside the isolated worker."""
        return "auto"

    @property
    def input_names(self) -> list[str]:
        """Empty list so ``InferenceModel`` passes full observations through."""
        return []

    @property
    def output_names(self) -> list[str]:
        """Default output tensor names."""
        return ["action"]

    def _invoke_worker(self, worker: isolate.Worker, method: str, /, **kwargs: Any) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary RPC payload.
        try:
            return worker.call(method, **kwargs)
        except isolate.WorkerError as exc:
            msg = f"{type(self).__name__} worker failed in {method}(): {exc.error}: {exc.detail}"
            raise RuntimeError(msg) from exc


class ResetCallback(Callback):
    """Forward :meth:`InferenceModel.reset` to an adapter's ``reset()`` method.

    Temporary bridge for branches where :class:`RuntimeAdapter` does not yet
    define ``reset()``.
    """

    def __init__(self) -> None:
        """Initialize callback with no bound adapter."""
        self._adapter: Any = None

    def on_load(self, model: InferenceModel) -> None:
        """Capture the model's adapter after loading completes."""
        self._adapter = model.adapter

    def on_reset(self) -> None:
        """Call ``reset()`` on the bound adapter if present."""
        reset = getattr(self._adapter, "reset", None)
        if callable(reset):
            reset()

    def on_close(self) -> None:
        """Release the reference to the bound adapter."""
        self._adapter = None


__all__ = [
    "IsolatedRuntimeAdapter",
    "ResetCallback",
    "environment_record",
    "require_environment",
]
