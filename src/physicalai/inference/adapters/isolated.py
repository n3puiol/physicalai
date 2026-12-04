# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in base adapter for policies served from an isolated worker process.

This is a leaf module: core ``physicalai.inference`` never imports it so
torch-free edge deployments and non-isolated adapters never pull in
``physicalai.isolate``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

# nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from loguru import logger

from physicalai import isolate
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.callbacks.base import Callback
from physicalai.inference.utils.observation import ModalityIoSpec, pack_action_chunk, split_observation
from physicalai.isolate import environment_record, require_environment

if TYPE_CHECKING:
    # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
    from importlib.resources.abc import Traversable

    import numpy as np

    from physicalai.inference.model import InferenceModel

_KNOWN_ACCELERATORS = frozenset({"cpu", "cuda", "cu128", "cu132", "xpu"})
RUNTIME_WORKER_KIT: Traversable = resources.files("physicalai.inference.adapters") / "_worker_kit"


def _device_accelerator(device: str) -> str:
    base = device.split(":", 1)[0].strip().lower()
    return base if base in _KNOWN_ACCELERATORS else "auto"


@dataclass(frozen=True)
class LoadPlan:
    """Single-pass plan produced by :meth:`IsolatedRuntimeAdapter.prepare_load`.

    Attributes:
        env: Environment declaration required to serve the artifact.
        load_kwargs: Keyword arguments forwarded to the worker's ``load`` handler.
        worker_env: Optional environment variables merged into the worker process.
        descriptor: Optional validated artifact descriptor committed atomically on load.
        io: Optional modality I/O specification enabling built-in observation/action packing.
    """

    env: isolate.Environment
    load_kwargs: dict[str, Any]
    worker_env: Mapping[str, str] | None = None
    descriptor: Any = None
    io: ModalityIoSpec | None = None


class IsolatedRuntimeAdapter(RuntimeAdapter):
    """Base :class:`RuntimeAdapter` that hosts a policy inside a :class:`physicalai.isolate.Worker`.

    Subclasses set :attr:`entrypoint` (and optionally :attr:`handler`) and implement either
    :meth:`prepare_load` (recommended for descriptor-driven packages) or :meth:`environment`.
    When :attr:`LoadPlan.io` is set, :meth:`prepare_inputs` and :meth:`format_outputs`
    automatically convert Runtime observations and pack action chunks according to the
    class-level observation/action flags and deterministic :meth:`next_seed` counter.
    """

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable]
    handler: ClassVar[str | None] = None
    support_paths: ClassVar[tuple[str | os.PathLike[str] | Traversable, ...]] = ()
    video_batch_axis: ClassVar[bool] = False
    single_camera_fallback: ClassVar[bool] = False
    strict_unit_float: ClassVar[bool] = False
    strict_finite: ClassVar[bool] = False

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        seed: int | None = None,
        offline: bool = False,
        **kwargs: Any,  # noqa: ANN401  # ruff: ignore[noqa-comments] - forwarded to RuntimeAdapter.
    ) -> None:
        """Initialize the isolated runtime adapter.

        Args:
            device: Target inference device (for example ``"auto"``, ``"cpu"``, ``"cuda"``).
            interpreter: Optional user-managed Python interpreter path bypassing ``uv`` preparation.
            project: Optional project checkout passed to :class:`~physicalai.isolate.ExternalInterpreter`.
            seed: Optional base seed; :meth:`next_seed` yields ``seed + n`` for the n-th call since reset.
            offline: Forward ``offline=True`` to :meth:`~physicalai.isolate.Environment.prepare`.
            **kwargs: Extra backend-specific configuration stored in :attr:`config`.
        """
        super().__init__(device, **kwargs)
        self._interpreter: str | Path | None = interpreter
        self._project: str | Path | None = project
        self._seed: int | None = seed
        self._offline: bool = offline
        self._worker: isolate.Worker | None = None
        self.model_path: Path | None = None
        self.descriptor: Any = None
        self.io: ModalityIoSpec | None = None
        self._calls: int = 0

    def environment(self, artifact: Path) -> isolate.Environment:
        """Return the :class:`~physicalai.isolate.Environment` required to serve *artifact*.

        Subclasses must override either :meth:`prepare_load` or :meth:`environment`.

        Raises:
            NotImplementedError: If neither :meth:`prepare_load` nor :meth:`environment` is overridden.
        """
        del artifact
        msg = f"{type(self).__name__} must override prepare_load() or environment()."
        raise NotImplementedError(msg)

    def load_kwargs(self, artifact: Path) -> dict[str, Any]:
        """Build keyword arguments passed to the worker's ``load`` handler.

        Returns:
            Keyword arguments for ``worker.call("load", ...)``.
        """
        return {"model_path": str(artifact), "device": self.device}

    def worker_env(self, artifact: Path) -> Mapping[str, str] | None:  # noqa: ARG002, PLR6301  # ruff: ignore[noqa-comments] - subclass hook.
        """Return extra environment variables merged into the worker process environment."""
        return None

    def prepare_load(self, artifact: Path) -> LoadPlan:
        """Resolve environment, worker variables, load kwargs, and metadata in a single pass.

        The default implementation delegates to :meth:`environment`, :meth:`worker_env`,
        and :meth:`load_kwargs` so simpler subclasses keep working unchanged.

        Returns:
            A :class:`LoadPlan` describing how to launch and load *artifact*.
        """
        return LoadPlan(
            env=self.environment(artifact),
            load_kwargs=self.load_kwargs(artifact),
            worker_env=self.worker_env(artifact),
        )

    def next_seed(self) -> int | None:
        """Return the deterministic seed for the next prediction, or ``None`` if unseeded."""
        return None if self._seed is None else self._seed + self._calls

    def prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Transform adapter inputs into keyword arguments for the worker's ``predict`` handler.

        When :attr:`io` is populated, splits observations via
        :func:`~physicalai.inference.utils.observation.split_observation` and attaches
        ``"seed"`` when :meth:`next_seed` is not ``None``.

        Returns:
            Keyword arguments unpacked into ``worker.call("predict", ...)``.
        """
        if self.io is not None:
            kwargs = split_observation(
                inputs,
                self.io,
                video_batch_axis=self.video_batch_axis,
                single_camera_fallback=self.single_camera_fallback,
                strict_unit_float=self.strict_unit_float,
            )
            seed = self.next_seed()
            if seed is not None:
                kwargs["seed"] = seed
            return kwargs
        return {"inputs": inputs}

    def format_outputs(self, result: Any) -> dict[str, np.ndarray]:  # noqa: ANN401  # ruff: ignore[noqa-comments] - subclass hook.
        """Convert the worker's ``predict`` return value into an output dict.

        When :attr:`io` is populated, packs ``result["actions"]`` via
        :func:`~physicalai.inference.utils.observation.pack_action_chunk` and increments
        the deterministic seed call counter.

        Returns:
            Dictionary mapping output names to NumPy arrays.

        Raises:
            TypeError: If the worker did not return the expected mapping.
        """
        if self.io is not None:
            if not isinstance(result, Mapping) or "actions" not in result:
                msg = f"Isolated worker predict() must return a mapping with 'actions', got {type(result).__name__}."
                raise TypeError(msg)
            action = pack_action_chunk(result["actions"], self.io, strict_finite=self.strict_finite)
            self._calls += 1
            return {"action": action}
        if isinstance(result, Mapping):
            self._calls += 1
            return dict(result)
        msg = f"Isolated worker predict() must return a mapping, got {type(result).__name__}."
        raise TypeError(msg)

    def validate_loaded(self, plan: LoadPlan, info: Any) -> None:  # noqa: ANN401  # ruff: ignore[noqa-comments] - subclass hook.
        """Optional hook receiving *plan* and worker load metadata before atomic swap."""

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
            target = isolate.ExternalInterpreter(self._interpreter, project=self._project)
        else:
            target = env.prepare(accelerator, offline=self._offline)
        worker_env = None if not extra_env else {**os.environ, **extra_env}
        return isolate.Worker(
            target,
            self.entrypoint,
            handler=self.handler,
            package=env.package,
            env=worker_env,
            support_paths=self.support_paths,
            capture_stderr=True,
            log_label=type(self).__name__,
        )

    def attach_worker(
        self,
        worker: isolate.Worker,
        *,
        model_path: Path,
        load_info: Any = None,  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary worker load metadata.
        descriptor: Any = None,  # noqa: ANN401  # ruff: ignore[noqa-comments] - arbitrary artifact descriptor.
        io: ModalityIoSpec | None = None,
    ) -> None:
        """Atomically swap in *worker* and associated metadata, closing any previous worker."""
        previous = self._worker
        self._worker = worker
        self.model_path = Path(model_path)
        self.model = load_info
        self.descriptor = descriptor
        self.io = io
        self._calls = 0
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
        """Resolve the artifact's plan, start a worker, load the policy, and swap atomically."""
        artifact = Path(model_path)
        plan = self.prepare_load(artifact)
        worker = self.open_worker(plan.env, accelerator=_device_accelerator(self.device), extra_env=plan.worker_env)
        try:
            load_info = self._invoke_worker(worker, "load", **plan.load_kwargs)
            self.validate_loaded(plan, load_info)
            self.on_loaded(artifact, load_info)
        except BaseException:
            worker.close()
            raise
        self.attach_worker(
            worker,
            model_path=artifact,
            load_info=load_info,
            descriptor=plan.descriptor,
            io=plan.io,
        )

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run inference in the active isolated worker.

        Returns:
            Dictionary mapping output names to NumPy arrays.

        Raises:
            RuntimeError: If no worker is loaded.
        """
        if self._worker is None or self._worker.closed:
            msg = f"{type(self).__name__} is not loaded. Call load() first."
            raise RuntimeError(msg)
        return self.format_outputs(self.call("predict", **self.prepare_inputs(inputs)))

    def reset(self) -> None:
        """Reset the deterministic seed counter and forward ``reset`` to the active worker."""
        self._calls = 0
        if self._worker is not None and not self._worker.closed:
            self.call("reset")

    def close(self) -> None:
        """Close the active worker if running (idempotent)."""
        worker = self._worker
        self._worker = None
        self.model = None
        self.model_path = None
        self.descriptor = None
        self.io = None
        self._calls = 0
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
    "RUNTIME_WORKER_KIT",
    "IsolatedRuntimeAdapter",
    "LoadPlan",
    "ResetCallback",
    "environment_record",
    "require_environment",
]
