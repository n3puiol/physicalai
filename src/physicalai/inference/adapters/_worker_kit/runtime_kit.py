# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in worker helpers for isolated inference and ML runtime workers.

This module is staged into isolated plugin environments via ``support_paths``
and runs on Python 3.10+ with only standard-library imports at top level and
zero ``physicalai`` imports. Heavy libraries (``torch``, ``transformers``) are
imported lazily inside the functions that use them.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

_MISSING = object()
_AUTO_MODULES = (
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
)


@contextlib.contextmanager
def patched(obj: Any, attr: str, value: Any) -> Generator[None, None, None]:  # noqa: ANN401  # ruff: ignore[noqa-comments] - generic attribute patch helper.
    """Temporarily set *attr* on *obj* to *value* and restore it on exit.

    Yields:
        Control while *attr* holds *value*.
    """
    try:
        namespace = vars(obj)
    except TypeError:
        previous = getattr(obj, attr, _MISSING)
        setattr(obj, attr, value)
        try:
            yield
        finally:
            if previous is _MISSING:
                delattr(obj, attr)
            else:
                setattr(obj, attr, previous)
        return

    had_own = attr in namespace
    previous = namespace.get(attr, _MISSING)
    setattr(obj, attr, value)
    try:
        yield
    finally:
        if had_own:
            setattr(obj, attr, previous)
        else:
            delattr(obj, attr)


@contextlib.contextmanager
def argv_context(argv: Sequence[str]) -> Generator[None, None, None]:
    """Temporarily replace ``sys.argv`` with *argv* and restore it on exit.

    Yields:
        Control while ``sys.argv`` is replaced.
    """
    previous = list(sys.argv)
    sys.argv = [str(token) for token in argv]
    try:
        yield
    finally:
        sys.argv = previous


def guard_remote_code(*, allow: Callable[[str, str], Any] | None = None) -> None:
    """Block ``transformers`` remote-code execution unless explicitly resolved by *allow*.

    Fails closed: raises :class:`RuntimeError` if
    ``transformers.dynamic_module_utils.get_class_from_dynamic_module`` is missing
    or not callable so an upstream rename can never silently disable the guard.

    Replaces ``get_class_from_dynamic_module`` on ``transformers.dynamic_module_utils``
    and every already-imported ``transformers.*`` module that binds it.

    Args:
        allow: Optional resolver ``(class_reference, pretrained_model_name_or_path)``
            returning a trusted class/object, or ``None`` to refuse the request.

    Raises:
        RuntimeError: If ``transformers.dynamic_module_utils.get_class_from_dynamic_module``
            is absent or non-callable.
    """
    dynamic: Any = importlib.import_module("transformers.dynamic_module_utils")
    try:
        original = dynamic.get_class_from_dynamic_module
    except AttributeError as exc:
        msg = (
            "transformers.dynamic_module_utils.get_class_from_dynamic_module is missing; "
            "cannot enforce remote-code guard on this transformers version."
        )
        raise RuntimeError(msg) from exc
    if not callable(original):
        msg = (
            "transformers.dynamic_module_utils.get_class_from_dynamic_module is not callable; "
            "cannot enforce remote-code guard on this transformers version."
        )
        raise RuntimeError(msg)  # noqa: TRY004  # ruff: ignore[noqa-comments] - fail-closed RuntimeError contract.

    for name in _AUTO_MODULES:
        try:
            importlib.import_module(name)  # nosemgrep  # Fixed Transformers auto-module names.
        except ImportError:
            continue

    def guarded(
        class_reference: str,
        pretrained_model_name_or_path: Any = None,  # noqa: ANN401  # ruff: ignore[noqa-comments] - matches transformers signature.
        *_args: Any,  # noqa: ANN401
        **_kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        if allow is not None:
            path_arg = "" if pretrained_model_name_or_path is None else str(pretrained_model_name_or_path)
            resolved = allow(class_reference, path_arg)
            if resolved is not None:
                return resolved
        msg = f"Loading Python code ({class_reference!r}) from a model repository is disabled by Physical AI."
        raise RuntimeError(msg)

    dynamic.get_class_from_dynamic_module = guarded
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        mod_name = str(namespace.get("__name__", ""))
        if mod_name != "transformers" and not mod_name.startswith("transformers."):
            continue
        if namespace.get("get_class_from_dynamic_module") is original:
            namespace["get_class_from_dynamic_module"] = guarded


@contextlib.contextmanager
def seed_torch_rng(seed: int | None, *, cpu_randn_only: bool = False) -> Generator[None, None, None]:
    """Deterministically seed PyTorch random number generation for one block.

    Args:
        seed: Integer seed, or ``None`` for a no-op (never imports ``torch``).
        cpu_randn_only: When ``True``, patches ``torch.randn`` to draw float32 noise from
            a seeded CPU ``torch.Generator`` before casting to the requested device and dtype,
            keeping cross-backend noise identical. When ``False``, seeds ``torch.manual_seed``
            (and ``torch.cuda.manual_seed_all`` when CUDA is available).

    Yields:
        Control while seeding is active.
    """
    if seed is None:
        yield
        return

    import torch  # noqa: PLC0415

    int_seed = int(seed)
    if not cpu_randn_only:
        torch.manual_seed(int_seed)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int_seed)
        yield
        return

    native_randn = torch.randn
    generator = torch.Generator(device="cpu").manual_seed(int_seed)

    def randn(*size: Any, **kwargs: Any) -> Any:  # noqa: ANN401  # ruff: ignore[noqa-comments] - matches torch.randn.
        shape = kwargs.pop("size", None)
        if shape is None:
            shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
        noise = native_randn(*tuple(shape), generator=generator, dtype=torch.float32)
        return noise.to(device=kwargs.get("device") or "cpu", dtype=kwargs.get("dtype") or torch.float32)

    with patched(torch, "randn", randn):
        yield


__all__ = [
    "argv_context",
    "guard_remote_code",
    "patched",
    "seed_torch_rng",
]
