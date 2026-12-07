# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest

from physicalai import isolate
from physicalai.inference.adapters._worker_kit import physicalai_runtime_kit
from physicalai.inference.adapters.isolated import RUNTIME_WORKER_KIT, IsolatedRuntimeAdapter, LoadPlan


def _source_root_env() -> dict[str, str]:
    source_root = Path(__file__).resolve().parents[3] / "src"
    python_path = os.pathsep.join(
        part for part in (str(source_root), os.environ.get("PYTHONPATH", "")) if part
    )
    return {**os.environ, "PYTHONPATH": python_path}


def _fake_transformers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_symbol: bool = True,
    symbol_value: Any = None,
) -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    pkg = types.ModuleType("transformers")
    dynamic = types.ModuleType("transformers.dynamic_module_utils")
    auto_pkg = types.ModuleType("transformers.models")
    auto_sub = types.ModuleType("transformers.models.auto")
    auto_cfg = types.ModuleType("transformers.models.auto.configuration_auto")

    def original(class_ref: str, repo: str = "", *_args: Any, **_kwargs: Any) -> str:
        return f"original:{class_ref}:{repo}"

    if with_symbol:
        target = original if symbol_value is None else symbol_value
        dynamic.get_class_from_dynamic_module = target  # type: ignore[attr-defined]
        auto_cfg.get_class_from_dynamic_module = target  # type: ignore[attr-defined]

    unrelated = types.ModuleType("transformers_other")
    unrelated.get_class_from_dynamic_module = original  # type: ignore[attr-defined]

    # Clear any real transformers submodules from sys.modules for the duration of this test.
    for name in list(sys.modules):
        if name == "transformers" or name.startswith("transformers."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    monkeypatch.setitem(sys.modules, "transformers", pkg)
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", dynamic)
    monkeypatch.setitem(sys.modules, "transformers.models", auto_pkg)
    monkeypatch.setitem(sys.modules, "transformers.models.auto", auto_sub)
    monkeypatch.setitem(sys.modules, "transformers.models.auto.configuration_auto", auto_cfg)
    monkeypatch.setitem(sys.modules, "transformers_other", unrelated)
    return dynamic, auto_cfg, unrelated


def test_guard_remote_code_denies_all_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    dynamic, auto_cfg, unrelated = _fake_transformers(monkeypatch)
    orig_unrelated = unrelated.get_class_from_dynamic_module  # type: ignore[attr-defined]

    physicalai_runtime_kit.guard_remote_code()

    with pytest.raises(RuntimeError, match="disabled by Physical AI"):
        dynamic.get_class_from_dynamic_module("evil.Class", "/tmp/repo")  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="disabled by Physical AI"):
        auto_cfg.get_class_from_dynamic_module("evil.Class", "/tmp/repo")  # type: ignore[attr-defined]
    # Unrelated packages whose name merely starts with "transformers" stay untouched.
    assert unrelated.get_class_from_dynamic_module is orig_unrelated  # type: ignore[attr-defined]


def test_guard_remote_code_allow_resolver_and_fallback_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    dynamic, auto_cfg, _ = _fake_transformers(monkeypatch)

    class Trusted:
        pass

    seen: list[tuple[str, str]] = []

    def resolver(class_ref: str, repo: str) -> Any:
        seen.append((class_ref, repo))
        if class_ref == "trusted.Model":
            return Trusted
        if class_ref == "bad.Hash":
            msg = "digest mismatch"
            raise RuntimeError(msg)
        return None

    physicalai_runtime_kit.guard_remote_code(allow=resolver)

    assert dynamic.get_class_from_dynamic_module("trusted.Model", Path("/models/a")) is Trusted  # type: ignore[attr-defined]
    assert auto_cfg.get_class_from_dynamic_module("trusted.Model", None) is Trusted  # type: ignore[attr-defined]
    assert seen == [("trusted.Model", "/models/a"), ("trusted.Model", "")]

    with pytest.raises(RuntimeError, match="disabled by Physical AI"):
        dynamic.get_class_from_dynamic_module("unknown.Model", "/models/a")  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="digest mismatch"):
        dynamic.get_class_from_dynamic_module("bad.Hash", "/models/a")  # type: ignore[attr-defined]


def test_guard_remote_code_fails_closed_when_symbol_missing_or_not_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_transformers(monkeypatch, with_symbol=False)
    with pytest.raises(RuntimeError, match="get_class_from_dynamic_module is missing"):
        physicalai_runtime_kit.guard_remote_code()

    _fake_transformers(monkeypatch, with_symbol=True, symbol_value="not-a-function")
    with pytest.raises(RuntimeError, match="is not callable"):
        physicalai_runtime_kit.guard_remote_code()


def test_patched_restores_own_inherited_and_slotted_attributes() -> None:
    class Base:
        flag = "base"

    class Child(Base):
        pass

    class Slotted:
        __slots__ = ("value",)

        def __init__(self) -> None:
            self.value = 1

    child = Child()
    with physicalai_runtime_kit.patched(child, "flag", "override"):
        assert child.flag == "override"
        assert "flag" in vars(child)
    assert child.flag == "base"
    assert "flag" not in vars(child)

    slotted = Slotted()
    with pytest.raises(ValueError, match="boom"), physicalai_runtime_kit.patched(slotted, "value", 99):
        assert slotted.value == 99
        msg = "boom"
        raise ValueError(msg)
    assert slotted.value == 1


def test_argv_context_restores_sys_argv_on_success_and_error() -> None:
    original = list(sys.argv)
    with physicalai_runtime_kit.argv_context(["script.py", "--steps", "5"]):
        assert sys.argv == ["script.py", "--steps", "5"]
    assert sys.argv == original

    with pytest.raises(RuntimeError, match="fail"), physicalai_runtime_kit.argv_context(["x"]):
        assert sys.argv == ["x"]
        msg = "fail"
        raise RuntimeError(msg)
    assert sys.argv == original


def test_seed_torch_rng_noop_and_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    # seed=None never imports torch.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with physicalai_runtime_kit.seed_torch_rng(None):
        assert "torch" not in sys.modules

    seeded: list[tuple[str, int]] = []

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...], seed: int, dtype: str, device: str) -> None:
            self.shape = shape
            self.seed = seed
            self.dtype = dtype
            self.device = device

        def to(self, *, device: str, dtype: str) -> FakeTensor:
            return FakeTensor(self.shape, self.seed, dtype, device)

    class FakeGenerator:
        def __init__(self, *, device: str) -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> FakeGenerator:
            self.seed = seed
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.Size = tuple  # type: ignore[attr-defined]
    fake_torch.Generator = FakeGenerator  # type: ignore[attr-defined]
    fake_torch.manual_seed = lambda s: seeded.append(("cpu", s))  # type: ignore[attr-defined]
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        manual_seed_all=lambda s: seeded.append(("cuda", s)),
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    def fake_randn(*shape: int, generator: FakeGenerator | None = None, dtype: str = "float32") -> FakeTensor:
        return FakeTensor(tuple(shape), generator.seed if generator else -1, dtype, "cpu")

    fake_torch.randn = fake_randn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with physicalai_runtime_kit.seed_torch_rng(123):
        pass
    assert seeded == [("cpu", 123), ("cuda", 123)]

    with physicalai_runtime_kit.seed_torch_rng(42, cpu_randn_only=True):
        out = fake_torch.randn((2, 3), device="cuda:0", dtype="bfloat16")  # type: ignore[attr-defined]
        assert out.shape == (2, 3)
        assert out.seed == 42
        assert out.device == "cuda:0"
        assert out.dtype == "bfloat16"
    assert fake_torch.randn is fake_randn  # type: ignore[attr-defined]


def test_isolated_runtime_adapter_forwards_support_paths_to_worker(tmp_path: Path) -> None:
    worker_script = tmp_path / "kit_infer_worker.py"
    worker_script.write_text(
        "import physicalai_runtime_kit\n"
        "def load(model_path: str, device: str) -> dict:\n"
        "    with physicalai_runtime_kit.argv_context(['a', 'b']):\n"
        "        pass\n"
        "    return {'ok': True, 'has_guard': callable(physicalai_runtime_kit.guard_remote_code)}\n"
        "def predict(inputs: dict) -> dict:\n"
        "    return inputs\n"
        "def reset() -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname = 'p'\nversion = '0.1.0'\n", encoding="utf-8")
    (proj / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    class KitAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        support_paths: ClassVar[tuple[Any, ...]] = (RUNTIME_WORKER_KIT,)

        def prepare_load(self, artifact: Path) -> LoadPlan:
            env = isolate.Environment(source=isolate.BundledProject(proj), profile=isolate.SyncProfile())
            return LoadPlan(env=env, load_kwargs={"model_path": str(artifact), "device": self.device})

    adapter = KitAdapter(interpreter=sys.executable)
    try:
        adapter.load(tmp_path)
        assert adapter.model == {"ok": True, "has_guard": True}
    finally:
        adapter.close()


def test_worker_kit_and_inference_core_import_boundaries() -> None:
    """physicalai_runtime_kit is pure stdlib with zero physicalai imports, and inference core never imports isolate."""
    script = """
import sys
from pathlib import Path
import physicalai.inference
import physicalai.inference.model
import physicalai.inference.adapters

assert not [m for m in sys.modules if m == "physicalai.isolate" or m.startswith("physicalai.isolate.")]

# Execute physicalai_runtime_kit as a standalone top-level module in a clean namespace (no physicalai imports).
kit_dir = Path("src/physicalai/inference/adapters/_worker_kit").resolve()
sys.path.insert(0, str(kit_dir))
before = set(sys.modules)
import physicalai_runtime_kit
after = set(sys.modules) - before - {"physicalai_runtime_kit"}
forbidden = [m for m in after if m == "physicalai" or m.startswith(("physicalai.", "torch", "transformers", "numpy"))]
assert not forbidden, forbidden
"""
    repo_root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env=_source_root_env(),
    )
    assert result.returncode == 0, result.stderr
