# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest

from physicalai import isolate
from physicalai.inference.adapters.isolated import (
    IsolatedRuntimeAdapter,
    LoadPlan,
    ResetCallback,
    environment_record,
    require_environment,
)
from physicalai.inference.utils import ModalityIoSpec

if TYPE_CHECKING:
    from collections.abc import Mapping


def _source_root_env() -> dict[str, str]:
    source_root = Path(__file__).resolve().parents[3] / "src"
    python_path = os.pathsep.join(
        part for part in (str(source_root), os.environ.get("PYTHONPATH", "")) if part
    )
    return {**os.environ, "PYTHONPATH": python_path}


def _make_bundled_project(path: Path, marker: str = "v1") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text("[project]\nname = 'dummy'\nversion = '0.1.0'\n", encoding="utf-8")
    (path / "uv.lock").write_text(f"version = 1\n# {marker}\n", encoding="utf-8")
    return path


def _write_policy_worker(path: Path) -> Path:
    path.write_text(
        "import os\n"
        "import numpy as np\n"
        "class DummyPolicy:\n"
        "    def __init__(self):\n"
        "        self.bias = 0.0\n"
        "        self.calls = 0\n"
        "        self.resets = 0\n"
        "    def load(self, model_path: str, device: str, fail: bool = False):\n"
        "        if fail:\n"
        "            raise ValueError('simulated load failure')\n"
        "        self.bias = float(open(model_path, encoding='utf-8').read().strip())\n"
        "        return {'bias': self.bias, 'device': device, 'tag': os.environ.get('DUMMY_WORKER_TAG', '')}\n"
        "    def predict(self, inputs: dict):\n"
        "        self.calls += 1\n"
        "        state = np.asarray(inputs['observation.state'], dtype=np.float32)\n"
        "        if float(state[0]) < 0:\n"
        "            raise ValueError('negative observation')\n"
        "        return {'action': state + self.bias, 'calls': np.array([self.calls], dtype=np.int64)}\n"
        "    def reset(self):\n"
        "        self.calls = 0\n"
        "        self.resets += 1\n"
        "    def stats(self):\n"
        "        return {'calls': self.calls, 'resets': self.resets, 'bias': self.bias}\n",
        encoding="utf-8",
    )
    return path


def test_import_boundary_inference_never_imports_isolate() -> None:
    """Importing physicalai.inference and physicalai.inference.model must never pull in physicalai.isolate."""
    script = """
import sys
import physicalai.inference
import physicalai.inference.model
import physicalai.inference.adapters

loaded_isolate = [name for name in sys.modules if name == "physicalai.isolate" or name.startswith("physicalai.isolate.")]
assert not loaded_isolate, loaded_isolate
assert "physicalai.inference.adapters.isolated" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=_source_root_env(),
    )
    assert result.returncode == 0, result.stderr


def test_import_boundary_isolate_never_imports_inference_or_numpy() -> None:
    """Importing physicalai.isolate must leave physicalai.inference and numpy out of sys.modules."""
    script = """
import sys
import physicalai.isolate

forbidden = [
    name
    for name in sys.modules
    if name == "numpy"
    or name.startswith("numpy.")
    or name == "physicalai.inference"
    or name.startswith("physicalai.inference.")
]
assert not forbidden, forbidden
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=_source_root_env(),
    )
    assert result.returncode == 0, result.stderr


def test_environment_record_and_require_environment_multi_profile(tmp_path: Path) -> None:
    proj_a = _make_bundled_project(tmp_path / "proj_a", "a")
    proj_b = _make_bundled_project(tmp_path / "proj_b", "b")

    env_multi = isolate.Environment(
        source=isolate.BundledProject(proj_a),
        profiles={
            "cpu": isolate.SyncProfile(extras=("cpu",)),
            "cuda": isolate.SyncProfile(extras=("cu128",)),
        },
        name="vla",
        owner="acme",
        package="numpy",
        distribution="physicalai-acme-plugin",
    )
    env_single = isolate.Environment(
        source=isolate.BundledProject(proj_b),
        profile=isolate.SyncProfile(extras=("cpu",)),
        name="other",
        package="numpy",
    )

    cuda_rec = environment_record(env_multi, accelerator="cuda")
    assert cuda_rec == {"name": "vla", "key": env_multi.key("cuda")}

    matched = require_environment(cuda_rec, [env_single, env_multi])
    assert matched.profiles is None
    assert matched.profile == isolate.SyncProfile(extras=("cu128",))
    assert matched.key() == cuda_rec["key"]
    assert matched.name == "vla"
    assert matched.owner == "acme"
    assert matched.package == "numpy"
    assert matched.distribution == "physicalai-acme-plugin"

    single_rec = environment_record(env_single)
    assert require_environment(single_rec, [env_multi, env_single]) == env_single

    with pytest.raises(ValueError, match="does not match"):
        require_environment({"name": "vla", "key": "0" * 64}, [env_multi, env_single])

    with pytest.raises(ValueError, match="does not match"):
        require_environment({"name": "missing", "key": env_multi.key("cpu")}, [env_multi])

    with pytest.raises(ValueError, match="non-empty string"):
        require_environment({"name": "vla", "key": ""}, [env_multi])


def test_require_environment_mismatch_raises_before_env_prepare(tmp_path: Path) -> None:
    """A mismatched environment key must fail in load() before env.prepare() is ever called."""
    proj = _make_bundled_project(tmp_path / "proj")
    prepare_called = False

    class GuardEnvironment(isolate.Environment):
        def prepare(self, *args: Any, **kwargs: Any) -> isolate.PreparedEnvironment:
            nonlocal prepare_called
            prepare_called = True
            msg = "prepare() should never be reached on key mismatch"
            raise AssertionError(msg)

    declared = GuardEnvironment(
        source=isolate.BundledProject(proj),
        profiles={"cpu": isolate.SyncProfile(extras=("cpu",)), "cuda": isolate.SyncProfile(extras=("cu128",))},
        name="acme",
        package="numpy",
    )
    worker_script = _write_policy_worker(tmp_path / "worker.py")

    class GuardAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        handler: ClassVar[str | None] = "DummyPolicy"

        def environment(self, artifact: Path) -> isolate.Environment:
            del artifact
            return require_environment({"name": "acme", "key": "f" * 64}, [declared])

    adapter = GuardAdapter()
    with pytest.raises(ValueError, match="does not match"):
        adapter.load(tmp_path / "artifact")

    assert not prepare_called


def test_isolated_runtime_adapter_real_process_lifecycle(tmp_path: Path) -> None:
    """Full real-process lifecycle: load, predict (NumPy), handler error recovery, reset, close."""
    proj = _make_bundled_project(tmp_path / "proj")
    worker_script = _write_policy_worker(tmp_path / "worker.py")
    artifact = tmp_path / "bias.txt"
    artifact.write_text("2.5\n", encoding="utf-8")

    env = isolate.Environment(
        source=isolate.BundledProject(proj),
        profile=isolate.SyncProfile(),
        name="dummy",
        package="numpy",
    )

    class DummyAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        handler: ClassVar[str | None] = "DummyPolicy"

        def environment(self, artifact: Path) -> isolate.Environment:
            del artifact
            return env

        def worker_env(self, artifact: Path) -> Mapping[str, str]:
            del artifact
            return {"DUMMY_WORKER_TAG": "edge-test"}

    adapter = DummyAdapter(interpreter=sys.executable)
    assert adapter.default_device() == "auto"
    assert adapter.input_names == []
    assert adapter.output_names == ["action"]

    # Before load: predict/call raise RuntimeError; reset is a no-op.
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict({"observation.state": np.array([1.0], dtype=np.float32)})
    adapter.reset()

    try:
        adapter.load(artifact)
        assert adapter.model == {"bias": 2.5, "device": "auto", "tag": "edge-test"}
        assert adapter.model_path == artifact

        out1 = adapter.predict({"observation.state": np.array([1.0, 2.0], dtype=np.float32)})
        assert np.allclose(out1["action"], np.array([3.5, 4.5], dtype=np.float32))
        assert int(out1["calls"][0]) == 1

        # Handler exception maps to RuntimeError and leaves the worker alive.
        with pytest.raises(RuntimeError, match="negative observation") as exc_info:
            adapter.predict({"observation.state": np.array([-1.0], dtype=np.float32)})
        assert isinstance(exc_info.value.__cause__, isolate.WorkerError)

        # Worker still serves predictions after the handler error.
        out2 = adapter.predict({"observation.state": np.array([0.0], dtype=np.float32)})
        assert np.allclose(out2["action"], np.array([2.5], dtype=np.float32))
        assert int(out2["calls"][0]) == 3

        # Reset forwards to worker.
        adapter.reset()
        assert adapter.call("stats") == {"calls": 0, "resets": 1, "bias": 2.5}

        # ResetCallback bridges InferenceModel.reset() -> adapter.reset().
        class _ModelHolder:
            def __init__(self, target_adapter: IsolatedRuntimeAdapter) -> None:
                self.adapter = target_adapter

        cb = ResetCallback()
        cb.on_load(_ModelHolder(adapter))  # type: ignore[arg-type]
        cb.on_reset()
        assert adapter.call("stats")["resets"] == 2
        cb.on_close()
        cb.on_reset()
        assert adapter.call("stats")["resets"] == 2
    finally:
        adapter.close()

    # close() is idempotent and subsequent predict() raises RuntimeError.
    adapter.close()
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict({"observation.state": np.array([1.0], dtype=np.float32)})


def test_failed_second_load_and_on_loaded_preserve_previous_worker(tmp_path: Path) -> None:
    """If a reload fails in worker.call('load') or on_loaded(), close the new worker and keep the old one."""
    proj = _make_bundled_project(tmp_path / "proj")
    worker_script = _write_policy_worker(tmp_path / "worker.py")
    artifact_ok = tmp_path / "ok.txt"
    artifact_ok.write_text("10.0\n", encoding="utf-8")
    artifact_bad_load = tmp_path / "bad_load.txt"
    artifact_bad_load.write_text("99.0\n", encoding="utf-8")
    artifact_bad_hook = tmp_path / "bad_hook.txt"
    artifact_bad_hook.write_text("50.0\n", encoding="utf-8")

    env = isolate.Environment(source=isolate.BundledProject(proj), name="atomic", package="numpy")
    opened_workers: list[isolate.Worker] = []

    class AtomicAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        handler: ClassVar[str | None] = "DummyPolicy"

        def environment(self, artifact: Path) -> isolate.Environment:
            del artifact
            return env

        def load_kwargs(self, artifact: Path) -> dict[str, Any]:
            return {
                "model_path": str(artifact),
                "device": self.device,
                "fail": artifact.name == "bad_load.txt",
            }

        def on_loaded(self, artifact: Path, info: Any) -> None:
            del info
            if artifact.name == "bad_hook.txt":
                msg = "simulated on_loaded failure"
                raise ValueError(msg)

        def open_worker(
            self,
            env: isolate.Environment,
            *,
            accelerator: str = "auto",
            extra_env: Mapping[str, str] | None = None,
        ) -> isolate.Worker:
            worker = super().open_worker(env, accelerator=accelerator, extra_env=extra_env)
            opened_workers.append(worker)
            return worker

    adapter = AtomicAdapter(interpreter=sys.executable)
    try:
        adapter.load(artifact_ok)
        first_worker = opened_workers[0]
        assert not first_worker.closed

        # 1. Worker load() raises -> second worker closed immediately, first worker stays alive.
        with pytest.raises(RuntimeError, match="simulated load failure"):
            adapter.load(artifact_bad_load)
        assert len(opened_workers) == 2
        assert opened_workers[1].closed
        assert not first_worker.closed

        out = adapter.predict({"observation.state": np.array([1.0], dtype=np.float32)})
        assert np.allclose(out["action"], np.array([11.0], dtype=np.float32))

        # 2. on_loaded() raises -> third worker closed immediately, first worker stays alive.
        with pytest.raises(ValueError, match="simulated on_loaded failure"):
            adapter.load(artifact_bad_hook)
        assert len(opened_workers) == 3
        assert opened_workers[2].closed
        assert not first_worker.closed

        out = adapter.predict({"observation.state": np.array([2.0], dtype=np.float32)})
        assert np.allclose(out["action"], np.array([12.0], dtype=np.float32))
    finally:
        adapter.close()
    assert opened_workers[0].closed


def test_external_interpreter_still_checks_package_in_handshake(tmp_path: Path) -> None:
    """ExternalInterpreter skips uv.lock verification but still checks package availability in handshake."""
    proj = _make_bundled_project(tmp_path / "proj")
    worker_script = _write_policy_worker(tmp_path / "worker.py")
    artifact = tmp_path / "bias.txt"
    artifact.write_text("1.0\n", encoding="utf-8")

    env = isolate.Environment(
        source=isolate.BundledProject(proj),
        name="missing-pkg",
        package="definitely-not-installed-package-xyz-999",
    )

    class MissingPkgAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        handler: ClassVar[str | None] = "DummyPolicy"

        def environment(self, artifact: Path) -> isolate.Environment:
            del artifact
            return env

    adapter = MissingPkgAdapter(interpreter=sys.executable)
    with pytest.raises(isolate.WorkerProtocolError, match="PackageNotFoundError"):
        adapter.load(artifact)


def test_offline_flag_forwarded_to_env_prepare(tmp_path: Path) -> None:
    """offline=True on IsolatedRuntimeAdapter is forwarded to env.prepare(..., offline=True)."""
    proj = _make_bundled_project(tmp_path / "proj")
    worker_script = _write_policy_worker(tmp_path / "worker.py")
    artifact = tmp_path / "bias.txt"
    artifact.write_text("3.0\n", encoding="utf-8")

    seen_calls: list[tuple[str, bool]] = []

    class RecordingEnvironment(isolate.Environment):
        def prepare(
            self,
            accelerator: str = "auto",
            *,
            provider: isolate.Provider | None = None,
            offline: bool = False,
            labels: Mapping[str, str] | None = None,
        ) -> isolate.PreparedEnvironment:
            del provider, labels
            seen_calls.append((accelerator, offline))
            # Return an ExternalInterpreter target? No: raise a sentinel to verify offline without uv network access.
            msg = f"prepare-sentinel:accelerator={accelerator}:offline={offline}"
            raise RuntimeError(msg)

    env = RecordingEnvironment(
        source=isolate.BundledProject(proj),
        profile=isolate.SyncProfile(),
        name="offline-test",
        owner="acme",
        package="numpy",
    )

    class OfflineAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        handler: ClassVar[str | None] = "DummyPolicy"

        def environment(self, artifact: Path) -> isolate.Environment:
            del artifact
            return env

    adapter = OfflineAdapter(device="cpu", offline=True)
    with pytest.raises(RuntimeError, match="prepare-sentinel:accelerator=cpu:offline=True"):
        adapter.load(artifact)

    assert seen_calls == [("cpu", True)]


def test_load_plan_single_pass_io_seed_project_and_atomic_rollback(tmp_path: Path) -> None:
    """prepare_load runs once, forwards project/seed/io, and failed reload preserves prior state."""
    proj = _make_bundled_project(tmp_path / "proj")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    worker_script = tmp_path / "vla_worker.py"
    worker_script.write_text(
        "import os\n"
        "import numpy as np\n"
        "class VLAServer:\n"
        "    def __init__(self):\n"
        "        self.tag = ''\n"
        "    def load(self, tag: str, fail: bool = False):\n"
        "        if fail:\n"
        "            raise ValueError('bad reload')\n"
        "        self.tag = tag\n"
        "        return {'tag': tag, 'project': os.environ.get('PHYSICALAI_WORKER_PROJECT')}\n"
        "    def predict(self, video: dict, state: dict, task: str, seed: int | None = None):\n"
        "        val = float(seed if seed is not None else 0)\n"
        "        return {'actions': {'arm': np.full((2, 2), val, dtype=np.float32)}}\n"
        "    def reset(self):\n"
        "        return None\n",
        encoding="utf-8",
    )
    env = isolate.Environment(source=isolate.BundledProject(proj), name="vla", package="numpy")
    io_a = ModalityIoSpec(cameras={"cam": "front"}, state={"s": (0, 2)}, action={"arm": (0, 2)})
    io_b = ModalityIoSpec(cameras={"cam": "wrist"}, state={"s": (0, 2)}, action={"arm": (0, 2)})
    plan_calls = 0

    class PlanAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = worker_script
        handler: ClassVar[str | None] = "VLAServer"
        video_batch_axis: ClassVar[bool] = True
        single_camera_fallback: ClassVar[bool] = True

        def prepare_load(self, artifact: Path) -> LoadPlan:
            nonlocal plan_calls
            plan_calls += 1
            is_bad = artifact.name == "bad"
            return LoadPlan(
                env=env,
                load_kwargs={"tag": artifact.name, "fail": is_bad},
                descriptor={"name": artifact.name},
                io=io_b if is_bad else io_a,
            )

    adapter = PlanAdapter(interpreter=sys.executable, project=checkout, seed=100)
    obs = {"images": np.zeros((4, 4, 3), dtype=np.uint8), "state": np.zeros(2, dtype=np.float32), "task": "pick"}
    try:
        adapter.load(tmp_path / "good")
        assert plan_calls == 1
        assert adapter.descriptor == {"name": "good"}
        assert adapter.io == io_a
        assert adapter.model == {"tag": "good", "project": str(checkout)}
        assert adapter.next_seed() == 100

        out0 = adapter.predict(obs)["action"]
        out1 = adapter.predict(obs)["action"]
        assert out0.shape == (1, 2, 2)
        assert float(out0[0, 0, 0]) == 100.0
        assert float(out1[0, 0, 0]) == 101.0

        # Failed reload must preserve old worker, descriptor, io, and _calls!
        with pytest.raises(RuntimeError, match="bad reload"):
            adapter.load(tmp_path / "bad")
        assert plan_calls == 2
        assert adapter.descriptor == {"name": "good"}
        assert adapter.io == io_a
        assert adapter.next_seed() == 102

        # Reset zeroes _calls so seed replays from 100.
        adapter.reset()
        assert adapter.next_seed() == 100
        out_reset = adapter.predict(obs)["action"]
        np.testing.assert_array_equal(out_reset, out0)
    finally:
        adapter.close()
    assert adapter.descriptor is None
    assert adapter.io is None


def test_default_environment_raises_not_implemented(tmp_path: Path) -> None:
    class BareAdapter(IsolatedRuntimeAdapter):
        entrypoint: ClassVar[Path] = tmp_path / "worker.py"

    with pytest.raises(NotImplementedError, match="prepare_load"):
        BareAdapter().load(tmp_path / "artifact")
