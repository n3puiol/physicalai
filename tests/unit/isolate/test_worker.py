# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from physicalai.isolate import (
    ExternalInterpreter,
    ProtocolError,
    Worker,
    WorkerCancelledError,
    WorkerError,
    WorkerProtocolError,
    call,
    run_command,
    run_handler,
)
from physicalai.isolate._worker import protocol as _protocol

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX process semantics only")


def test_protocol_round_trips_nested_json_and_numpy_arrays() -> None:
    payload = {
        "op": "call",
        "id": 7,
        "kwargs": {
            "image": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
            "state": np.array([1.5, -2.25], dtype=">f4"),  # big-endian swapped to little-endian
            "mask": np.array([True, False], dtype=np.bool_),
            "scalar": np.float32(3.5),
            "nested": [{"task": "pick up cube", "none": None}],
        },
    }
    buf = io.BytesIO()
    _protocol.write_frame(buf, payload)
    buf.seek(0)

    decoded = _protocol.read_frame(buf)

    assert decoded is not None
    assert decoded["id"] == 7
    assert np.array_equal(decoded["kwargs"]["image"], payload["kwargs"]["image"])
    assert decoded["kwargs"]["state"].dtype == np.dtype("<f4")
    assert np.allclose(decoded["kwargs"]["state"], np.array([1.5, -2.25], dtype=np.float32))
    assert np.array_equal(decoded["kwargs"]["mask"], np.array([True, False]))
    assert decoded["kwargs"]["scalar"] == pytest.approx(3.5)
    assert decoded["kwargs"]["nested"] == [{"task": "pick up cube", "none": None}]
    assert _protocol.read_frame(buf) is None


@pytest.mark.parametrize(
    ("bad_message", "match"),
    [
        ({"arr": np.array(["a"], dtype=object)}, "cannot cross"),
        ({"obj": object()}, "cannot cross"),
        ({"__ndarray__": 0}, "Invalid message key"),
        ({"nan": float("nan")}, "non-JSON"),
    ],
)
def test_protocol_rejects_disallowed_values(bad_message: dict[str, Any], match: str) -> None:
    with pytest.raises(ProtocolError, match=match):
        _protocol.encode(bad_message)


def test_protocol_rejects_bad_magic_and_malformed_frames() -> None:
    with pytest.raises(ProtocolError, match="Invalid frame prefix"):
        _protocol.read_frame(io.BytesIO(b"NOPE\x00\x00\x00\x02{}"))

    bad_dtype_header = json.dumps({
        "body": {"x": {"__ndarray__": 0, "dtype": "|O", "shape": [1]}},
        "sizes": [8],
    }).encode()
    frame = struct.pack(">4sI", _protocol.MAGIC, len(bad_dtype_header)) + bad_dtype_header + b"\x00" * 8
    with pytest.raises(ProtocolError, match="Disallowed array dtype"):
        _protocol.read_frame(io.BytesIO(frame))

    with pytest.raises(ProtocolError, match="middle of a frame"):
        _protocol.read_frame(io.BytesIO(_protocol.MAGIC + b"\x00"))


def test_worker_persistent_rpc_with_numpy_and_stdio_isolation(tmp_path: Path) -> None:
    """print() and child processes cannot corrupt PAI1 frames; errors keep the worker alive."""
    script = tmp_path / "policy_worker.py"
    script.write_text(
        "import subprocess, sys\n"
        "import numpy as np\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.calls = 0\n"
        "        self.bias = 0.0\n"
        "    def load(self, bias: float):\n"
        "        print('noisy framework stdout during load', flush=True)\n"
        "        subprocess.run([sys.executable, '-c', \"print('child stdout noise')\"], check=True)\n"
        "        self.bias = bias\n"
        "        return {'loaded': True, 'bias': bias}\n"
        "    def predict(self, image, state):\n"
        "        self.calls += 1\n"
        "        if float(state[0]) < 0:\n"
        "            raise ValueError('negative state')\n"
        "        action = state.astype(np.float32) + self.bias + float(image.mean())\n"
        "        return {'action': action, 'calls': self.calls}\n"
        "    def reset(self):\n"
        "        self.calls = 0\n",
        encoding="utf-8",
    )

    with Worker(
        ExternalInterpreter(sys.executable),
        script,
        handler="Policy",
        package="numpy",
        expected_version=version("numpy"),
        capture_stderr=True,
    ) as worker:
        assert worker.identity["version"] == version("numpy")
        assert worker.call("load", bias=2.0) == {"loaded": True, "bias": 2.0}

        img = np.full((4, 4, 3), 10, dtype=np.uint8)
        out1 = worker.call("predict", image=img, state=np.array([1.0, 2.0], dtype=np.float32))
        assert np.allclose(out1["action"], np.array([13.0, 14.0], dtype=np.float32))
        assert out1["calls"] == 1

        # Handler errors surface as WorkerError without killing the worker.
        with pytest.raises(WorkerError, match="ValueError: negative state") as exc_info:
            worker.call("predict", image=img, state=np.array([-1.0], dtype=np.float32))
        assert exc_info.value.error == "ValueError"

        worker.call("reset")
        out2 = worker.call("predict", image=img, state=np.array([0.0], dtype=np.float32))
        assert out2["calls"] == 1
        assert np.allclose(out2["action"], np.array([12.0], dtype=np.float32))

    assert worker.closed


def test_worker_version_rejection_never_imports_handler(tmp_path: Path) -> None:
    marker = tmp_path / "imported"
    script = tmp_path / "worker.py"
    script.write_text(f"open({str(marker)!r}, 'w').close()\ndef work(): return 1\n", encoding="utf-8")

    with pytest.raises(WorkerProtocolError, match="outside the supported range"):
        Worker(
            ExternalInterpreter(sys.executable),
            script,
            package="numpy",
            supported_versions=lambda _: False,
        )
    assert not marker.exists()

    with pytest.raises(WorkerProtocolError, match="does not match the required version"):
        Worker(
            ExternalInterpreter(sys.executable),
            script,
            package="numpy",
            expected_version="0.0.0",
        )
    assert not marker.exists()


def test_worker_streaming_progress_and_in_process_cancellation(tmp_path: Path) -> None:
    """In-process cancellation stops cleanly before the host sends SIGTERM."""
    script = tmp_path / "train_worker.py"
    script.write_text(
        "import time\n"
        "def train(ctx, steps: int):\n"
        "    for step in range(1, steps + 1):\n"
        "        ctx.raise_if_cancelled(step - 1)\n"
        "        time.sleep(0.05)\n"
        "        ctx.progress(step, steps, {'loss': 1.0 / step, 'nan': float('nan')})\n"
        "        ctx.raise_if_cancelled(step)\n"
        "    return {'done': True}\n",
        encoding="utf-8",
    )
    events: list[tuple[str, dict[str, Any]]] = []

    with Worker(ExternalInterpreter(sys.executable), script, capture_stderr=True) as worker:
        terminated = False
        orig_terminate = worker.session.terminate

        def spy_terminate() -> None:
            nonlocal terminated
            terminated = True
            orig_terminate()

        worker.session.terminate = spy_terminate  # type: ignore[method-assign]

        with pytest.raises(WorkerCancelledError) as cancelled:
            worker.call(
                "train",
                steps=50,
                on_event=lambda name, data: events.append((name, data)),
                should_stop=lambda: len(events) >= 2,
            )

    assert not terminated
    assert cancelled.value.step is not None
    assert cancelled.value.step >= 2
    assert events[0] == ("progress", {"step": 1, "total": 50, "metrics": {"loss": 1.0}})
    assert events[1] == ("progress", {"step": 2, "total": 50, "metrics": {"loss": 0.5}})


def test_worker_run_subprocess_reports_json_progress_and_stops_on_cancel(tmp_path: Path) -> None:
    trainer = (
        "import json, sys, time\n"
        "for step in range(1, int(sys.argv[1]) + 1):\n"
        "    time.sleep(float(sys.argv[2]))\n"
        "    print(json.dumps({'step': step, 'loss': 1.0 / step}), flush=True)\n"
    )
    script = tmp_path / "sub_worker.py"
    script.write_text(
        f"TRAINER = {trainer!r}\n"
        "def train(ctx, steps: int, delay: float):\n"
        "    ctx.run_subprocess(['python', '-c', TRAINER, str(steps), str(delay)], total=steps)\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )
    events: list[dict[str, Any]] = []

    result = call(
        ExternalInterpreter(sys.executable),
        script,
        "train",
        kwargs={"steps": 2, "delay": 0.0},
        on_event=lambda name, data: events.append(data) if name == "progress" else None,
    )
    assert result == {"ok": True}
    assert events == [
        {"step": 1, "total": 2, "metrics": {"loss": 1.0}},
        {"step": 2, "total": 2, "metrics": {"loss": 0.5}},
    ]

    cancel_events: list[dict[str, Any]] = []
    started = time.monotonic()
    with pytest.raises(WorkerCancelledError) as cancelled:
        call(
            ExternalInterpreter(sys.executable),
            script,
            "train",
            kwargs={"steps": 100, "delay": 0.15},
            on_event=lambda name, data: cancel_events.append(data) if name == "progress" else None,
            should_stop=lambda: len(cancel_events) >= 2,
        )
    assert cancelled.value.step is not None
    assert cancelled.value.step >= 1
    assert time.monotonic() - started < 10.0


def test_worker_run_subprocess_parse_line_and_total_extraction(tmp_path: Path) -> None:
    """Custom parse_line extracts regex progress, and 'total' never leaks into metrics."""
    emitter = (
        "import json, sys\n"
        "print('noise line ignored', flush=True)\n"
        "print(json.dumps({'step': 1, 'total': 10, 'loss': 0.5, 'lr': 1e-3}), flush=True)\n"
        "print(json.dumps({'step': 2, 'total': True, 'loss': 0.25}), flush=True)\n"
        "print(json.dumps({'step': 3, 'loss': 0.1, 'skip': True}), flush=True)\n"
        "print('step=4/20 loss=0.05 acc=0.9', flush=True)\n"
        "print('step=5 loss=0.02', flush=True)\n"
    )
    script = tmp_path / "parse_worker.py"
    script.write_text(
        "import re\n"
        f"EMITTER = {emitter!r}\n"
        "PATTERN = re.compile(r'step=(?P<step>\\d+)(?:/(?P<total>\\d+))?\\s+loss=(?P<loss>[0-9.]+)(?:\\s+acc=(?P<acc>[0-9.]+))?')\n"
        "def run_json(ctx):\n"
        "    ctx.run_subprocess(\n"
        "        ['python', '-c', EMITTER],\n"
        "        total=99,\n"
        "        is_progress=lambda rec: not rec.get('skip'),\n"
        "    )\n"
        "    return {'ok': True}\n"
        "def _parse_regex(line):\n"
        "    match = PATTERN.search(line)\n"
        "    if match is None:\n"
        "        return None\n"
        "    return {\n"
        "        k: int(v) if k in {'step', 'total'} else float(v)\n"
        "        for k, v in match.groupdict().items()\n"
        "        if v is not None\n"
        "    }\n"
        "def run_regex(ctx):\n"
        "    ctx.run_subprocess(['python', '-c', EMITTER], total=50, parse_line=_parse_regex)\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )

    json_events: list[dict[str, Any]] = []
    assert call(
        ExternalInterpreter(sys.executable),
        script,
        "run_json",
        on_event=lambda name, data: json_events.append(data) if name == "progress" else None,
    ) == {"ok": True}
    assert json_events == [
        {"step": 1, "total": 10, "metrics": {"loss": 0.5, "lr": 1e-3}},
        # bool 'total' is ignored (falls back to caller total=99) and still excluded from metrics.
        {"step": 2, "total": 99, "metrics": {"loss": 0.25}},
    ]

    regex_events: list[dict[str, Any]] = []
    assert call(
        ExternalInterpreter(sys.executable),
        script,
        "run_regex",
        on_event=lambda name, data: regex_events.append(data) if name == "progress" else None,
    ) == {"ok": True}
    assert regex_events == [
        {"step": 4, "total": 20, "metrics": {"loss": 0.05, "acc": 0.9}},
        {"step": 5, "total": 50, "metrics": {"loss": 0.02}},
    ]


def test_worker_folder_entrypoint_from_zip_isolates_sibling_modules(tmp_path: Path) -> None:
    archive = tmp_path / "plugin.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("workers/helper.py", "FACTOR = 3\n")
        bundle.writestr("workers/handler.py", "import helper\ndef scale(x: int) -> int:\n    return x * helper.FACTOR\n")

    value = call(
        ExternalInterpreter(sys.executable),
        zipfile.Path(archive, "workers/"),
        "scale",
        handler="handler",
        kwargs={"x": 7},
    )
    assert value == 21


def test_run_handler_and_run_command_inherit_streams_and_status(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    script = tmp_path / "cli_worker.py"
    script.write_text(
        "def train(ctx, code: int):\n"
        "    print('hosted', ctx.hosted, flush=True)\n"
        "    ctx.run_subprocess(['python', '-c', f'raise SystemExit({code})'])\n",
        encoding="utf-8",
    )
    target = ExternalInterpreter(sys.executable)

    assert run_command(target, ["python", "-c", "print('native'); raise SystemExit(5)"]) == 5
    assert run_handler(target, script, "train", kwargs={"code": 4}) == 4
    assert capfd.readouterr().out == "native\nhosted False\n"


@posix_only
def test_child_subprocesses_do_not_inherit_protocol_fds(tmp_path: Path) -> None:
    """Protocol fds are O_CLOEXEC; fresh subprocesses spawned by a worker never see them."""
    script = tmp_path / "fd_worker.py"
    script.write_text(
        "import os, subprocess, sys\n"
        "def check():\n"
        "    out = subprocess.check_output(\n"
        "        [sys.executable, '-c', 'import os; print(sorted(int(x) for x in os.listdir(\"/proc/self/fd\")))'],\n"
        "        text=True,\n"
        "    )\n"
        "    return out.strip()\n",
        encoding="utf-8",
    )
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("/proc/self/fd unavailable")

    out = call(ExternalInterpreter(sys.executable), script, "check")
    assert out.startswith("[0, 1, 2")


def test_json_only_rpc_never_imports_numpy_in_worker(tmp_path: Path) -> None:
    """Workers that exchange only JSON messages stay pure stdlib with zero NumPy import."""
    script = tmp_path / "stdlib_worker.py"
    script.write_text(
        "import sys\ndef check(x: int) -> dict:\n    return {'x': x + 1, 'numpy_loaded': 'numpy' in sys.modules}\n",
        encoding="utf-8",
    )

    result = call(ExternalInterpreter(sys.executable), script, "check", kwargs={"x": 41})

    assert result == {"x": 42, "numpy_loaded": False}


def test_worker_can_import_its_own_protocol_and_host_modules_without_collision(tmp_path: Path) -> None:
    """Isolate's internal ``_worker`` modules must not shadow plugin ``protocol`` or ``host`` modules."""
    folder = tmp_path / "plugin_worker"
    folder.mkdir()
    (folder / "protocol.py").write_text("SENTINEL = 'plugin-protocol'\n", encoding="utf-8")
    (folder / "host.py").write_text("SENTINEL = 'plugin-host'\n", encoding="utf-8")
    (folder / "handler.py").write_text(
        "import host, protocol\ndef check() -> list[str]:\n    return [protocol.SENTINEL, host.SENTINEL]\n",
        encoding="utf-8",
    )

    result = call(ExternalInterpreter(sys.executable), folder, "check", handler="handler")

def test_external_interpreter_project_sets_worker_project_env(tmp_path: Path) -> None:
    """ExternalInterpreter.project populates PHYSICALAI_WORKER_PROJECT across Worker, run_handler, and run_command."""
    project_dir = tmp_path / "checkout"
    project_dir.mkdir()
    marker = tmp_path / "seen.txt"

    script = tmp_path / "project_worker.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def echo(out: str | None = None) -> str | None:\n"
        "    val = os.environ.get('PHYSICALAI_WORKER_PROJECT')\n"
        "    if out is not None:\n"
        "        Path(out).write_text(val or '', encoding='utf-8')\n"
        "    return val\n",
        encoding="utf-8",
    )

    target = ExternalInterpreter(sys.executable, project=project_dir)
    assert target.project == project_dir

    # Worker / call
    assert call(target, script, "echo") == str(project_dir)
    # Explicit env override wins
    assert call(target, script, "echo", env={**os.environ, "PHYSICALAI_WORKER_PROJECT": "/override"}) == "/override"

    # run_handler
    from physicalai.isolate import run_command, run_handler

    rc = run_handler(target, script, "echo", kwargs={"out": str(marker)})
    assert rc == 0
    assert marker.read_text(encoding="utf-8") == str(project_dir)

    # run_command
    cmd_marker = tmp_path / "cmd_seen.txt"
    rc = run_command(
        target,
        [
            "python",
            "-c",
            f"import os, pathlib; pathlib.Path({str(cmd_marker)!r}).write_text(os.environ.get('PHYSICALAI_WORKER_PROJECT', ''))",
        ],
    )
    assert rc == 0
    assert cmd_marker.read_text(encoding="utf-8") == str(project_dir)

    with pytest.raises(ValueError, match="project path cannot be empty"):
        ExternalInterpreter(sys.executable, project="")


def test_isolate_environment_record_and_require_environment(tmp_path: Path) -> None:
    """environment_record(include_source=True) and require_environment live in physicalai.isolate."""
    from physicalai.isolate import BundledProject, Environment, SyncProfile, environment_record, require_environment

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname = 'p'\nversion = '0.1.0'\n", encoding="utf-8")
    (proj / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    env = Environment(
        source=BundledProject(proj),
        profiles={"cpu": SyncProfile(extras=("cpu",)), "cuda": SyncProfile(extras=("cu128",))},
        name="main",
        owner="acme",
        package="numpy",
    )
    rec = environment_record(env, accelerator="cpu", include_source=True)
    assert rec["name"] == "main"
    assert rec["key"] == env.key("cpu")
    assert rec["framework"] == "acme"
    assert rec["source"] == env.source.provenance()
    assert require_environment(rec, [env]) == env.for_accelerator("cpu")

    env_no_owner = Environment(source=BundledProject(proj), profile=SyncProfile(), name="plain")
    rec_plain = environment_record(env_no_owner, include_source=True)
    assert "framework" not in rec_plain
    assert rec_plain["source"] == env_no_owner.source.provenance()


def test_worker_support_paths_rpc_direct_shadowing_and_isolation(tmp_path: Path) -> None:
    """support_paths are staged via CLI flags, trail entrypoint/stdlib, populate ctx.support_paths, and hide siblings."""
    support_dir = tmp_path / "support_dir"
    support_dir.mkdir()
    (support_dir / "kit_helper.py").write_text("VALUE = 'from-kit'\n", encoding="utf-8")
    (support_dir / "shared.py").write_text("SOURCE = 'support'\n", encoding="utf-8")
    (support_dir / "json.py").write_text("SHADOWED = True\n", encoding="utf-8")

    single_container = tmp_path / "single_container"
    single_container.mkdir()
    single_file = single_container / "solo_helper.py"
    single_file.write_text("TAG = 'solo'\n", encoding="utf-8")
    (single_container / "secret_sibling.py").write_text("LEAK = True\n", encoding="utf-8")

    archive = tmp_path / "kit.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("zipkit/zip_helper.py", "ZIP_TAG = 'from-zip'\n")

    worker_dir = tmp_path / "plugin_worker"
    worker_dir.mkdir()
    (worker_dir / "shared.py").write_text("SOURCE = 'entrypoint'\n", encoding="utf-8")
    (worker_dir / "handler.py").write_text(
        "import importlib, json, sys\n"
        "from pathlib import Path\n"
        "import kit_helper, shared, solo_helper, zip_helper\n"
        "def inspect_env(ctx, out: str | None = None) -> dict:\n"
        "    sibling_importable = True\n"
        "    try:\n"
        "        importlib.import_module('secret_sibling')\n"
        "    except ModuleNotFoundError:\n"
        "        sibling_importable = False\n"
        "    result = {\n"
        "        'kit': kit_helper.VALUE,\n"
        "        'solo': solo_helper.TAG,\n"
        "        'zip': zip_helper.ZIP_TAG,\n"
        "        'shared': shared.SOURCE,\n"
        "        'json_shadowed': hasattr(json, 'SHADOWED'),\n"
        "        'sibling_importable': sibling_importable,\n"
        "        'support_count': len(ctx.support_paths),\n"
        "        'support_exist': all(Path(p).is_dir() for p in ctx.support_paths),\n"
        "        'entrypoint_before_support': sys.path.index(str(Path(__file__).resolve().parent)) < sys.path.index(str(ctx.support_paths[0])),\n"
        "    }\n"
        "    if out is not None:\n"
        "        Path(out).write_text(json.dumps(result), encoding='utf-8')\n"
        "    return result\n",
        encoding="utf-8",
    )

    support = (support_dir, single_file, zipfile.Path(archive, "zipkit/"))
    target = ExternalInterpreter(sys.executable)

    rpc_result = call(target, worker_dir, "inspect_env", handler="handler", support_paths=support)
    assert rpc_result == {
        "kit": "from-kit",
        "solo": "solo",
        "zip": "from-zip",
        "shared": "entrypoint",
        "json_shadowed": False,
        "sibling_importable": False,
        "support_count": 3,
        "support_exist": True,
        "entrypoint_before_support": True,
    }

    direct_out = tmp_path / "direct.json"
    rc = run_handler(
        target,
        worker_dir,
        "inspect_env",
        handler="handler",
        kwargs={"out": str(direct_out)},
        support_paths=support,
    )
    assert rc == 0
    assert json.loads(direct_out.read_text(encoding="utf-8")) == rpc_result


def test_worker_support_paths_rejects_env_injection_and_keeps_own_dir_off_sys_path(tmp_path: Path) -> None:
    """Host env vars cannot inject support paths, and isolate's _worker dir stays off sys.path."""
    injected = tmp_path / "injected"
    injected.mkdir()
    (injected / "evil_mod.py").write_text("PWNED = True\n", encoding="utf-8")

    script = tmp_path / "check_worker.py"
    script.write_text(
        "import importlib, sys\n"
        "def check(ctx, own_dir: str) -> dict:\n"
        "    try:\n"
        "        importlib.import_module('evil_mod')\n"
        "        imported_evil = True\n"
        "    except ModuleNotFoundError:\n"
        "        imported_evil = False\n"
        "    return {\n"
        "        'imported_evil': imported_evil,\n"
        "        'own_on_path': own_dir in sys.path,\n"
        "        'support_paths': [str(p) for p in ctx.support_paths],\n"
        "    }\n",
        encoding="utf-8",
    )

    own_dir = str(Path(_protocol.__file__).resolve().parent)
    result = call(
        ExternalInterpreter(sys.executable),
        script,
        "check",
        kwargs={"own_dir": own_dir},
        support_paths=(own_dir,),
        env={
            **os.environ,
            "PHYSICALAI_WORKER_SUPPORT_PATHS": str(injected),
            "PHYSICALAI_SUPPORT_PATHS": str(injected),
        },
    )
    assert result["imported_evil"] is False
    assert result["own_on_path"] is False


@pytest.mark.parametrize("with_should_stop", [False, True])
def test_worker_aborts_immediately_when_on_event_raises(tmp_path: Path, with_should_stop: bool) -> None:
    """Host callback failure force-closes a busy worker instead of waiting for close_timeout."""
    script = tmp_path / "busy_worker.py"
    script.write_text(
        "import time\n"
        "def busy(ctx):\n"
        "    for step in range(1, 200):\n"
        "        ctx.progress(step, 200, {'loss': 1.0})\n"
        "        time.sleep(0.2)\n"
        "    return {'done': True}\n",
        encoding="utf-8",
    )

    def fail_on_event(_name: str, _data: dict[str, Any]) -> None:
        msg = "host callback failed"
        raise RuntimeError(msg)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="host callback failed"):
        with Worker(ExternalInterpreter(sys.executable), script, capture_stderr=True) as worker:
            worker.call(
                "busy",
                on_event=fail_on_event,
                should_stop=(lambda: False) if with_should_stop else None,
            )

    elapsed = time.monotonic() - started
    assert elapsed < 3.0, f"Expected immediate abort (<3.0s), took {elapsed:.2f}s"
    assert worker.closed
    assert worker.session.poll() is not None



