# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from physicalai.isolate import (
    BundledProject,
    Environment,
    PreparedEnvironment,
    SyncProfile,
    _accelerator,
    canonical_accelerator,
    resolve_accelerator,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


def _write_project(root: Path, *, package: str = "demo", version: str = "1.2.3") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(f'[project]\nname = "{package}"\nversion = "{version}"\n', encoding="utf-8")
    (root / "uv.lock").write_text(
        f'version = 1\n\n[[package]]\nname = "{package}"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    return root


def test_multi_profile_environment_resolves_to_canonical_concrete_key(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "env")
    env = Environment(
        source=BundledProject(project),
        profiles={
            "cpu": SyncProfile(python="3.12", extras=("cpu",)),
            "cu132": SyncProfile(python="3.12", extras=("cu132",)),
            "xpu": SyncProfile(python="3.12", extras=("xpu",)),
        },
        name="default",
        owner="acme",
        package="demo",
        distribution="physicalai-acme-plugin",
    )

    assert env.accelerators == ("cpu", "cuda", "xpu")
    # Ambiguous key() refuses to silently probe host hardware.
    with pytest.raises(ValueError, match="Pass accelerator="):
        env.key()

    selected, concrete = env.resolve("cu128")
    assert selected == "cuda"
    assert concrete.profile == SyncProfile(python="3.12", extras=("cu132",))
    plain = Environment(source=BundledProject(project), profile=SyncProfile(python="3.12", extras=("cu132",)))
    assert env.key("cuda") == concrete.key() == plain.key()
    assert env.locked_version() == "1.2.3"


def test_single_accelerator_profiles_key_is_unambiguous(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "env")
    env = Environment(
        source=BundledProject(project),
        profiles={"cuda": SyncProfile(python="3.10")},
        name="default",
        owner="gr00t",
        package="demo",
    )
    plain = Environment(source=BundledProject(project), profile=SyncProfile(python="3.10"))

    assert env.key() == env.key("cuda") == plain.key()


def test_environment_prepare_records_standard_and_extra_labels(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "env")
    env = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile(extras=("cpu",))},
        name="export",
        owner="lerobot",
        package="demo",
        distribution="physicalai-lerobot-policy-plugin",
    )
    recorded: dict[str, object] = {}

    class _FakeProvider:
        def prepare(
            self,
            environment: Environment,
            *,
            offline: bool = False,
            labels: Mapping[str, str] | None = None,
        ) -> PreparedEnvironment:
            recorded["env"] = environment
            recorded["offline"] = offline
            recorded["labels"] = dict(labels or {})
            assert environment.profile is not None
            return PreparedEnvironment(
                path=tmp_path / "cache",
                key=environment.key(),
                profile=environment.profile,
                labels=labels or {},
            )

    prepared = env.prepare("cpu", provider=_FakeProvider(), offline=True, labels={"custom": "yes"})

    assert recorded["offline"] is True
    assert recorded["labels"] == {
        "env.name": "export",
        "env.accelerator": "cpu",
        "env.key": env.key("cpu"),
        "env.owner": "lerobot",
        "env.distribution": "physicalai-lerobot-policy-plugin",
        "custom": "yes",
    }
    assert prepared.key == env.key("cpu")
    assert prepared.owner == "lerobot"
    assert prepared.name == "export"
    assert prepared.accelerator == "cpu"
    assert prepared.distribution == "physicalai-lerobot-policy-plugin"

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "payload.bin").write_bytes(b"0123456789")
    assert prepared.size_bytes() == 10


def test_environment_rejects_conflicting_profile_and_duplicate_accelerators(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "env")
    with pytest.raises(ValueError, match="either profile or profiles"):
        Environment(
            source=BundledProject(project),
            profile=SyncProfile(),
            profiles={"cpu": SyncProfile()},
        )
    with pytest.raises(ValueError, match="Duplicate accelerator profile 'cuda'"):
        Environment(
            source=BundledProject(project),
            profiles={"cuda": SyncProfile(), "cu128": SyncProfile()},
        )


def test_resolve_accelerator_handles_aliases_and_single_profile() -> None:
    assert canonical_accelerator("cu128") == "cuda"
    assert canonical_accelerator("CU132") == "cuda"
    assert resolve_accelerator("auto", allowed=("cuda",)) == "cuda"
    assert resolve_accelerator("cu128", allowed=("cpu", "cuda")) == "cuda"
    with pytest.raises(ValueError, match="not supported"):
        resolve_accelerator("xpu", allowed=("cpu", "cuda"))
    with pytest.raises(ValueError, match="Unsupported accelerator"):
        canonical_accelerator("tpu")


def test_environment_version_spec_is_metadata_and_preserved_across_resolve(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "env")
    without_spec = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile(extras=("cpu",)), "cuda": SyncProfile(extras=("cu132",))},
        package="demo",
    )
    with_spec = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile(extras=("cpu",)), "cuda": SyncProfile(extras=("cu132",))},
        package="demo",
        version_spec=" >=1.0,<2.0 ",
    )

    assert with_spec.version_spec == ">=1.0,<2.0"
    assert with_spec.key("cuda") == without_spec.key("cuda")
    assert with_spec.for_accelerator("cuda").version_spec == ">=1.0,<2.0"

    with pytest.raises(ValueError, match="Invalid environment version_spec"):
        Environment(source=BundledProject(project), version_spec="   ")
    with pytest.raises(ValueError, match="Invalid environment version_spec"):
        Environment(source=BundledProject(project), version_spec=">=1.0\n<2.0")


def test_hardware_detection_prefers_verified_nvidia_over_intel_igpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for name, vendor, class_code in (
        ("intel-igpu", "0x8086", "0x030000"),
        ("nvidia-dgpu", "0x10de", "0x030000"),
    ):
        device = tmp_path / name
        device.mkdir()
        (device / "vendor").write_text(vendor, encoding="ascii")
        (device / "class").write_text(class_code, encoding="ascii")

    monkeypatch.setattr(_accelerator, "_torch_accelerators", lambda: {"xpu": False, "cuda": False})

    # Verified nvidia-smi beats unverified Intel integrated display adapter.
    monkeypatch.setattr(_accelerator, "_smi_gpu_hardware", lambda: {"cuda"})
    assert _accelerator._hardware_accelerators(tmp_path) == ("cuda",)

    # When both xpu-smi and nvidia-smi report compute GPUs, xpu remains first and cuda stays fallback.
    monkeypatch.setattr(_accelerator, "_smi_gpu_hardware", lambda: {"xpu", "cuda"})
    assert _accelerator._hardware_accelerators(tmp_path) == ("xpu", "cuda")

    # When neither SMI tool is installed, PCI fallback prefers discrete NVIDIA over Intel display.
    monkeypatch.setattr(_accelerator, "_smi_gpu_hardware", set)
    assert _accelerator._hardware_accelerators(tmp_path) == ("cuda", "xpu")

    # Intel-only host without xpu-smi still falls back to PCI XPU.
    (tmp_path / "nvidia-dgpu" / "vendor").unlink()
    (tmp_path / "nvidia-dgpu" / "class").unlink()
    (tmp_path / "nvidia-dgpu").rmdir()
    assert _accelerator._hardware_accelerators(tmp_path) == ("xpu",)

    # End-to-end auto selection respects preference order from _hardware_accelerators().
    monkeypatch.setattr(_accelerator, "_hardware_accelerators", lambda: ("cuda", "xpu"))
    assert resolve_accelerator("auto", allowed=("cpu", "cuda", "xpu")) == "cuda"
    assert resolve_accelerator("auto", allowed=("cpu", "xpu")) == "xpu"
