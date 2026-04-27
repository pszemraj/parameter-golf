"""Root train_gpt entrypoint tests."""

from __future__ import annotations

from pathlib import Path

from pytest import MonkeyPatch

import train_gpt


ROOT_OVERRIDE_ENV = [
    "TRIGRAM_TOP_K",
    "CORE_DIM",
    "CORE_LAYERS",
    "CORE_EXPANSION",
    "NUM_BLOCKS",
    "TRAIN_SEQ_LEN",
    "SEQ_LEN",
    "BATCH_SIZE",
    "BPTT_CHUNKS",
    "CARRY_CHUNKS",
    "SCAN_BACKEND",
    "MAX_WALLCLOCK_SECONDS",
    "WALLCLOCK_WARMDOWN_SECONDS",
    "COMPILE",
    "FORCE_DEVICE",
]


def _clear_root_overrides(monkeypatch: MonkeyPatch) -> None:
    """Clear root-entrypoint override variables for deterministic tests.

    :param MonkeyPatch monkeypatch: Pytest monkeypatch fixture.
    """
    for name in ROOT_OVERRIDE_ENV:
        monkeypatch.delenv(name, raising=False)


def _value_after(cmd: list[str], flag: str) -> str:
    """Return the argument following a flag.

    :param list[str] cmd: Command argument vector.
    :param str flag: Flag whose value should be returned.
    :return str: Value immediately following ``flag``.
    """
    return cmd[cmd.index(flag) + 1]


def test_root_entrypoint_fresh_build_uses_k7_finalist_defaults(tmp_path: Path, monkeypatch) -> None:
    """Fresh root builds should match the documented Core/Amplifier finalist."""
    model_dir = tmp_path / "model"
    commands: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        commands.append(cmd)
        if "inspect_model.py" in cmd[1]:
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "spec.pt").write_bytes(b"spec")

    _clear_root_overrides(monkeypatch)
    monkeypatch.setenv("COREAMP_AUTO_TORCHRUN", "0")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(train_gpt, "run", fake_run)

    train_gpt.main()

    init_cmd, train_cmd = commands
    assert _value_after(init_cmd, "--core-dim") == "128"
    assert _value_after(init_cmd, "--core-layers") == "5"
    assert _value_after(init_cmd, "--core-expansion") == "4.0"
    assert _value_after(init_cmd, "--num-blocks") == "0"
    assert _value_after(init_cmd, "--trigram-memory") == "frozen"
    assert _value_after(init_cmd, "--trigram-top-k") == "7"
    assert _value_after(init_cmd, "--trigram-residual-clip") == "8.0"
    assert _value_after(init_cmd, "--trigram-confidence-count-cap") == "4096"

    assert _value_after(train_cmd, "--seq-len") == "2048"
    assert _value_after(train_cmd, "--batch-size") == "32"
    assert _value_after(train_cmd, "--bptt-chunks") == "2"
    assert _value_after(train_cmd, "--carry-chunks") == "8"
    assert _value_after(train_cmd, "--scan-backend") == "auto"
    assert _value_after(train_cmd, "--max-wallclock-seconds") == "570"
    assert "--compile" not in train_cmd


def test_root_entrypoint_forwards_trigram_top_k_override(tmp_path: Path, monkeypatch) -> None:
    """TRIGRAM_TOP_K should affect fresh root spec construction."""
    model_dir = tmp_path / "model"
    commands: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        commands.append(cmd)
        if "inspect_model.py" in cmd[1]:
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "spec.pt").write_bytes(b"spec")

    _clear_root_overrides(monkeypatch)
    monkeypatch.setenv("COREAMP_AUTO_TORCHRUN", "0")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
    monkeypatch.setenv("TRIGRAM_TOP_K", "6")
    monkeypatch.setattr(train_gpt, "run", fake_run)

    train_gpt.main()

    assert _value_after(commands[0], "--trigram-top-k") == "6"


def test_root_entrypoint_nonzero_rank_waits_and_uses_local_cuda(
    tmp_path: Path, monkeypatch
) -> None:
    """Non-primary torchrun ranks should not rebuild the shared spec."""
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "spec.pt").write_bytes(b"spec")
    commands: list[list[str]] = []

    _clear_root_overrides(monkeypatch)
    monkeypatch.setenv("COREAMP_AUTO_TORCHRUN", "0")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(train_gpt, "run", commands.append)

    train_gpt.main()

    assert len(commands) == 1
    train_cmd = commands[0]
    assert "inspect_model.py" not in train_cmd[1]
    assert _value_after(train_cmd, "--force-device") == "cuda:3"


def test_root_entrypoint_spawns_torchrun_for_visible_multi_gpu(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A plain root launch should delegate to torchrun when multiple GPUs are visible."""
    import torch

    calls: list[tuple[list[str], bool, dict[str, str]]] = []

    def fake_subprocess_run(cmd: list[str], *, check: bool, env: dict[str, str]) -> None:
        calls.append((cmd, check, env))

    _clear_root_overrides(monkeypatch)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("COREAMP_TORCHRUN_CHILD", raising=False)
    monkeypatch.setenv("COREAMP_AUTO_TORCHRUN", "1")
    monkeypatch.setenv("COREAMP_NPROC_PER_NODE", "8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(train_gpt.subprocess, "run", fake_subprocess_run)

    assert train_gpt.maybe_spawn_torchrun(tmp_path)

    assert len(calls) == 1
    cmd, check, child_env = calls[0]
    assert check is True
    assert cmd[:3] == [train_gpt.sys.executable, "-m", "torch.distributed.run"]
    assert "--standalone" in cmd
    assert "--nproc_per_node=8" in cmd
    assert cmd[-1] == str(tmp_path / "train_gpt.py")
    assert child_env["COREAMP_TORCHRUN_CHILD"] == "1"
