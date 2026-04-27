#!/usr/bin/env python3
"""Root training entrypoint for the Core/Amplifier LM.

This fork-level script intentionally makes the root training path the
Core/Amplifier language model, so experimentation happens in the maintained
repo core rather than in historical transformer-style archives.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from core_amplifier_lm.config import DEFAULTS

ROOT_MODEL_DEFAULTS = {
    **DEFAULTS["model"],
    "core_dim": 128,
    "core_layers": 5,
    "core_expansion": 4.0,
    "num_blocks": 0,
    "residual_core": True,
    "residual_core_init": -3.0,
    "branch_lags": [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64],
    "branch_temporal_mode": "current",
    "branch_temporal_lag_scale": 1.0,
    "residual_token_gate_mode": "none",
    "branch_router_mode": "none",
    "base_bigram_delta": "none",
    "trigram_memory": "frozen",
    "trigram_top_k": 7,
    "trigram_log_scale_init": 0.0,
    "trigram_smoothing": 0.25,
    "trigram_residual_clip": 8.0,
    "trigram_confidence_count_cap": 4096,
    "residual_readout_delta_rank": 0,
    "residual_readout_delta_init_std": 0.02,
}

ROOT_TRAINING_DEFAULTS = {
    **DEFAULTS["training"],
    "seq_len": 2048,
    "batch_size": 32,
    "carry_chunks": 8,
    "bptt_chunks": 2,
    "num_steps": 8192,
    "learning_rate": 0.0035,
    "lr_schedule": "cosine",
    "min_lr": 0.0003,
    "warmup_steps": 100,
    "lr_hold_steps": 7000,
    "weight_decay": 0.001,
    "hard_loss_gamma": 0.5,
    "hard_loss_cap": 5.0,
    "grad_clip": 1.0,
    "scan_backend": "auto",
    "gradient_checkpointing": False,
    "log_state_every": 4096,
    "full_val_final": False,
}

ROOT_RUNTIME_DEFAULTS = {
    "val_every": 0,
    "val_steps": 0,
    "log_every": 512,
    "save_every": 4096,
    "max_wallclock_seconds": 570,
    "wallclock_warmdown_seconds": 45,
}


def env(name: str, default: str) -> str:
    """Read a string environment override.

    :param str name: Environment variable name.
    :param str default: Default value when the variable is unset.
    :return str: Resolved string value.
    """
    return os.environ.get(name, default)


def env_bool(name: str, default: bool) -> str:
    """Read a boolean environment override as a CLI-compatible integer string.

    :param str name: Environment variable name.
    :param bool default: Default value when the variable is unset.
    :return str: ``"1"`` for truthy values, otherwise ``"0"``.
    """
    raw = os.environ.get(name)
    if raw is None:
        return "1" if default else "0"
    return "1" if raw.lower() in {"1", "true", "yes", "on"} else "0"


def env_bool_value(name: str, default: bool) -> bool:
    """Return a boolean value from a conventional environment flag.

    :param str name: Environment variable name.
    :param bool default: Default value when the variable is unset.
    :return bool: Parsed boolean value.
    """
    return env_bool(name, default) == "1"


def run(cmd: list[str]) -> None:
    """Run a subprocess command with shell-style logging.

    :param list[str] cmd: Command and arguments to execute.
    """
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _to_env_default(value: Any) -> str:
    """Convert a typed default into the string format used by root overrides.

    :param Any value: Default value.
    :return str: CLI-compatible string representation.
    """
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ",".join(str(x) for x in value)
    return str(value)


def _rank_env() -> tuple[int, int, int]:
    """Return ``(world_size, rank, local_rank)`` for a torchrun process.

    :return tuple[int, int, int]: Distributed world size, rank, and local rank.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    rank = int(os.environ.get("RANK", "0") or "0")
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)) or "0")
    return world_size, rank, local_rank


def _model_artifacts_ready(model_dir: Path) -> bool:
    """Return whether the model directory has the files needed for training.

    :param Path model_dir: Model directory to inspect.
    :return bool: Whether config and frozen spec files both exist.
    """
    return (model_dir / "config.json").exists() and (model_dir / "spec.pt").exists()


def wait_for_model_artifacts(model_dir: Path, *, timeout_seconds: float) -> None:
    """Wait for rank zero to finish spec creation.

    :param Path model_dir: Shared model directory.
    :param float timeout_seconds: Maximum wait before failing loudly.
    :raises SystemExit: If required artifacts do not appear in time.
    """
    import time

    started = time.time()
    while not _model_artifacts_ready(model_dir):
        if time.time() - started >= timeout_seconds:
            raise SystemExit(f"Timed out waiting for rank-0 model artifacts in {model_dir}")
        time.sleep(2.0)


def maybe_spawn_torchrun(repo_root: Path) -> bool:
    """Spawn torchrun when one process sees multiple CUDA devices.

    :param Path repo_root: Repository root.
    :return bool: ``True`` when this process delegated to torchrun.
    """
    world_size, _rank, _local_rank = _rank_env()
    if world_size > 1 or os.environ.get("LOCAL_RANK") is not None:
        return False
    if os.environ.get("COREAMP_TORCHRUN_CHILD") == "1":
        return False
    if not env_bool_value("COREAMP_AUTO_TORCHRUN", True):
        return False
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    nproc = int(os.environ.get("COREAMP_NPROC_PER_NODE", "0") or "0")
    if nproc <= 0:
        nproc = torch.cuda.device_count()
    if nproc <= 1:
        return False

    child_env = os.environ.copy()
    child_env["COREAMP_TORCHRUN_CHILD"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        str(repo_root / "train_gpt.py"),
    ]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=child_env)
    return True


def main() -> None:
    """Run the root K7 Core/Amplifier training entrypoint."""
    repo_root = Path(__file__).resolve().parent
    if maybe_spawn_torchrun(repo_root):
        return

    model_defaults = ROOT_MODEL_DEFAULTS
    train_defaults = ROOT_TRAINING_DEFAULTS
    world_size, rank, local_rank = _rank_env()
    is_primary = rank == 0

    default_data = repo_root / "data" / "datasets" / "fineweb10B_sp1024"
    model_dir = Path(env("MODEL_DIR", "core_amp_run"))
    data_path = env("DATA_PATH", str(default_data))

    python = sys.executable

    init_cmd = [
        python,
        str(repo_root / "inspect_model.py"),
        "init",
        str(model_dir),
        "--data",
        data_path,
        "--storage-dtype",
        env("STORAGE_DTYPE", "uint16"),
        "--vocab-size",
        env("VOCAB_SIZE", _to_env_default(model_defaults["vocab_size"])),
        "--core-dim",
        env("CORE_DIM", _to_env_default(model_defaults["core_dim"])),
        "--branch-lags",
        env("BRANCH_LAGS", _to_env_default(model_defaults["branch_lags"])),
        "--num-blocks",
        env("NUM_BLOCKS", _to_env_default(model_defaults["num_blocks"])),
        "--fixed-dtype",
        env("FIXED_DTYPE", _to_env_default(model_defaults["fixed_dtype"])),
        "--embedding-init",
        env("EMBEDDING_INIT", _to_env_default(model_defaults["embedding_init"])),
        "--spectral-neighbors",
        env("SPECTRAL_NEIGHBORS", _to_env_default(model_defaults["spectral_neighbors"])),
        "--lag-identity-base",
        env("LAG_IDENTITY_BASE", _to_env_default(model_defaults["lag_identity_base"])),
        "--spec-strategy",
        env("SPEC_STRATEGY", "auto"),
        "--spec-workers",
        env("SPEC_WORKERS", "-1"),
        "--core-layers",
        env("CORE_LAYERS", _to_env_default(model_defaults["core_layers"])),
        "--core-expansion",
        env("CORE_EXPANSION", _to_env_default(model_defaults["core_expansion"])),
        "--residual-core",
        env_bool("RESIDUAL_CORE", bool(model_defaults["residual_core"])),
        "--residual-core-init",
        env("RESIDUAL_CORE_INIT", _to_env_default(model_defaults["residual_core_init"])),
        "--base-bigram-delta",
        env("BASE_BIGRAM_DELTA", _to_env_default(model_defaults["base_bigram_delta"])),
        "--trigram-memory",
        env("TRIGRAM_MEMORY", _to_env_default(model_defaults["trigram_memory"])),
        "--trigram-log-scale-init",
        env(
            "TRIGRAM_LOG_SCALE_INIT",
            _to_env_default(model_defaults["trigram_log_scale_init"]),
        ),
        "--trigram-top-k",
        env("TRIGRAM_TOP_K", _to_env_default(model_defaults["trigram_top_k"])),
        "--trigram-smoothing",
        env("TRIGRAM_SMOOTHING", _to_env_default(model_defaults["trigram_smoothing"])),
        "--trigram-residual-clip",
        env(
            "TRIGRAM_RESIDUAL_CLIP",
            _to_env_default(model_defaults["trigram_residual_clip"]),
        ),
        "--trigram-confidence-count-cap",
        env(
            "TRIGRAM_CONFIDENCE_COUNT_CAP",
            _to_env_default(model_defaults["trigram_confidence_count_cap"]),
        ),
        "--branch-temporal-mode",
        env("BRANCH_TEMPORAL_MODE", _to_env_default(model_defaults["branch_temporal_mode"])),
        "--branch-temporal-lag-scale",
        env(
            "BRANCH_TEMPORAL_LAG_SCALE",
            _to_env_default(model_defaults["branch_temporal_lag_scale"]),
        ),
        "--residual-token-gate-mode",
        env(
            "RESIDUAL_TOKEN_GATE_MODE",
            _to_env_default(model_defaults["residual_token_gate_mode"]),
        ),
        "--branch-router-mode",
        env("BRANCH_ROUTER_MODE", _to_env_default(model_defaults["branch_router_mode"])),
        "--residual-readout-delta-rank",
        env(
            "RESIDUAL_READOUT_DELTA_RANK",
            _to_env_default(model_defaults["residual_readout_delta_rank"]),
        ),
        "--residual-readout-delta-init-std",
        env(
            "RESIDUAL_READOUT_DELTA_INIT_STD",
            _to_env_default(model_defaults["residual_readout_delta_init_std"]),
        ),
        "--scan-backend",
        env("SCAN_BACKEND", _to_env_default(train_defaults["scan_backend"])),
    ]
    readout_rank = os.environ.get("READOUT_RANK")
    if readout_rank is not None:
        init_cmd += ["--readout-rank", readout_rank]
    spec_max_tokens = os.environ.get("SPEC_MAX_TOKENS")
    if spec_max_tokens:
        init_cmd += ["--max-tokens", spec_max_tokens]

    if is_primary:
        if not _model_artifacts_ready(model_dir):
            run(init_cmd)
        elif env_bool("REUSE_MODEL_DIR", False) != "1":
            raise SystemExit(
                f"Refusing to reuse existing model dir without REUSE_MODEL_DIR=1: {model_dir}"
            )
        else:
            print(f"Using existing model dir: {model_dir}", flush=True)
    else:
        wait_for_model_artifacts(
            model_dir,
            timeout_seconds=float(os.environ.get("COREAMP_RANK0_INIT_TIMEOUT_SECONDS", "7200")),
        )

    train_cmd = [
        python,
        str(repo_root / "train_core_amplifier.py"),
        str(model_dir),
        "--data",
        data_path,
        "--storage-dtype",
        env("STORAGE_DTYPE", "uint16"),
        "--seq-len",
        env("TRAIN_SEQ_LEN", env("SEQ_LEN", _to_env_default(train_defaults["seq_len"]))),
        "--batch-size",
        env("BATCH_SIZE", _to_env_default(train_defaults["batch_size"])),
        "--num-steps",
        env("NUM_STEPS", env("ITERATIONS", _to_env_default(train_defaults["num_steps"]))),
        "--learning-rate",
        env("LEARNING_RATE", env("LR", _to_env_default(train_defaults["learning_rate"]))),
        "--lr-schedule",
        env("LR_SCHEDULE", _to_env_default(train_defaults["lr_schedule"])),
        "--min-lr",
        env("MIN_LR", _to_env_default(train_defaults["min_lr"])),
        "--warmup-steps",
        env("WARMUP_STEPS", _to_env_default(train_defaults["warmup_steps"])),
        "--lr-hold-steps",
        env("LR_HOLD_STEPS", _to_env_default(train_defaults["lr_hold_steps"])),
        "--weight-decay",
        env("WEIGHT_DECAY", _to_env_default(train_defaults["weight_decay"])),
        "--grad-clip",
        env("GRAD_CLIP", _to_env_default(train_defaults["grad_clip"])),
        "--hard-loss-gamma",
        env("HARD_LOSS_GAMMA", _to_env_default(train_defaults["hard_loss_gamma"])),
        "--hard-loss-cap",
        env("HARD_LOSS_CAP", _to_env_default(train_defaults["hard_loss_cap"])),
        "--carry-chunks",
        env("CARRY_CHUNKS", _to_env_default(train_defaults["carry_chunks"])),
        "--bptt-chunks",
        env("BPTT_CHUNKS", _to_env_default(train_defaults["bptt_chunks"])),
        "--scan-backend",
        env("SCAN_BACKEND", _to_env_default(train_defaults["scan_backend"])),
        "--core-layers",
        env("CORE_LAYERS", _to_env_default(model_defaults["core_layers"])),
        "--core-expansion",
        env("CORE_EXPANSION", _to_env_default(model_defaults["core_expansion"])),
        "--residual-core",
        env_bool("RESIDUAL_CORE", bool(model_defaults["residual_core"])),
        "--residual-core-init",
        env("RESIDUAL_CORE_INIT", _to_env_default(model_defaults["residual_core_init"])),
        "--base-bigram-delta",
        env("BASE_BIGRAM_DELTA", _to_env_default(model_defaults["base_bigram_delta"])),
        "--trigram-memory",
        env("TRIGRAM_MEMORY", _to_env_default(model_defaults["trigram_memory"])),
        "--trigram-log-scale-init",
        env(
            "TRIGRAM_LOG_SCALE_INIT",
            _to_env_default(model_defaults["trigram_log_scale_init"]),
        ),
        "--val-every",
        env("VAL_EVERY", _to_env_default(ROOT_RUNTIME_DEFAULTS["val_every"])),
        "--val-steps",
        env("VAL_STEPS", _to_env_default(ROOT_RUNTIME_DEFAULTS["val_steps"])),
        "--log-every",
        env("LOG_EVERY", _to_env_default(ROOT_RUNTIME_DEFAULTS["log_every"])),
        "--log-state-every",
        env("LOG_STATE_EVERY", _to_env_default(train_defaults["log_state_every"])),
        "--save-every",
        env("SAVE_EVERY", _to_env_default(ROOT_RUNTIME_DEFAULTS["save_every"])),
        "--max-wallclock-seconds",
        env(
            "MAX_WALLCLOCK_SECONDS",
            _to_env_default(ROOT_RUNTIME_DEFAULTS["max_wallclock_seconds"]),
        ),
        "--wallclock-warmdown-seconds",
        env(
            "WALLCLOCK_WARMDOWN_SECONDS",
            _to_env_default(ROOT_RUNTIME_DEFAULTS["wallclock_warmdown_seconds"]),
        ),
    ]
    if env_bool("FULL_VAL_FINAL", bool(train_defaults.get("full_val_final", False))) == "1":
        train_cmd.append("--full-val-final")
    data_max_tokens = os.environ.get("DATA_MAX_TOKENS")
    if data_max_tokens:
        train_cmd += ["--data-max-tokens", data_max_tokens]
    if env_bool("NO_MMAP", False) == "1":
        train_cmd.append("--no-mmap")
    if env_bool("TOKENS_ON_DEVICE", False) == "1":
        train_cmd.append("--tokens-on-device")
    if env_bool("COMPILE", False) == "1":
        train_cmd += [
            "--compile",
            "--compile-after",
            env("COMPILE_AFTER", "200"),
            "--compile-mode",
            env("COMPILE_MODE", "reduce-overhead"),
        ]
        if env_bool("COMPILE_BASE_PATH", True) == "1":
            train_cmd.append("--compile-base-path")
    force_device = os.environ.get("FORCE_DEVICE")
    if not force_device and world_size > 1:
        force_device = f"cuda:{local_rank}"
    if force_device:
        train_cmd += ["--force-device", force_device]

    run(train_cmd)


if __name__ == "__main__":
    main()
