#!/usr/bin/env python3
"""Run one Core/Amplifier closeout trial under phasesweep.

This is a thin adapter between phasesweep's trial-local result contract and the
existing Core/Amplifier trainer/preflight code. It does not own experiment
policy; it translates typed overrides into the maintained sweep runner and
then writes a compact ``result.json`` for phasesweep gates/promotions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core_amplifier_lm.experiment import (  # noqa: E402
    ARTIFACT_LIMIT_BYTES,
    artifact_estimate_bytes,
    artifact_headroom_bytes,
    artifact_status,
    estimate_repo_code_bytes,
    read_json,
    spec_size_bytes,
)
from tools.analyze_5090_geometry_frontier import parse_geometry  # noqa: E402


ARTIFACT_OK_STATUSES = {"LEFT_ON_TABLE", "UNDER_LIMIT", "EXACT_LIMIT"}
DEFAULT_BRANCH_LAGS = "1,2,3,4,6,8,12,16,24,32,48,64"
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "datasets" / "fineweb10B_sp1024"
DEFAULT_SPEC_CACHE_ROOT = Path.home() / ".cache" / "experiments" / "param-golf-coreamp"
DEFAULT_TRIGRAM_TABLE_CACHE_ROOT = DEFAULT_SPEC_CACHE_ROOT / "trigram_memory_tables"


def _bool_arg(raw: object) -> bool:
    """Parse a phasesweep-friendly boolean scalar.

    :param object raw: Raw scalar supplied by argparse/phasesweep.
    :return bool: Parsed boolean.
    :raises argparse.ArgumentTypeError: If the value is not boolean-like.
    """
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {raw!r}")


def _optional_int(raw: object) -> int | None:
    """Parse an optional integer.

    :param object raw: Raw value.
    :return int | None: Parsed integer or ``None``.
    """
    if raw in (None, ""):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _optional_float(raw: object) -> float | None:
    """Parse an optional float.

    :param object raw: Raw value.
    :return float | None: Parsed float or ``None``.
    """
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _json_default(obj: Any) -> Any:
    """Serialize paths for JSON output.

    :param Any obj: Object to serialize.
    :return Any: JSON-compatible representation.
    """
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse adapter arguments.

    :param list[str] | None argv: Optional argv for tests.
    :return argparse.Namespace: Parsed arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("existing", "train", "preflight"), required=True)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--trial-dir", type=Path, default=None)
    ap.add_argument("--result-json", default="result.json")
    ap.add_argument("--label", default="blocks0_d128_l5_i512")
    ap.add_argument("--run-version", required=True)
    ap.add_argument("--seed", default="1337")
    ap.add_argument("--train-label", default=None)
    ap.add_argument("--existing-run-dir", type=Path, default=None)
    ap.add_argument("--model-root", type=Path, default=None)
    ap.add_argument("--shared-spec-dir", type=Path, default=None)
    ap.add_argument("--coreamp-spec-cache-root", type=Path, default=DEFAULT_SPEC_CACHE_ROOT)
    ap.add_argument(
        "--trigram-table-cache-root",
        type=Path,
        default=DEFAULT_TRIGRAM_TABLE_CACHE_ROOT,
    )
    ap.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    ap.add_argument("--storage-dtype", default="uint16")
    ap.add_argument("--core-dim", type=int, default=None)
    ap.add_argument("--core-layers", type=int, default=None)
    ap.add_argument("--core-inner-dim", type=int, default=None)
    ap.add_argument("--core-expansion", type=float, default=None)
    ap.add_argument("--branch-lags", default=DEFAULT_BRANCH_LAGS)
    ap.add_argument("--num-blocks", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--bptt-chunks", type=int, default=2)
    ap.add_argument("--carry-chunks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--hold-steps", type=int, default=7000)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--learning-rate", type=float, default=0.0035)
    ap.add_argument("--min-lr", type=float, default=0.0003)
    ap.add_argument("--target-effective-step-tokens", type=int, default=131072)
    ap.add_argument("--trigram-top-k", type=int, default=7)
    ap.add_argument("--trigram-residual-clip", type=float, default=8.0)
    ap.add_argument("--trigram-confidence-count-cap", type=int, default=4096)
    ap.add_argument("--trigram-chunk-size", type=int, default=50_000_000)
    ap.add_argument("--trigram-count-workers", type=int, default=4)
    ap.add_argument("--preflight-trainable-payload-bytes", type=int, default=1_267_367)
    ap.add_argument("--artifact-limit-bytes", type=int, default=ARTIFACT_LIMIT_BYTES)
    ap.add_argument("--artifact-warn-max-bytes", type=int, default=15_800_000)
    ap.add_argument("--spec-max-tokens", type=int, default=None)
    ap.add_argument("--trigram-max-tokens", type=int, default=None)
    ap.add_argument("--data-max-tokens", type=int, default=None)
    ap.add_argument("--count-workers", type=int, default=None)
    ap.add_argument("--scan-backend", default="auto")
    ap.add_argument("--required-scan-backend", default="assoc_accel")
    ap.add_argument("--full-val-final", type=_bool_arg, default=True)
    ap.add_argument("--wandb", type=_bool_arg, default=True)
    ap.add_argument("--wandb-project", default="pg-core-amp")
    ap.add_argument("--wandb-watch", choices=("off", "gradients", "all"), default="gradients")
    ap.add_argument("--wandb-watch-log-freq", type=int, default=25)
    ap.add_argument("--compile", type=_bool_arg, default=False)
    ap.add_argument("--gradient-checkpointing", type=_bool_arg, default=False)
    ap.add_argument("--mmap", type=_bool_arg, default=True)
    ap.add_argument("--autocast", type=_bool_arg, default=True)
    ap.add_argument("--tokens-on-device", type=_bool_arg, default=False)
    ap.add_argument("--skip-done", type=_bool_arg, default=True)
    ap.add_argument("--rebuild-shared", type=_bool_arg, default=False)
    ap.add_argument("--allow-missing-existing", type=_bool_arg, default=False)
    return ap.parse_args(argv)


def slugify(raw: str) -> str:
    """Return the launcher-compatible slug for names.

    :param str raw: Raw name.
    :return str: Slugified name.
    """
    return str(raw).replace(".", "p").replace(",", "m").replace(" ", "_")


def resolved_geometry(args: argparse.Namespace) -> tuple[int, int, int, float]:
    """Return resolved geometry dimensions.

    :param argparse.Namespace args: Parsed args.
    :return tuple[int, int, int, float]: ``(core_dim, layers, inner_dim, expansion)``.
    """
    parsed = parse_geometry(str(args.label))
    core_dim = int(args.core_dim or parsed.core_dim)
    layers = int(args.core_layers or parsed.layers)
    inner = int(args.core_inner_dim or parsed.inner_dim)
    expansion = float(args.core_expansion if args.core_expansion is not None else inner / core_dim)
    resolved_inner = int(core_dim * expansion)
    if resolved_inner != inner:
        raise SystemExit(
            f"core_dim={core_dim} and core_expansion={expansion} resolve to "
            f"inner={resolved_inner}, expected {inner}"
        )
    return core_dim, layers, inner, expansion


def shared_spec_dir(args: argparse.Namespace) -> Path:
    """Return the shared frozen-spec directory for this trial contract.

    :param argparse.Namespace args: Parsed args.
    :return Path: Shared spec path.
    """
    if args.shared_spec_dir is not None:
        return args.shared_spec_dir.expanduser().resolve()
    token_scope = "full"
    if args.spec_max_tokens is not None or args.trigram_max_tokens is not None:
        token_scope = (
            f"spec{args.spec_max_tokens or 'full'}_trigram{args.trigram_max_tokens or 'full'}"
        )
    label = slugify(
        f"{args.label}_branches_{args.branch_lags}_blocks{args.num_blocks}_"
        f"frozen_trigramk{args.trigram_top_k}_clip{args.trigram_residual_clip}_"
        f"cap{args.trigram_confidence_count_cap}_{token_scope}"
    )
    return args.coreamp_spec_cache_root.expanduser().resolve() / "shared_specs" / label


def model_root(args: argparse.Namespace) -> Path:
    """Return the concrete model root for a training trial.

    :param argparse.Namespace args: Parsed args.
    :return Path: Model root.
    """
    if args.model_root is not None:
        return args.model_root.expanduser().resolve()
    return (
        args.repo_root.expanduser().resolve()
        / "experiments"
        / "5090_architecture"
        / f"{args.label}_trigram_seed{args.seed}_{args.run_version}"
    )


def train_label(args: argparse.Namespace) -> str:
    """Return the run train-label.

    :param argparse.Namespace args: Parsed args.
    :return str: Train label.
    """
    if args.train_label:
        return str(args.train_label)
    if args.steps == 4096 and args.target_effective_step_tokens == 131072:
        return "512m"
    if args.steps == 8192 and args.target_effective_step_tokens == 131072:
        return "1b"
    return f"{args.steps}steps"


def run_name(args: argparse.Namespace) -> str:
    """Return the concrete run directory name.

    :param argparse.Namespace args: Parsed args.
    :return str: Run directory name.
    """
    label = train_label(args)
    if f"k{args.trigram_top_k}" not in label:
        label = f"{label}_k{args.trigram_top_k}"
    return slugify(f"{args.label}_trigram_{label}")


def trial_dir(args: argparse.Namespace) -> Path:
    """Return the phasesweep trial directory.

    :param argparse.Namespace args: Parsed args.
    :return Path: Trial directory.
    :raises SystemExit: If no trial directory is known.
    """
    if args.trial_dir is not None:
        return args.trial_dir.expanduser().resolve()
    raw = os.environ.get("PHASESWEEP_TRIAL_DIR")
    if raw:
        return Path(raw).expanduser().resolve()
    raise SystemExit("--trial-dir is required outside phasesweep")


def result_path(args: argparse.Namespace) -> Path:
    """Return the trial result path.

    :param argparse.Namespace args: Parsed args.
    :return Path: Result JSON path.
    """
    name = str(args.result_json)
    out = Path(name)
    if out.is_absolute():
        return out
    return trial_dir(args) / out


def _append_optional(cmd: list[str], flag: str, value: object | None) -> None:
    """Append a flag/value pair when value is not ``None``.

    :param list[str] cmd: Command under construction.
    :param str flag: CLI flag.
    :param object | None value: Optional value.
    """
    if value is not None:
        cmd.extend([flag, str(value)])


def _append_bool(cmd: list[str], name: str, value: bool) -> None:
    """Append a BooleanOptionalAction flag.

    :param list[str] cmd: Command under construction.
    :param str name: Positive flag name without leading ``--``.
    :param bool value: Flag value.
    """
    cmd.append(f"--{name}" if value else f"--no-{name}")


def run_command(cmd: list[str], *, cwd: Path) -> None:
    """Run a subprocess and fail loudly.

    :param list[str] cmd: Command argv.
    :param Path cwd: Working directory.
    """
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def inspect_init_cmd(args: argparse.Namespace, out_dir: Path) -> list[str]:
    """Build the shared-spec init command.

    :param argparse.Namespace args: Parsed args.
    :param Path out_dir: Shared spec directory.
    :return list[str]: Command argv.
    """
    core_dim, _layers, _inner, expansion = resolved_geometry(args)
    count_workers = int(args.count_workers or args.trigram_count_workers)
    cmd = [
        sys.executable,
        str(args.repo_root / "inspect_model.py"),
        "init",
        str(out_dir),
        "--data",
        str(args.data_path),
        "--storage-dtype",
        str(args.storage_dtype),
        "--vocab-size",
        "1024",
        "--core-dim",
        str(core_dim),
        "--branch-lags",
        str(args.branch_lags),
        "--num-blocks",
        str(args.num_blocks),
        "--fixed-dtype",
        "bfloat16",
        "--embedding-init",
        "spectral",
        "--spectral-neighbors",
        "64",
        "--lag-identity-base",
        "0.15",
        "--spec-strategy",
        "auto",
        "--spec-workers",
        "-1",
        "--core-layers",
        str(args.core_layers or parse_geometry(str(args.label)).layers),
        "--core-expansion",
        str(expansion),
        "--residual-core",
        "1",
        "--residual-core-init",
        "-3.0",
        "--branch-temporal-mode",
        "current",
        "--branch-temporal-lag-scale",
        "1.0",
        "--residual-token-gate-mode",
        "none",
        "--branch-router-mode",
        "none",
        "--base-bigram-delta",
        "none",
        "--trigram-memory",
        "frozen",
        "--trigram-log-scale-init",
        "0.0",
        "--trigram-top-k",
        str(args.trigram_top_k),
        "--trigram-smoothing",
        "0.25",
        "--trigram-residual-clip",
        str(args.trigram_residual_clip),
        "--trigram-confidence-count-cap",
        str(args.trigram_confidence_count_cap),
        "--trigram-chunk-size",
        str(args.trigram_chunk_size),
        "--trigram-count-workers",
        str(count_workers),
        "--trigram-table-cache-root",
        str(args.trigram_table_cache_root),
        "--residual-readout-delta-rank",
        "0",
        "--residual-readout-delta-init-std",
        "0.02",
        "--scan-backend",
        str(args.scan_backend),
        "--suppress-config-summary",
    ]
    _append_optional(cmd, "--max-tokens", args.spec_max_tokens)
    _append_optional(cmd, "--trigram-max-tokens", args.trigram_max_tokens)
    return cmd


def ensure_shared_spec(args: argparse.Namespace) -> Path:
    """Ensure the requested shared spec exists.

    :param argparse.Namespace args: Parsed args.
    :return Path: Shared spec directory.
    """
    out_dir = shared_spec_dir(args)
    if args.rebuild_shared and out_dir.exists():
        shutil.rmtree(out_dir)
    if (out_dir / "config.json").exists() and (out_dir / "spec.pt").exists():
        return out_dir
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    run_command(inspect_init_cmd(args, out_dir), cwd=args.repo_root)
    return out_dir


def run_spec_line(args: argparse.Namespace) -> str:
    """Return the single run-spec line consumed by ``run_core_amp_sweep.py``.

    :param argparse.Namespace args: Parsed args.
    :return str: Run-spec row.
    """
    _core_dim, layers, _inner, expansion = resolved_geometry(args)
    fields = [
        run_name(args),
        layers,
        expansion,
        args.carry_chunks,
        args.bptt_chunks,
        1,
        -3.0,
        args.learning_rate,
        args.warmup_steps,
        args.hold_steps,
        args.min_lr,
        args.steps,
        args.batch_size,
        args.seq_len,
    ]
    return " ".join(str(x) for x in fields)


def sweep_cmd(args: argparse.Namespace, shared_dir: Path) -> list[str]:
    """Build the maintained controller sweep command.

    :param argparse.Namespace args: Parsed args.
    :param Path shared_dir: Prepared shared spec.
    :return list[str]: Command argv.
    """
    core_dim, layers, _inner, expansion = resolved_geometry(args)
    cmd = [
        sys.executable,
        str(args.repo_root / "tools" / "run_core_amp_sweep.py"),
        "controller",
        "--preset",
        "controller_default",
        "--seed",
        str(args.seed),
        "--data-path",
        str(args.data_path),
        "--storage-dtype",
        str(args.storage_dtype),
        "--target-effective-step-tokens",
        str(args.target_effective_step_tokens),
        "--shared-spec-dir",
        str(shared_dir),
        "--model-root",
        str(model_root(args)),
        "--lr-schedule",
        "cosine",
        "--weight-decay",
        "0.001",
        "--grad-clip",
        "1.0",
        "--hard-loss-gamma",
        "0.5",
        "--hard-loss-cap",
        "5.0",
        "--val-every",
        "1024" if args.full_val_final else "512",
        "--val-steps",
        "8",
        "--log-every",
        "512" if args.full_val_final else "256",
        "--log-state-every",
        "4096" if args.full_val_final else "2048",
        "--save-every",
        "4096" if args.full_val_final else "2048",
        "--core-dim",
        str(core_dim),
        "--core-layers",
        str(layers),
        "--core-expansion",
        str(expansion),
        "--residual-core",
        "1",
        "--residual-core-init",
        "-3.0",
        "--num-blocks",
        str(args.num_blocks),
        "--branch-lags",
        str(args.branch_lags),
        "--base-bigram-delta",
        "none",
        "--trigram-memory",
        "frozen",
        "--trigram-log-scale-init",
        "0.0",
        "--trigram-top-k",
        str(args.trigram_top_k),
        "--trigram-smoothing",
        "0.25",
        "--trigram-residual-clip",
        str(args.trigram_residual_clip),
        "--trigram-confidence-count-cap",
        str(args.trigram_confidence_count_cap),
        "--trigram-chunk-size",
        str(args.trigram_chunk_size),
        "--trigram-count-workers",
        str(args.count_workers or args.trigram_count_workers),
        "--trigram-table-cache-root",
        str(args.trigram_table_cache_root),
        "--residual-readout-delta-rank",
        "0",
        "--residual-readout-delta-init-std",
        "0.02",
        "--scan-backend",
        str(args.scan_backend),
        "--wandb-project",
        str(args.wandb_project),
        "--wandb-watch",
        str(args.wandb_watch),
        "--wandb-watch-log-freq",
        str(args.wandb_watch_log_freq),
        "--wandb-group",
        f"{args.label}_trigram{train_label(args)}_{args.run_version}",
        "--wandb-tags",
        "core_amp,5090,architecture,trigram_memory,aligned_geometry,phasesweep,lr0035",
        "--core-amp-phase",
        "5090_trigram_aligned_geometry_phasesweep",
        "--run-spec",
        run_spec_line(args),
        "--no-rebuild-shared",
    ]
    _append_optional(cmd, "--data-max-tokens", args.data_max_tokens)
    _append_optional(cmd, "--spec-max-tokens", args.spec_max_tokens)
    _append_bool(cmd, "compile", args.compile)
    _append_bool(cmd, "gradient-checkpointing", args.gradient_checkpointing)
    _append_bool(cmd, "full-val-final", args.full_val_final)
    _append_bool(cmd, "mmap", args.mmap)
    _append_bool(cmd, "autocast", args.autocast)
    _append_bool(cmd, "tokens-on-device", args.tokens_on_device)
    _append_bool(cmd, "skip-done", args.skip_done)
    _append_bool(cmd, "wandb", args.wandb)
    return cmd


def _get_nested(payload: dict[str, Any], dotted: str) -> Any:
    """Read a dotted key from a nested dict.

    :param dict[str, Any] payload: Source payload.
    :param str dotted: Dotted key.
    :return Any: Value or ``None``.
    """
    cur: Any = payload
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _values_match(actual: Any, expected: Any) -> bool:
    """Return whether a resolved contract value matches.

    :param Any actual: Actual value.
    :param Any expected: Expected value.
    :return bool: Match result.
    """
    if isinstance(expected, bool):
        return _bool_arg(actual) is expected if isinstance(actual, (bool, str, int)) else False
    if isinstance(expected, int) and not isinstance(expected, bool):
        parsed = _optional_int(actual)
        return parsed == expected
    if isinstance(expected, float):
        parsed = _optional_float(actual)
        return parsed is not None and abs(parsed - expected) <= 1e-9
    if isinstance(expected, list):
        if isinstance(actual, str):
            actual_list = [int(x) for x in actual.split(",") if x]
        else:
            actual_list = actual
        return list(actual_list or []) == expected
    return str(actual) == str(expected)


def expected_contract(args: argparse.Namespace) -> dict[str, Any]:
    """Return the expected resolved-config contract for this run.

    :param argparse.Namespace args: Parsed args.
    :return dict[str, Any]: Dotted-key contract.
    """
    core_dim, layers, _inner, expansion = resolved_geometry(args)
    return {
        "seed": int(args.seed),
        "model.core_dim": core_dim,
        "model.core_layers": layers,
        "model.core_expansion": expansion,
        "model.num_blocks": int(args.num_blocks),
        "model.branch_lags": [int(x) for x in str(args.branch_lags).split(",") if x],
        "model.trigram_memory": "frozen",
        "model.trigram_top_k": int(args.trigram_top_k),
        "model.trigram_residual_clip": float(args.trigram_residual_clip),
        "model.trigram_confidence_count_cap": int(args.trigram_confidence_count_cap),
        "model.residual_readout_delta_rank": 0,
        "training.seq_len": int(args.seq_len),
        "training.batch_size": int(args.batch_size),
        "training.bptt_chunks": int(args.bptt_chunks),
        "training.num_steps": int(args.steps),
        "training.lr_hold_steps": int(args.hold_steps),
        "training.effective_step_tokens": int(args.target_effective_step_tokens),
        "training.full_val_final": bool(args.full_val_final),
        "runtime.scan_backend_requested": str(args.scan_backend),
    }


def contract_errors(args: argparse.Namespace, resolved: dict[str, Any]) -> list[str]:
    """Return resolved-config contract errors.

    :param argparse.Namespace args: Parsed args.
    :param dict[str, Any] resolved: Parsed resolved config.
    :return list[str]: Human-readable errors.
    """
    errors: list[str] = []
    for key, expected in expected_contract(args).items():
        actual = _get_nested(resolved, key)
        if not _values_match(actual, expected):
            errors.append(f"{key}: actual={actual!r} expected={expected!r}")
    return errors


def evidence_errors(
    args: argparse.Namespace,
    results: dict[str, Any],
    resolved: dict[str, Any],
    *,
    require_completed: bool,
) -> list[str]:
    """Return evidence-grade validation errors for a trained run.

    :param argparse.Namespace args: Parsed args.
    :param dict[str, Any] results: Parsed run results.
    :param dict[str, Any] resolved: Parsed resolved config.
    :param bool require_completed: Whether planned-step completion is required.
    :return list[str]: Human-readable errors.
    """
    errors: list[str] = []
    if require_completed and not bool(results.get("completed")):
        errors.append(f"completed={results.get('completed')!r}")
    final_step = _optional_int(results.get("final_step"))
    if require_completed and final_step != int(args.steps):
        errors.append(f"final_step={final_step!r} expected={args.steps}")
    if not bool(results.get("exact_val_bpb")):
        errors.append("exact_val_bpb is not true")
    validation_source = str(
        results.get("validation_source")
        or _get_nested(resolved, "data.validation_source")
        or _get_nested(resolved, "runtime.validation_source")
        or ""
    ).strip()
    if validation_source != "explicit_val_shard":
        errors.append(f"validation_source={validation_source!r}")
    scan_backend = str(
        results.get("scan_backend") or _get_nested(resolved, "runtime.scan_backend_active") or ""
    ).strip()
    if args.required_scan_backend and scan_backend != str(args.required_scan_backend):
        errors.append(f"scan_backend={scan_backend!r} expected={args.required_scan_backend!r}")
    artifact_bytes = _optional_int(results.get("artifact_estimate_bytes"))
    status = str(results.get("artifact_status", "")).strip()
    if status not in ARTIFACT_OK_STATUSES:
        errors.append(f"artifact_status={status!r}")
    if (
        artifact_bytes is None
        or artifact_bytes <= 0
        or artifact_bytes > int(args.artifact_limit_bytes)
    ):
        errors.append(
            f"artifact_estimate_bytes={artifact_bytes!r} limit={args.artifact_limit_bytes}"
        )
    if args.full_val_final:
        if not bool(results.get("last_eval_full_coverage")):
            errors.append("last_eval_full_coverage is not true")
        tokens = _optional_int(results.get("last_eval_tokens"))
        denom = _optional_int(results.get("last_eval_coverage_denominator_tokens"))
        positive = _optional_int(results.get("exact_bpb_positive_target_count"))
        zero = _optional_int(results.get("exact_bpb_zero_byte_target_count"))
        if tokens is None or denom is None or tokens != denom:
            errors.append(f"full-val token coverage mismatch: tokens={tokens} denom={denom}")
        if positive is None or zero is None or denom is None or positive + zero != denom:
            errors.append(
                f"exact-BPB target counts mismatch: positive={positive} zero={zero} denom={denom}"
            )
    return errors


def find_existing_run_dir(args: argparse.Namespace) -> Path | None:
    """Find a run directory for ``--mode existing``.

    :param argparse.Namespace args: Parsed args.
    :return Path | None: Run directory if found.
    """
    if args.existing_run_dir is not None:
        return args.existing_run_dir.expanduser().resolve()
    root = model_root(args)
    if not root.exists():
        return None
    exact = root / run_name(args)
    if (exact / "run_results.json").exists():
        return exact
    candidates = sorted(root.glob("*/run_results.json"))
    if len(candidates) == 1:
        return candidates[0].parent
    matching = [p.parent for p in candidates if train_label(args) in p.parent.name]
    if len(matching) == 1:
        return matching[0]
    return None


def run_result_payload(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    """Build a phasesweep result payload from a trained run directory.

    :param argparse.Namespace args: Parsed args.
    :param Path run_dir: Run directory.
    :return dict[str, Any]: Trial-local result payload.
    """
    results = read_json(run_dir / "run_results.json")
    resolved = read_json(run_dir / "resolved_config.json")
    if not results:
        raise SystemExit(f"missing or invalid run_results.json under {run_dir}")
    if not resolved:
        raise SystemExit(f"missing or invalid resolved_config.json under {run_dir}")
    contract = contract_errors(args, resolved)
    evidence = evidence_errors(args, results, resolved, require_completed=True)
    if contract or evidence:
        raise SystemExit(
            "run evidence is not phasesweep-grade:\n  - " + "\n  - ".join([*contract, *evidence])
        )
    bpb = _optional_float(results.get("last_val_bpb"))
    if bpb is None:
        raise SystemExit(f"last_val_bpb is missing or invalid in {run_dir / 'run_results.json'}")
    artifact_bytes = int(results["artifact_estimate_bytes"])
    scan_backend = str(
        results.get("scan_backend") or _get_nested(resolved, "runtime.scan_backend_active") or ""
    )
    payload = {
        "mode": args.mode,
        "metric": float(bpb),
        "bpb": float(bpb),
        "completed": bool(results.get("completed")),
        "completion_reason": results.get("completion_reason"),
        "final_step": int(results.get("final_step")),
        "exact_val_bpb": bool(results.get("exact_val_bpb")),
        "last_eval_full_coverage": bool(results.get("last_eval_full_coverage")),
        "last_eval_tokens": int(results.get("last_eval_tokens")),
        "last_eval_coverage_denominator_tokens": int(
            results.get("last_eval_coverage_denominator_tokens")
        ),
        "validation_source": str(results.get("validation_source") or "explicit_val_shard"),
        "scan_backend": scan_backend,
        "artifact_estimate_bytes": artifact_bytes,
        "artifact_headroom_bytes": int(results.get("artifact_headroom_bytes")),
        "artifact_status": str(results.get("artifact_status")),
        "artifact_under_limit": artifact_bytes <= int(args.artifact_limit_bytes),
        "artifact_below_warn_max": artifact_bytes <= int(args.artifact_warn_max_bytes),
        "trainable_int8_zlib_bytes": _optional_int(results.get("trainable_int8_zlib_bytes")),
        "steady_state_tokens_per_sec": _optional_float(results.get("steady_state_tokens_per_sec")),
        "elapsed_sec": _optional_float(results.get("elapsed_sec")),
        "run_dir": str(run_dir),
        "run_results_path": str(run_dir / "run_results.json"),
        "resolved_config_path": str(run_dir / "resolved_config.json"),
        "shared_spec_dir": str(shared_spec_dir(args)),
        "contract_errors": contract,
        "evidence_errors": evidence,
    }
    return payload


def preflight_payload(args: argparse.Namespace, shared_dir: Path) -> dict[str, Any]:
    """Build an artifact-preflight result payload.

    :param argparse.Namespace args: Parsed args.
    :param Path shared_dir: Prepared shared spec.
    :return dict[str, Any]: Trial-local preflight payload.
    """
    spec_path = shared_dir / "spec.pt"
    if not spec_path.exists():
        raise SystemExit(f"spec.pt not found under {shared_dir}")
    spec_bytes, gzip_spec_bytes = spec_size_bytes(spec_path)
    code_bytes = estimate_repo_code_bytes(args.repo_root)
    estimate = artifact_estimate_bytes(
        repo_root=args.repo_root,
        spec_path=spec_path,
        trainable_payload_bytes=int(args.preflight_trainable_payload_bytes),
        repo_code_bytes=code_bytes,
    )
    if estimate is None:
        raise SystemExit(f"could not estimate artifact bytes for {shared_dir}")
    headroom = artifact_headroom_bytes(estimate)
    status = artifact_status(estimate)
    ratio = float(estimate) / float(args.artifact_limit_bytes)
    return {
        "mode": "preflight",
        "metric": ratio,
        "artifact_ratio": ratio,
        "completed": True,
        "preflight_only": True,
        "label": args.label,
        "run_version": args.run_version,
        "trigram_top_k": int(args.trigram_top_k),
        "shared_spec_dir": str(shared_dir),
        "spec_bytes": int(spec_bytes),
        "gzip_spec_bytes": int(gzip_spec_bytes),
        "repo_code_bytes": int(code_bytes),
        "preflight_trainable_payload_bytes": int(args.preflight_trainable_payload_bytes),
        "artifact_estimate_bytes": int(estimate),
        "artifact_headroom_bytes": int(headroom),
        "artifact_status": status,
        "artifact_under_limit": int(estimate) <= int(args.artifact_limit_bytes),
        "artifact_below_warn_max": int(estimate) <= int(args.artifact_warn_max_bytes),
    }


def write_trial_result(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Write the phasesweep trial result.

    :param argparse.Namespace args: Parsed args.
    :param dict[str, Any] payload: Result payload.
    """
    out = result_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    print(f"result_json={out}", flush=True)


def run_existing(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate an existing run.

    :param argparse.Namespace args: Parsed args.
    :return dict[str, Any]: Result payload.
    """
    run_dir = find_existing_run_dir(args)
    if run_dir is None:
        if args.allow_missing_existing:
            return {
                "mode": "existing",
                "metric": 999.0,
                "completed": False,
                "missing_existing": True,
            }
        raise SystemExit(
            f"could not find existing run for label={args.label} seed={args.seed} "
            f"run_version={args.run_version}"
        )
    return run_result_payload(args, run_dir)


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Run one training trial and return its validated result.

    :param argparse.Namespace args: Parsed args.
    :return dict[str, Any]: Result payload.
    """
    shared_dir = ensure_shared_spec(args)
    run_command(sweep_cmd(args, shared_dir), cwd=args.repo_root)
    run_dir = model_root(args) / run_name(args)
    return run_result_payload(args, run_dir)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    args.repo_root = args.repo_root.expanduser().resolve()
    args.data_path = args.data_path.expanduser().resolve()
    if args.count_workers is not None:
        args.trigram_count_workers = int(args.count_workers)
    if args.mode == "existing":
        payload = run_existing(args)
    elif args.mode == "preflight":
        payload = preflight_payload(args, ensure_shared_spec(args))
    else:
        payload = run_train(args)
    write_trial_result(args, payload)


if __name__ == "__main__":
    main()
