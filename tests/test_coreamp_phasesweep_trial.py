"""Tests for the phasesweep Core/Amplifier trial adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.run_coreamp_phasesweep_trial import main, shared_spec_dir


def _write_json(path: Path, payload: dict) -> None:
    """Write a JSON fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolved_config(**overrides: object) -> dict:
    """Return a resolved config matching the K7 closeout contract."""
    payload = {
        "seed": 1337,
        "data": {"validation_source": "explicit_val_shard"},
        "model": {
            "core_dim": 128,
            "core_layers": 5,
            "core_expansion": 4.0,
            "num_blocks": 0,
            "branch_lags": [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64],
            "trigram_memory": "frozen",
            "trigram_top_k": 7,
            "trigram_residual_clip": 8.0,
            "trigram_confidence_count_cap": 4096,
            "residual_readout_delta_rank": 0,
        },
        "runtime": {
            "scan_backend_requested": "auto",
            "scan_backend_active": "assoc_accel",
        },
        "training": {
            "seq_len": 2048,
            "batch_size": 32,
            "bptt_chunks": 2,
            "num_steps": 8192,
            "lr_hold_steps": 7000,
            "effective_step_tokens": 131072,
            "full_val_final": True,
        },
    }
    payload.update(overrides)
    return payload


def _run_results(**overrides: object) -> dict:
    """Return evidence-grade run results."""
    payload = {
        "completed": True,
        "final_step": 8192,
        "last_val_bpb": 1.95,
        "exact_val_bpb": True,
        "last_eval_full_coverage": True,
        "last_eval_tokens": 62_021_845,
        "last_eval_coverage_denominator_tokens": 62_021_845,
        "exact_bpb_positive_target_count": 61_971_846,
        "exact_bpb_zero_byte_target_count": 49_999,
        "validation_source": "explicit_val_shard",
        "artifact_estimate_bytes": 14_900_000,
        "artifact_headroom_bytes": 1_100_000,
        "artifact_status": "LEFT_ON_TABLE",
        "trainable_int8_zlib_bytes": 1_267_367,
        "steady_state_tokens_per_sec": 1_176_000.0,
        "elapsed_sec": 900.0,
    }
    payload.update(overrides)
    return payload


def test_existing_mode_writes_phasesweep_result(tmp_path: Path) -> None:
    """Existing-run mode should normalize evidence into result.json."""
    run_dir = tmp_path / "run"
    _write_json(run_dir / "resolved_config.json", _resolved_config())
    _write_json(run_dir / "run_results.json", _run_results())

    trial_dir = tmp_path / "trial"
    main(
        [
            "--mode",
            "existing",
            "--trial-dir",
            str(trial_dir),
            "--existing-run-dir",
            str(run_dir),
            "--run-version",
            "geom1_seq2048_bptt2_k7",
            "--train-label",
            "1b_seq2048_bptt2_k7",
        ]
    )

    result = json.loads((trial_dir / "result.json").read_text())
    assert result["metric"] == 1.95
    assert result["completed"] is True
    assert result["scan_backend"] == "assoc_accel"
    assert result["validation_source"] == "explicit_val_shard"
    assert result["artifact_under_limit"] is True


def test_existing_mode_rejects_wrong_validation_source(tmp_path: Path) -> None:
    """Fallback validation splits must not satisfy phasesweep evidence gates."""
    run_dir = tmp_path / "run"
    _write_json(
        run_dir / "resolved_config.json",
        _resolved_config(data={"validation_source": "train_split_fallback"}),
    )
    _write_json(
        run_dir / "run_results.json",
        _run_results(validation_source="train_split_fallback"),
    )

    with pytest.raises(SystemExit, match="validation_source"):
        main(
            [
                "--mode",
                "existing",
                "--trial-dir",
                str(tmp_path / "trial"),
                "--existing-run-dir",
                str(run_dir),
                "--run-version",
                "geom1_seq2048_bptt2_k7",
                "--train-label",
                "1b_seq2048_bptt2_k7",
            ]
        )


def test_shared_spec_dir_tracks_top_k(tmp_path: Path) -> None:
    """K7 and K8 specs must not collide in the shared-spec cache."""
    common = [
        "--mode",
        "preflight",
        "--trial-dir",
        str(tmp_path / "trial"),
        "--run-version",
        "x",
        "--coreamp-spec-cache-root",
        str(tmp_path / "cache"),
    ]
    from tools.run_coreamp_phasesweep_trial import parse_args

    k7 = shared_spec_dir(parse_args([*common, "--trigram-top-k", "7"]))
    k8 = shared_spec_dir(parse_args([*common, "--trigram-top-k", "8"]))
    assert k7 != k8
    assert "trigramk7" in str(k7)
    assert "trigramk8" in str(k8)
