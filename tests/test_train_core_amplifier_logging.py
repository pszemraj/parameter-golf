"""Trainer logging helper tests."""

from __future__ import annotations

import math

import pytest
import torch

from train_core_amplifier import (
    EvalResult,
    SequentialStreamBatcher,
    evaluate,
    eval_payload_fields,
    file_sha256,
    format_eval_sample,
    full_validation_steps,
    should_stop_for_wallclock,
    validate_exact_bpb_targets,
)
from train_core_amplifier import _format_debug_vector


def test_format_debug_vector_keeps_all_values():
    values = [float(i) for i in range(12)]
    formatted = _format_debug_vector(values)
    assert formatted.count(",") == 11
    assert formatted.startswith("0.000,1.000,2.000")
    assert formatted.endswith("9.000,10.000,11.000")


def test_format_debug_vector_handles_empty_values():
    assert _format_debug_vector([]) == "none"


def test_wallclock_guard_reserves_warmdown_and_next_step():
    assert not should_stop_for_wallclock(
        elapsed_sec=100.0,
        max_wallclock_seconds=0.0,
        warmdown_seconds=45.0,
        estimated_next_step_seconds=2.0,
    )
    assert not should_stop_for_wallclock(
        elapsed_sec=522.9,
        max_wallclock_seconds=570.0,
        warmdown_seconds=45.0,
        estimated_next_step_seconds=2.0,
    )
    assert should_stop_for_wallclock(
        elapsed_sec=523.0,
        max_wallclock_seconds=570.0,
        warmdown_seconds=45.0,
        estimated_next_step_seconds=2.0,
    )


def test_full_validation_steps_covers_stream_once():
    tokens = torch.arange(10_001)
    steps = full_validation_steps(tokens, seq_len=100, batch_size=8)
    assert steps > 0
    covered = steps * 8 * 100
    assert covered >= tokens.numel() - 1


def test_full_validation_batcher_covers_each_target_once():
    tokens = torch.arange(10_001)
    seq_len = 100
    batch_size = 8
    batcher = SequentialStreamBatcher(
        tokens,
        seq_len=seq_len,
        batch_size=batch_size,
        output_device=torch.device("cpu"),
        allow_tail=True,
        cover_remainder=True,
    )
    steps = full_validation_steps(tokens, seq_len=seq_len, batch_size=batch_size)

    seen = []
    for _ in range(steps):
        batch, _reset = batcher.next_batch()
        seen.extend(batch[:, 1:].flatten().tolist())

    assert sorted(seen) == list(range(1, tokens.numel()))


def test_exact_bpb_target_validation_reports_allowed_zero_byte_targets():
    """Exact BPB may skip tokenizer sentinels with zero byte length."""
    byte_count_lut = torch.tensor([0, 1, 2], dtype=torch.int32)
    val_tokens = torch.tensor([1, 2, 0, 1], dtype=torch.long)

    result = validate_exact_bpb_targets(
        byte_count_lut,
        val_tokens,
        allowed_zero_byte_ids=(0,),
    )

    assert result.total_target_count == 3
    assert result.positive_byte_target_count == 2
    assert result.zero_byte_target_count == 1
    assert result.zero_byte_target_ids == (0,)


def test_exact_bpb_target_validation_rejects_unexpected_zero_byte_targets():
    """Exact BPB should fail if non-sentinel zero-byte target ids appear."""
    byte_count_lut = torch.tensor([0, 1, 2], dtype=torch.int32)
    val_tokens = torch.tensor([1, 2, 0, 1], dtype=torch.long)

    with pytest.raises(ValueError, match="non-sentinel zero-byte"):
        validate_exact_bpb_targets(byte_count_lut, val_tokens)


def test_evaluate_masks_zero_byte_targets_for_exact_bpb():
    """Zero-byte sentinels should not contribute bits or bytes to BPB."""

    class DummyModel(torch.nn.Module):
        def initial_state(self, batch_size, device):  # noqa: ANN001
            return None

        def detach_state(self, state):  # noqa: ANN001
            return state

        def forward(self, input_ids, state=None, return_state=True):  # noqa: ANN001
            logits = torch.zeros((*input_ids.shape, 3), device=input_ids.device)
            return logits, state

    result = evaluate(
        DummyModel(),
        torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        seq_len=2,
        batch_size=1,
        device=torch.device("cpu"),
        device_type="cpu",
        amp_dtype=torch.float32,
        steps=2,
        use_autocast=False,
        byte_count_lut=torch.tensor([0, 1, 2], dtype=torch.int32),
    )

    assert result.tokens == 4
    assert result.bytes == 4
    assert result.bpb == pytest.approx(math.log2(3.0) * 3.0 / 4.0)


def test_file_sha256_hashes_file_contents(tmp_path):
    path = tmp_path / "tokenizer.model"
    path.write_bytes(b"abc")

    assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_eval_payload_fields_are_explicit():
    result = EvalResult(
        loss=1.0,
        bpb=2.0,
        tokens=100,
        bytes=50,
        usable_tokens=400,
        coverage_frac=0.25,
        full_coverage=False,
        steps=3,
        batch_size=4,
        seq_len=8,
    )
    fields = eval_payload_fields(result)
    assert fields["eval_tokens"] == 100
    assert fields["eval_bytes"] == 50
    assert fields["eval_coverage_denominator_tokens"] == 400
    assert fields["eval_coverage_frac"] == 0.25
    assert fields["eval_full_coverage"] is False
    assert fields["eval_steps"] == 3


def test_format_eval_sample_names_validation_source_without_percentage():
    result = EvalResult(
        loss=1.0,
        bpb=2.0,
        tokens=100,
        bytes=50,
        usable_tokens=400,
        coverage_frac=0.25,
        full_coverage=False,
        steps=3,
        batch_size=4,
        seq_len=8,
    )
    text = format_eval_sample(result, validation_source="explicit_val_shard")
    assert text.startswith("val_sample ")
    assert "100/400 target tokens" in text
    assert "%" not in text
    assert "source=explicit_val_shard" in text
