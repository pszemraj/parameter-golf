"""Validation-curve audit helpers for Core/Amplifier experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class EvalCurvePoint:
    """One validation point from a run history."""

    step: int
    processed_tokens: int
    val_bpb: float
    full_coverage: bool
    eval_tokens: Optional[int]


@dataclass(frozen=True)
class MatchedCurveComparison:
    """Matched-token comparison between two validation curves."""

    target_tokens: int
    probe: EvalCurvePoint
    reference: EvalCurvePoint

    @property
    def improvement_bpb(self) -> float:
        """Return positive BPB when the probe beats the reference.

        :return float: Reference BPB minus probe BPB.
        """
        return self.reference.val_bpb - self.probe.val_bpb


def _as_int(value: object) -> Optional[int]:
    """Parse an optional integer value.

    :param object value: Raw value.
    :return Optional[int]: Parsed integer, or ``None``.
    """
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: object) -> Optional[float]:
    """Parse an optional float value.

    :param object value: Raw value.
    :return Optional[float]: Parsed float, or ``None``.
    """
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines.

    :param Path path: JSONL path.
    :return list[dict[str, Any]]: Parsed rows.
    """
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def eval_curve_points(run_dir: str | Path) -> list[EvalCurvePoint]:
    """Return validation curve points from a run directory.

    :param str | Path run_dir: Run directory containing ``metrics.jsonl``.
    :return list[EvalCurvePoint]: Ordered eval points with processed-token counts.
    """
    points: list[EvalCurvePoint] = []
    for payload in read_jsonl(Path(run_dir) / "metrics.jsonl"):
        if payload.get("kind") != "eval":
            continue
        tokens = _as_int(payload.get("processed_tokens"))
        step = _as_int(payload.get("step"))
        bpb = _as_float(payload.get("val_bpb"))
        if tokens is None or step is None or bpb is None:
            continue
        points.append(
            EvalCurvePoint(
                step=step,
                processed_tokens=tokens,
                val_bpb=bpb,
                full_coverage=bool(payload.get("eval_full_coverage")),
                eval_tokens=_as_int(payload.get("eval_tokens")),
            )
        )
    points.sort(key=lambda point: (point.processed_tokens, point.step))
    return points


def matched_eval_point(
    run_dir: str | Path,
    *,
    target_tokens: int,
    max_token_delta: Optional[int] = None,
) -> Optional[EvalCurvePoint]:
    """Return the nearest eval point for a token budget.

    :param str | Path run_dir: Run directory containing ``metrics.jsonl``.
    :param int target_tokens: Processed-token budget to compare against.
    :param Optional[int] max_token_delta: Maximum tolerated token-distance.
    :return Optional[EvalCurvePoint]: Matched eval point, if available.
    """
    target = int(target_tokens)
    candidates = eval_curve_points(run_dir)
    if max_token_delta is not None:
        max_delta = int(max_token_delta)
        candidates = [
            point for point in candidates if abs(point.processed_tokens - target) <= max_delta
        ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda point: (
            abs(point.processed_tokens - target),
            -point.processed_tokens,
            -int(point.full_coverage),
            -(point.eval_tokens or 0),
        ),
    )


def matched_curve_comparison(
    *,
    probe_run_dir: str | Path,
    reference_run_dir: str | Path,
    target_tokens: int,
    max_token_delta: Optional[int] = None,
) -> Optional[MatchedCurveComparison]:
    """Return a matched-token comparison for two validation curves.

    :param str | Path probe_run_dir: Probe run directory containing ``metrics.jsonl``.
    :param str | Path reference_run_dir: Reference run directory containing ``metrics.jsonl``.
    :param int target_tokens: Processed-token budget to compare against.
    :param Optional[int] max_token_delta: Maximum tolerated token-distance per curve.
    :return Optional[MatchedCurveComparison]: Comparison if both curves have matching points.
    """
    probe = matched_eval_point(
        probe_run_dir,
        target_tokens=target_tokens,
        max_token_delta=max_token_delta,
    )
    reference = matched_eval_point(
        reference_run_dir,
        target_tokens=target_tokens,
        max_token_delta=max_token_delta,
    )
    if probe is None or reference is None:
        return None
    return MatchedCurveComparison(
        target_tokens=int(target_tokens),
        probe=probe,
        reference=reference,
    )
