"""Tests for the FineWeb shard coverage checker."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import check_dataset_shards


def _write_raw_tokens(path: Path, values: list[int]) -> None:
    """Write raw uint16 token values for shard-check tests.

    :param Path path: Destination shard path.
    :param list[int] values: Token values to write.
    """
    np.array(values, dtype=np.uint16).tofile(path)


def test_check_dataset_shards_validates_expected_token_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The H100 data audit should fail on token-count drift, not just file counts."""
    data = tmp_path / "fineweb10B_sp1024"
    data.mkdir()
    _write_raw_tokens(data / "fineweb_train_000000.bin", [1, 2, 3])
    _write_raw_tokens(data / "fineweb_train_000001.bin", [4, 5])
    _write_raw_tokens(data / "fineweb_val_000000.bin", [6, 7, 8, 9])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_dataset_shards.py",
            str(data),
            "--expected-train-files",
            "2",
            "--expected-val-files",
            "1",
            "--expected-train-tokens",
            "5",
            "--expected-val-tokens",
            "4",
            "--json",
        ],
    )
    check_dataset_shards.main()

    report = json.loads(capsys.readouterr().out)
    assert report["train"]["tokens"] == 5
    assert report["validation"]["tokens"] == 4

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_dataset_shards.py",
            str(data),
            "--expected-train-tokens",
            "6",
            "--expected-val-tokens",
            "4",
        ],
    )
    with pytest.raises(SystemExit, match="expected 6 train tokens, got 5"):
        check_dataset_shards.main()
