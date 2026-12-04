"""Tests for the test-set lock in src/data.py."""

import re

import pytest

from src import config, data


def test_test_split_is_locked_without_frozen_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FROZEN_LOCK", tmp_path / "FROZEN.lock")
    for dataset in config.DATASETS:
        with pytest.raises(RuntimeError, match="locked until freeze"):
            data.load_split(dataset, "test")


def test_lock_is_checked_before_any_file_access(monkeypatch, tmp_path):
    """Even with a missing splits folder the lock error must come first."""
    monkeypatch.setattr(config, "FROZEN_LOCK", tmp_path / "FROZEN.lock")
    monkeypatch.setattr(config, "DATA_SPLITS", tmp_path / "does_not_exist")
    with pytest.raises(RuntimeError):
        data.load_split("clf", "test")


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        data.load_split("clf", "holdout")
    with pytest.raises(ValueError):
        data.load_split("other", "train")


def test_no_other_module_reads_test_indices():
    """Only src/data.py may reference split index files."""
    pattern = re.compile(r"_idx\.npy|test_idx")
    offenders = []
    for path in (config.ROOT / "src").rglob("*.py"):
        if path.name == "data.py":
            continue
        if pattern.search(path.read_text(encoding="utf-8")):
            offenders.append(path.name)
    assert offenders == [], f"Split index files referenced outside data.py: {offenders}"
