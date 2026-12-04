"""Leakage tests for src/preprocess.py, on small synthetic frames with the real column names."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocess import KINDS, make_preprocessor

RNG = np.random.default_rng(config.SEED)


def synthetic_frame(n: int, shift: float = 0.0) -> pd.DataFrame:
    """Frame with the Bank Marketing input columns; `shift` moves every numeric column."""
    data = {}
    for col in config.BANK_NUMERIC:
        data[col] = RNG.normal(loc=10.0 + shift, scale=2.0, size=n)
    data["pdays"][RNG.random(n) < 0.8] = np.nan  # mostly missing, like the real column
    levels = ["a", "b", "c", "unknown"]
    for col in config.BANK_CATEGORICAL:
        data[col] = RNG.choice(levels, size=n)
    return pd.DataFrame(data)


@pytest.fixture
def frames():
    return synthetic_frame(200), synthetic_frame(100, shift=50.0)


@pytest.mark.parametrize("kind", KINDS)
def test_unseen_category_is_ignored(kind, frames):
    train, other = frames
    pre = make_preprocessor(kind).fit(train)
    row = other.iloc[[0]].copy()
    row["job"] = "astronaut"
    out = pre.transform(row)
    assert np.isfinite(out).all()
    names = pre.get_feature_names_out()
    job_cols = [i for i, name in enumerate(names) if name.startswith("cat__job_")]
    assert job_cols, "one-hot columns for job are missing"
    assert np.all(out[0, job_cols] == 0)


@pytest.mark.parametrize("kind", KINDS)
def test_output_has_no_missing_values(kind, frames):
    train, other = frames
    out = make_preprocessor(kind).fit(train).transform(other)
    assert out.shape[0] == len(other)
    assert not np.isnan(out).any()


def test_scaler_statistics_come_from_training_data_only(frames):
    train, other = frames
    pre = make_preprocessor("linear").fit(train)
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    age_pos = config.BANK_NUMERIC.index("age")
    assert scaler.mean_[age_pos] == pytest.approx(train["age"].mean())
    combined_mean = pd.concat([train, other])["age"].mean()
    assert abs(scaler.mean_[age_pos] - combined_mean) > 1.0


def test_imputer_median_comes_from_training_data_only(frames):
    train, other = frames
    pre = make_preprocessor("linear").fit(train)
    imputer = pre.named_transformers_["num"].named_steps["impute"]
    pos = config.BANK_NUMERIC.index("pdays")
    assert imputer.statistics_[pos] == pytest.approx(train["pdays"].median())
    combined_median = pd.concat([train, other])["pdays"].median()
    assert imputer.statistics_[pos] != pytest.approx(combined_median)


def test_tree_preprocessor_does_not_scale(frames):
    train, _ = frames
    pre = make_preprocessor("tree").fit(train)
    out = pre.transform(train)
    age_pos = list(pre.get_feature_names_out()).index("num__age")
    np.testing.assert_allclose(out[:, age_pos], train["age"].to_numpy())


def test_missing_indicator_added_for_pdays(frames):
    train, _ = frames
    for kind in KINDS:
        names = make_preprocessor(kind).fit(train).get_feature_names_out()
        assert any("missingindicator_pdays" in name for name in names), kind
