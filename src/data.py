# %% [markdown]
# # Data access
# Download, checksum, raw loading and the split loader with the test-set lock.
# Row-level cleaning (`clean_bank`) and split creation (`make_splits`) are added in Phase 1.

# %%
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

from src import config
from src.utils import sha256_of, timed_run

EXPECTED_BANK_SHAPE = (41188, 21)
EXPECTED_CALIFORNIA_SHAPE = (20640, 9)


# %%
def download_bank(force: bool = False) -> None:
    """Download the UCI Bank Marketing archive and extract bank-additional-full.csv."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    if force or not config.BANK_ZIP.exists():
        print(f"Downloading {config.BANK_URL}")
        with urllib.request.urlopen(config.BANK_URL, timeout=120) as resp:
            config.BANK_ZIP.write_bytes(resp.read())
    if force or not config.BANK_CSV.exists():
        with zipfile.ZipFile(config.BANK_ZIP) as outer:
            inner_bytes = outer.read(config.BANK_INNER_ZIP)
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
            config.BANK_CSV.write_bytes(inner.read(config.BANK_INNER_MEMBER))
    df = load_raw("bank")
    assert df.shape == EXPECTED_BANK_SHAPE, f"Unexpected bank shape {df.shape}"
    assert config.BANK_TARGET in df.columns and "duration" in df.columns
    print(f"Bank Marketing OK: shape={df.shape}")


def download_california(force: bool = False) -> None:
    """Fetch California Housing via scikit-learn and save a CSV copy."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    if force or not config.CALIFORNIA_CSV.exists():
        bunch = fetch_california_housing(as_frame=True, data_home=config.SKLEARN_CACHE)
        bunch.frame.to_csv(config.CALIFORNIA_CSV, index=False)
    df = load_raw("california")
    assert df.shape == EXPECTED_CALIFORNIA_SHAPE, f"Unexpected california shape {df.shape}"
    assert config.CALIFORNIA_TARGET in df.columns
    print(f"California Housing OK: shape={df.shape}")


def checksum_targets() -> list:
    return [config.BANK_ZIP, config.BANK_CSV, config.CALIFORNIA_CSV]


def write_checksums() -> None:
    """Write SHA256 digests of the raw files to data/raw/CHECKSUMS.txt."""
    lines = [f"{sha256_of(p)}  {p.name}" for p in checksum_targets()]
    config.CHECKSUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {config.CHECKSUMS.relative_to(config.ROOT)}")


def verify_checksums() -> bool:
    """Compare the raw files against data/raw/CHECKSUMS.txt."""
    expected = {}
    for line in config.CHECKSUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    ok = True
    for path in checksum_targets():
        match = expected.get(path.name) == sha256_of(path)
        print(f"  {path.name}: {'OK' if match else 'MISMATCH'}")
        ok &= match
    return ok


def download_all(force: bool = False) -> None:
    """Download both datasets, validate shapes, and write or verify checksums."""
    download_bank(force=force)
    download_california(force=force)
    if config.CHECKSUMS.exists() and not force:
        assert verify_checksums(), "Raw data does not match CHECKSUMS.txt"
    else:
        write_checksums()


# %%
def load_raw(name: str) -> pd.DataFrame:
    """Load an untouched raw dataset: 'bank' or 'california'."""
    if name == "bank":
        return pd.read_csv(config.BANK_CSV, sep=config.BANK_SEP)
    if name == "california":
        return pd.read_csv(config.CALIFORNIA_CSV)
    raise ValueError(f"Unknown dataset name: {name!r}")


# %%
def load_split(dataset: str, part: str) -> np.ndarray:
    """Return the row indices of one partition.

    This is the ONLY function allowed to read split index files. The test
    partition is locked until FROZEN.lock exists in the repository root (F5.8).
    """
    if dataset not in config.DATASETS:
        raise ValueError(f"dataset must be one of {config.DATASETS}, got {dataset!r}")
    if part not in config.PARTS:
        raise ValueError(f"part must be one of {config.PARTS}, got {part!r}")
    if part == "test" and not config.FROZEN_LOCK.exists():
        raise RuntimeError("Test set is locked until freeze (F5.8)")
    return np.load(config.DATA_SPLITS / f"{dataset}_{part}_idx.npy")


# %%
if __name__ == "__main__":
    with timed_run("data.download_all"):
        download_all()
