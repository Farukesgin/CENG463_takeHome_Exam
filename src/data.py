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
def clean_bank(raw: pd.DataFrame, keep_duration: bool = False) -> pd.DataFrame:
    """Row-level cleaning approved at K1. No statistic is learned from the data.

    1. Remove exact duplicate rows over all 21 original columns (keep the first).
    2. Map the pdays sentinel 999 to NaN.
    3. Drop `duration` (post-outcome). keep_duration=True is used ONLY by the
       INVALID L3 leakage demonstration.
    Row order (which follows the date of the call) is preserved.
    """
    df = raw.drop_duplicates(keep="first").reset_index(drop=True)
    df["pdays"] = df["pdays"].where(df["pdays"] != config.PDAYS_SENTINEL)
    if not keep_duration:
        df = df.drop(columns=["duration"])
    return df


def load_clean(dataset: str, keep_duration: bool = False) -> pd.DataFrame:
    """Cleaned full dataset, before partitioning.

    clf: Bank Marketing after the K1 row-level cleaning.
    reg: California Housing unchanged (K3: no rows removed, capped targets kept).
    """
    if dataset == "clf":
        return clean_bank(load_raw("bank"), keep_duration=keep_duration)
    if dataset == "reg":
        return load_raw("california")
    raise ValueError(f"Unknown dataset: {dataset!r}")


def target_name(dataset: str) -> str:
    return config.BANK_TARGET if dataset == "clf" else config.CALIFORNIA_TARGET


def target_vector(df: pd.DataFrame, dataset: str = "clf") -> np.ndarray:
    """clf: binary target, 1 = 'yes' (subscribed), 0 = 'no'. reg: house value (USD 100,000)."""
    if dataset == "clf":
        return (df[config.BANK_TARGET] == "yes").astype(int).to_numpy()
    return df[config.CALIFORNIA_TARGET].to_numpy(dtype=float)


def make_splits(dataset: str = "clf") -> dict:
    """Create (or verify) the fixed stratified 60/20/20 split and return its summary.

    Only row positions of the cleaned dataset are stored. If split files already
    exist, they must be identical to the deterministic split, otherwise an error
    is raised. The summary (sizes and class counts per partition) is written once
    to data/splits/<dataset>_split_summary.json.
    """
    import json

    from sklearn.model_selection import train_test_split

    full = load_clean(dataset, keep_duration=True) if dataset == "clf" else load_clean(dataset)
    assert not full.duplicated().any(), "Exact duplicates must be removed before the split"
    y = target_vector(full, dataset)
    # clf: stratify by class; reg: stratify by 10 quantile bins of the target (K3)
    strata = y if dataset == "clf" else pd.qcut(y, 10, labels=False, duplicates="drop")
    rows = np.arange(len(full))
    first, rest = train_test_split(rows, test_size=0.4, stratify=strata,
                                   random_state=config.SEED)
    second, third = train_test_split(
        rest, test_size=0.5, stratify=strata[rest], random_state=config.SEED
    )
    parts = {"train": np.sort(first), "val": np.sort(second), "test": np.sort(third)}

    union = np.concatenate(list(parts.values()))
    assert len(union) == len(full) and len(np.unique(union)) == len(full), "Partitions overlap"
    for a in config.PARTS:
        for b in config.PARTS:
            if a < b:
                assert np.intersect1d(parts[a], parts[b]).size == 0, f"{a} and {b} overlap"

    config.DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    for part, arr in parts.items():
        path = config.DATA_SPLITS / f"{dataset}_{part}_idx.npy"
        if path.exists():
            assert np.array_equal(np.load(path), arr), f"{path.name} differs from the fixed split"
        else:
            np.save(path, arr)

    summary = {"seed": config.SEED, "rows_after_cleaning": int(len(full))}
    for part, arr in [("all", rows)] + list(parts.items()):
        if dataset == "clf":
            yes = int(y[arr].sum())
            summary[part] = {
                "rows": int(len(arr)),
                "y_no": int(len(arr) - yes),
                "y_yes": yes,
                "positive_rate_pct": round(100 * yes / len(arr), 4),
            }
        else:
            # Design-level counts only: rows per target decile (fixed by stratification)
            counts = np.bincount(strata[arr], minlength=int(strata.max()) + 1)
            summary[part] = {"rows": int(len(arr)),
                             "rows_per_target_decile": [int(c) for c in counts]}
    (config.DATA_SPLITS / f"{dataset}_split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_partition(dataset: str, part: str, keep_duration: bool = False):
    """Return (X, y) for one partition. Row indices come only from load_split,
    so the test partition stays locked until freeze."""
    rows = load_split(dataset, part)
    full = (load_clean(dataset, keep_duration=keep_duration) if dataset == "clf"
            else load_clean(dataset))
    df = full.iloc[rows]
    name = target_name(dataset)
    y = pd.Series(target_vector(df, dataset), index=df.index, name=name)
    return df.drop(columns=[name]), y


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
