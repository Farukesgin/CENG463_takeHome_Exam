"""Small shared helpers: hashing, runtime logging, notebook detection."""

import hashlib
import json
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.config import LOGS


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log_runtime(script: str, seconds: float, extra: dict | None = None) -> None:
    """Append one JSON line with the script's total runtime to results/logs/runtimes.jsonl."""
    LOGS.mkdir(parents=True, exist_ok=True)
    record = {
        "script": script,
        "seconds": round(seconds, 3),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        record.update(extra)
    with open(LOGS / "runtimes.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


@contextmanager
def timed_run(script: str):
    """Context manager that logs the wall-clock runtime of a script."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    log_runtime(script, elapsed)
    print(f"[{script}] total runtime: {elapsed:.1f} s")


def in_notebook() -> bool:
    """True when the code runs inside a Jupyter kernel (the executed notebooks).

    Used only to show tables and figures inline; the files written are the same.
    """
    return "ipykernel" in sys.modules
