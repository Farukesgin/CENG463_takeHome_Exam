# %% [markdown]
# # Environment summary
# Records the hardware and software environment used for all experiments.

# %%
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd
import psutil

from src.config import RESULTS
from src.metrics import save_table
from src.utils import timed_run

PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "imbalanced-learn",
    "matplotlib",
    "joblib",
]


def cpu_model() -> str:
    """Return the CPU model name (Linux /proc/cpuinfo, else platform fallback)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def collect() -> dict:
    os_name = platform.system()
    if os_name == "Linux":
        try:
            os_name = platform.freedesktop_os_release().get("PRETTY_NAME", os_name)
        except OSError:
            pass
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": os_name,
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "python": sys.version.split()[0],
        "packages": {pkg: version(pkg) for pkg in PACKAGES},
    }


def to_table(info: dict) -> pd.DataFrame:
    rows = [
        ("Operating system", info["os"]),
        ("Kernel", info["kernel"]),
        ("Architecture", info["architecture"]),
        ("CPU", info["cpu_model"]),
        ("Physical / logical cores", f"{info['physical_cores']} / {info['logical_cores']}"),
        ("RAM (GB)", f"{info['ram_gb']}"),
        ("Python", info["python"]),
    ]
    rows += [(pkg, ver) for pkg, ver in info["packages"].items()]
    return pd.DataFrame(rows, columns=["Item", "Value"])


# %%
if __name__ == "__main__":
    with timed_run("env_info"):
        info = collect()
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "env_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        save_table(
            to_table(info),
            name="env",
            caption="Hardware and software environment used for all experiments.",
            label="tab:env",
        )
        print(json.dumps(info, indent=2))
