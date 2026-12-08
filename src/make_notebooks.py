"""Build the executed Jupyter notebooks in notebooks/ from the analysis scripts.

Usage:
    python -m src.make_notebooks                     # convert and execute all (about 1.5 hours)
    python -m src.make_notebooks --only 13 14        # only these notebooks (number or step name)
    python -m src.make_notebooks --no-execute        # convert only

Every analysis script in src/ is written in the "# %%" cell format. jupytext converts it to a
notebook, and two cells are put first:
  - a short note naming the source script;
  - a setup cell that puts the repository root on the import path (Jupyter starts the kernel in
    notebooks/) and sets sys.argv to the arguments of the command-line run.
The notebook is then executed in notebooks/ with nbclient. The code is the same as in the
script, so it writes the same files to results/; in addition, every table saved with
src.metrics.save_table and every figure saved with src.plotting.save_fig is shown inline.

The scripts are the source; the notebooks are generated from them and are not edited by hand.
The only change made to the outputs is that the absolute path of the repository is replaced by
"<repo>" (it appears in warning messages).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

# (step, extra command-line arguments), in the order of run_all.py
NOTEBOOKS = [
    ("data", []),
    ("env_info", []),
    ("q1_audit_split", []),
    ("q1_leakage_demo", []),
    ("q2_classifiers", []),
    ("q2_imbalance_errors", []),
    ("q3_regression", []),
    ("protocol_diagram", []),
    ("q4_trees", []),
    ("q4_ensembles", []),
    ("q4_importance", []),
    ("q5_selection", []),
    ("q5_mcda", []),
    ("final_test", ["--reproduce"]),
]

# Warning filters passed to the kernel. In q4_ensembles the cross-validation inside joblib
# workers emits the scikit-learn UserWarning below once per task (thousands of lines in a
# notebook; in the terminal run the workers' warnings are not shown). It concerns only the
# propagation of scikit-learn's global configuration, which this project does not change, so
# the results are not affected.
QUIET_WARNINGS = ["ignore:`sklearn.utils.parallel.delayed` should be used:UserWarning"]

NOTE = """**Generated notebook.** Source: `src/{step}.py` (the script is the source; this notebook is
generated from it by `python -m src.make_notebooks` and executed in `notebooks/`).
Command-line equivalent: `python -m src.{step}{args}` from the repository root.
Tables are written to `results/tables/` and figures to `results/figures/`; they are also shown
inline below."""

SETUP = """# Setup: Jupyter starts the kernel in notebooks/, so the repository root is put on the import
# path. sys.argv holds the arguments of the command-line run.
import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.argv = [{argv}]"""


# Cells appended at the end of a notebook. The final test runs in --reproduce mode, which writes
# nothing, so the recorded results of the single test evaluation are shown from results/.
EXTRA_CELLS = {
    "final_test": [
        ("markdown", "**Recorded results of the single test evaluation** (written by the one run "
                     "after the freeze; read from `results/`, not recomputed)."),
        ("code", """import json

import pandas as pd
from IPython.display import HTML, Image, display

from src import config

print(json.dumps(json.loads((config.LOGS / "TEST_RUN_LOG.json").read_text()), indent=2))
for name in ["q5_final_test", "q5_final_test_per_class", "q5_val_vs_test", "q3_final_test"]:
    display(HTML(f"<b>Table {name}</b> (results/tables/{name}.csv)"),
            pd.read_csv(config.TABLES / f"{name}.csv"))
display(HTML("<b>Figure q5_final_test_cm</b> (results/figures/q5_final_test_cm.png)"),
        Image(filename=str(config.FIGURES / "q5_final_test_cm.png"), width=800))"""),
    ],
}


def notebook_path(index: int, step: str) -> Path:
    return NB_DIR / f"{index:02d}_{step}.ipynb"


def convert(index: int, step: str, args: list) -> nbformat.NotebookNode:
    nb = jupytext.read(ROOT / "src" / f"{step}.py")
    arg_text = "".join(f" {a}" for a in args)
    argv = ", ".join(repr(a) for a in [f"src/{step}.py", *args])
    nb.cells[:0] = [
        nbformat.v4.new_markdown_cell(NOTE.format(step=step, args=arg_text)),
        nbformat.v4.new_code_cell(SETUP.format(argv=argv)),
    ]
    for kind, source in EXTRA_CELLS.get(step, []):
        make = nbformat.v4.new_markdown_cell if kind == "markdown" else nbformat.v4.new_code_cell
        nb.cells.append(make(source))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)",
                                 "language": "python"}
    nb.metadata.pop("jupytext", None)
    return nb


def scrub_paths(nb: nbformat.NotebookNode) -> int:
    """Replace the absolute repository path in the outputs by "<repo>"; return the count."""
    root = str(ROOT)
    count = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if "text" in out and root in out["text"]:
                count += out["text"].count(root)
                out["text"] = out["text"].replace(root, "<repo>")
            if out.get("output_type") == "error":
                out["traceback"] = [t.replace(root, "<repo>") for t in out["traceback"]]
            for key in ("text/plain", "text/html"):
                value = out.get("data", {}).get(key)
                if isinstance(value, str) and root in value:
                    count += value.count(root)
                    out["data"][key] = value.replace(root, "<repo>")
    return count


def summary(nb: nbformat.NotebookNode) -> str:
    outputs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])]
    images = sum("image/png" in o.get("data", {}) for o in outputs)
    tables = sum("text/html" in o.get("data", {}) and "<table" in o["data"]["text/html"]
                 for o in outputs)
    return f"{len(nb.cells)} cells, {len(outputs)} outputs, {tables} tables, {images} figures"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="notebook numbers or step names")
    parser.add_argument("--no-execute", action="store_true", help="convert without executing")
    args = parser.parse_args()

    selected = list(enumerate(NOTEBOOKS, 1))
    if args.only:
        wanted = set(args.only)
        selected = [(i, s) for i, s in selected if str(i) in wanted or s[0] in wanted]
        if not selected:
            sys.exit(f"No notebook matches {args.only}")

    # The setup cell, not an inherited PYTHONPATH, must make the code importable.
    env_pythonpath = os.environ.pop("PYTHONPATH", None)
    # The kernel (and its joblib worker processes) inherit this filter; see QUIET_WARNINGS.
    env_warnings = os.environ.get("PYTHONWARNINGS")
    os.environ["PYTHONWARNINGS"] = ",".join(filter(None, [env_warnings, *QUIET_WARNINGS]))
    NB_DIR.mkdir(exist_ok=True)
    total = time.perf_counter()
    for index, (step, extra) in selected:
        path = notebook_path(index, step)
        nb = convert(index, step, extra)
        if not args.no_execute:
            print(f"[make_notebooks] executing {path.name}", flush=True)
            start = time.perf_counter()
            NotebookClient(nb, timeout=None, kernel_name="python3",
                           resources={"metadata": {"path": str(NB_DIR)}}).execute()
            scrubbed = scrub_paths(nb)
            print(f"[make_notebooks] {path.name}: {summary(nb)}, "
                  f"{time.perf_counter() - start:.0f} s"
                  + (f", {scrubbed} path(s) replaced" if scrubbed else ""), flush=True)
        nbformat.write(nb, path)
    if env_pythonpath is not None:
        os.environ["PYTHONPATH"] = env_pythonpath
    if env_warnings is None:
        os.environ.pop("PYTHONWARNINGS", None)
    else:
        os.environ["PYTHONWARNINGS"] = env_warnings
    print(f"[make_notebooks] done in {(time.perf_counter() - total) / 60:.1f} min")


if __name__ == "__main__":
    main()
