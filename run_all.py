"""Run the whole study in order.

Usage:
    python run_all.py                     # every step
    python run_all.py --list              # list the steps
    python run_all.py --from q3_regression
    python run_all.py --only q1_audit_split q1_leakage_demo
    python run_all.py --skip-report       # do not compile the LaTeX report

Each step is an independent script (python -m src.<name>). The run stops at the first
failure. Steps whose script does not exist yet are skipped with a message. The final test
evaluation is only run in --reproduce mode, which re-computes the recorded test metrics
without changing anything (the test set is opened once, at the freeze).
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (name, command, description)
STEPS = [
    ("data", ["-m", "src.data"], "Download both datasets, check shapes and SHA256 checksums"),
    ("env_info", ["-m", "src.env_info"], "Record the hardware and software environment"),
    ("q1_audit_split", ["-m", "src.q1_audit_split"],
     "Q1: audit, fixed split, stratified vs random sampling, temporal holdout (B1)"),
    ("q1_leakage_demo", ["-m", "src.q1_leakage_demo"], "Q1: controlled leakage demonstration"),
    ("q2_classifiers", ["-m", "src.q2_classifiers"],
     "Q2: grid search and validation evaluation of the classifiers"),
    ("q2_imbalance_errors", ["-m", "src.q2_imbalance_errors"],
     "Q2: imbalance interventions, threshold analysis (B2), error analysis"),
    ("q3_regression", ["-m", "src.q3_regression"],
     "Q3: regression split, audit, models, complexity curves, Ridge/Lasso, residuals"),
    ("protocol_diagram", ["-m", "src.protocol_diagram"], "Q1e: protocol diagram (TikZ)"),
    ("q4_trees", ["-m", "src.q4_trees"], "Q4: decision tree grid, small tree, decision paths"),
    ("q4_ensembles", ["-m", "src.q4_ensembles"], "Q4: random forest and boosting (staged CV)"),
    ("q4_importance", ["-m", "src.q4_importance"],
     "Q4: comparison with timing, feature importance, misleading-importance experiments"),
    ("q5_selection", ["-m", "src.q5_selection"],
     "Q5: repeated CV, robustness, paired bootstrap, MCDA and sensitivity"),
    ("q5_mcda", ["-m", "src.q5_mcda"], "Q5d: multi-criteria selection and sensitivity (K5c inputs)"),
    ("final_test", ["-m", "src.final_test", "--reproduce"],
     "Q5e: re-compute the recorded single test evaluation (no changes)"),
    ("report_tables", ["-m", "src.report_tables"], "Report support tables"),
    ("tests", ["-m", "pytest", "-q"], "Unit tests (preprocessing, test-set lock)"),
]


def script_exists(cmd: list) -> bool:
    if cmd[:1] == ["-m"] and cmd[1].startswith("src."):
        return (ROOT / "src" / f"{cmd[1].split('.', 1)[1]}.py").exists()
    return True


def run_step(name: str, cmd: list) -> float:
    start = time.perf_counter()
    result = subprocess.run([sys.executable, *cmd], cwd=ROOT)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        print(f"\n[run_all] step '{name}' failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    return elapsed


def compile_report() -> None:
    if not shutil.which("latexmk"):
        print("[run_all] latexmk not found: compile report/main.tex manually (e.g. on Overleaf)")
        return
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"],
                   cwd=ROOT / "report", check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    parser.add_argument("--from", dest="start", help="start at this step")
    parser.add_argument("--only", nargs="+", help="run only these steps")
    parser.add_argument("--skip-report", action="store_true", help="do not compile the report")
    args = parser.parse_args()

    names = [s[0] for s in STEPS]
    if args.list:
        for name, cmd, desc in STEPS:
            flag = "" if script_exists(cmd) else "  (not available yet)"
            print(f"{name:22s} {desc}{flag}")
        return
    selected = STEPS
    if args.start:
        if args.start not in names:
            sys.exit(f"Unknown step: {args.start}. Use --list.")
        selected = STEPS[names.index(args.start):]
    if args.only:
        unknown = set(args.only) - set(names)
        if unknown:
            sys.exit(f"Unknown step(s): {sorted(unknown)}. Use --list.")
        selected = [s for s in STEPS if s[0] in args.only]

    total = 0.0
    for name, cmd, desc in selected:
        if not script_exists(cmd):
            print(f"[run_all] skip {name}: script not available yet")
            continue
        if name == "final_test" and not (ROOT / "FROZEN.lock").exists():
            print("[run_all] skip final_test: no FROZEN.lock (the test set is still locked)")
            continue
        print(f"\n[run_all] === {name}: {desc}")
        elapsed = run_step(name, cmd)
        total += elapsed
        print(f"[run_all] {name} finished in {elapsed:.1f} s")
    if not args.skip_report and not args.only:
        compile_report()
    print(f"\n[run_all] done in {total / 60:.1f} min")


if __name__ == "__main__":
    main()
