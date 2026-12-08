"""Build and check the submission archive CENG463_Midterm_<StudentID>.zip.

Usage:
    python -m src.make_zip            # final archive: fails if author TODO boxes remain
    python -m src.make_zip --draft    # draft archive: TODO boxes only produce a warning

The file list is every file that git tracks or would track (``git ls-files --cached --others
--exclude-standard``), so everything in .gitignore stays out (virtual environment, fitted
models, LaTeX build files, raw data, internal working files). A second exclusion list is
applied on top as a safety net. The compiled report (report/main.pdf) must be newer than
every LaTeX source.

Checks (the build stops on any failure):
  1. required files are present;
  2. no excluded path is in the archive;
  3. language scan: no Turkish characters or common Turkish words in any text file and in
     the text of report/main.pdf (the deliverables are English only); this script, which
     contains the word list, is checked for Turkish characters only; notebooks are checked
     by their cell sources and text outputs (embedded images are skipped);
  4. the archive is extracted to a temporary folder: same file list, same SHA256 for every
     file, and the PDF opens (pdfinfo, if installed).
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT_ID = "300201024"
ARCHIVE_NAME = f"CENG463_Midterm_{STUDENT_ID}"
OUT_DIR = ROOT / "dist"
SELF = "src/make_zip.py"

REQUIRED = [
    "README.md", "requirements.txt", "run_all.py", "pytest.ini", "FROZEN.lock",
    "configs/frozen.json", "configs/grids.py", "configs/mcda.json",
    "report/main.tex", "report/main.pdf", "report/references.bib",
    "report/figures/protocol_diagram.tex",
    "results/env_info.json", "results/logs/TEST_RUN_LOG.json", "results/logs/runtimes.jsonl",
    "data/raw/CHECKSUMS.txt",
    "docs/PROTOCOL.md", "docs/DECISIONS.md", "docs/LLM_USAGE_LOG.md",
    "src/data.py", "src/final_test.py", "tests/test_lock.py",
]
REQUIRED_DIRS = ["report/sections", "src", "tests", "results/tables", "results/figures",
                 "data/splits", "notebooks"]

# Never in the archive, even if git would track them.
EXCLUDED_PREFIXES = (
    "ROADMAP.md", "CLAUDE.md", "docs/PROGRESS.md", "docs/writing_kits/", "results/facts/",
    "src/facts.py",
    "yazim_paketi/", "llm_disclosure_paketi/", ".claude/", ".venv/", "artifacts/", "dist/", ".git/", "data/raw/sklearn_cache/",
)
# .gitignore is needed in the repository only, not in the archive.
EXCLUDED_NAMES = {".gitkeep", ".DS_Store", ".gitignore"}
EXCLUDED_SUFFIXES = (".pyc", ".aux", ".fls", ".fdb_latexmk", ".toc", ".bbl", ".blg",
                     ".synctex.gz", ".joblib")
BINARY_SUFFIXES = {".png", ".pdf", ".npy", ".npz", ".zip", ".joblib"}

# Turkish letters, written as escapes so that this file itself passes the scan.
TURKISH_CHARS = re.compile("[\\u00e7\\u011f\\u0131\\u00f6\\u015f\\u00fc\\u00c7\\u011e\\u0130\\u00d6\\u015e\\u00dc]")
# Common Turkish words that are not English words, in their ASCII spelling (words with Turkish
# letters are already caught above). Checked as whole words, case-insensitive.
TURKISH_WORDS = re.compile(
    r"\b(icin|degil|sonuc|sonuclar|egitim|dogrulama|yorum|karar|adim|bolum|veya|olarak|gibi|"
    r"kadar|sadece|neden|nasil|hangi|ozet|yazim|calistir|dosya|tamam|evet|hayir|ve|bir|ile|ama|"
    r"cok|yok|simdi|sonra|onay|onayla|onayliyorum|devam|baslat|bitir|hazir|kaydet|yazdir)\b",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_files() -> list:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode()
    files = []
    for rel in sorted(p for p in out.split("\0") if p):
        name = rel.rsplit("/", 1)[-1]
        if rel.startswith(EXCLUDED_PREFIXES) or name in EXCLUDED_NAMES \
                or rel.endswith(EXCLUDED_SUFFIXES) or rel == ".gitignore":
            continue
        if (ROOT / rel).is_file():
            files.append(rel)
    return files


def check_required(files: list, draft: bool) -> list:
    problems = [f"missing required file: {r}" for r in REQUIRED if r not in files]
    for d in REQUIRED_DIRS:
        if d != "notebooks" and not any(f.startswith(d + "/") for f in files):
            problems.append(f"no files under {d}/")
    if not any(f.startswith("notebooks/") and f.endswith(".ipynb") for f in files):
        if draft:
            print("[make_zip] warning: no executed notebooks in notebooks/")
        else:
            problems.append("no executed notebooks in notebooks/")
    return problems


def check_pdf_fresh() -> list:
    pdf = ROOT / "report" / "main.pdf"
    if not pdf.exists():
        return ["report/main.pdf does not exist"]
    sources = [ROOT / "report" / "main.tex", ROOT / "report" / "references.bib",
               *sorted((ROOT / "report" / "sections").glob("*.tex")),
               *sorted((ROOT / "report" / "figures").glob("*.tex")),
               *sorted((ROOT / "results" / "tables").glob("*.tex"))]
    newer = [str(s.relative_to(ROOT)) for s in sources if s.stat().st_mtime > pdf.stat().st_mtime]
    return [f"report/main.pdf is older than {s} (recompile the report)" for s in newer]


def todo_boxes() -> dict:
    counts = {}
    for tex in sorted((ROOT / "report" / "sections").glob("*.tex")):
        text = tex.read_text(encoding="utf-8")
        n = len(re.findall(r"\\(todo|pending)\{", text))
        if n:
            counts[str(tex.relative_to(ROOT))] = n
    return counts


def notebook_text(raw: str) -> str:
    """Cell sources and text outputs of a notebook (embedded images are skipped)."""
    nb = json.loads(raw)
    parts = []
    for cell in nb.get("cells", []):
        parts.append("".join(cell.get("source", [])))
        for out in cell.get("outputs", []):
            parts.append("".join(out.get("text", [])))
            parts += ["".join(out.get("traceback", []))]
            for key, value in out.get("data", {}).items():
                if key.startswith("text/"):
                    parts.append("".join(value) if isinstance(value, list) else value)
    return "\n".join(parts)


def language_scan(files: list) -> list:
    hits = []
    for rel in files:
        path = ROOT / rel
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            hits.append(f"{rel}: not UTF-8 text (check manually)")
            continue
        if path.suffix == ".ipynb":
            text = notebook_text(text)
        # This file holds the word list itself, so it is only checked for Turkish letters.
        words = None if rel == SELF else TURKISH_WORDS
        for lineno, line in enumerate(text.splitlines(), 1):
            m = TURKISH_CHARS.search(line) or (words.search(line) if words else None)
            if m:
                hits.append(f"{rel}:{lineno}: '{m.group(0)}' in: {line.strip()[:100]}")
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        text = subprocess.run([pdftotext, "-layout", str(ROOT / "report" / "main.pdf"), "-"],
                              capture_output=True, text=True, check=True).stdout
        for lineno, line in enumerate(text.splitlines(), 1):
            m = TURKISH_CHARS.search(line) or TURKISH_WORDS.search(line)
            if m:
                hits.append(f"report/main.pdf (text line {lineno}): '{m.group(0)}' in: "
                            f"{line.strip()[:100]}")
    else:
        hits.append("pdftotext not found: the PDF text was not scanned")
    return hits


def build(files: list, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            zf.write(ROOT / rel, f"{ARCHIVE_NAME}/{rel}")


def verify(files: list, archive: Path) -> list:
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as zf:
            bad = zf.testzip()
            if bad:
                problems.append(f"corrupt member in archive: {bad}")
            zf.extractall(tmp)
        base = Path(tmp) / ARCHIVE_NAME
        extracted = sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())
        if extracted != sorted(files):
            problems.append("extracted file list differs from the input list")
        for rel in files:
            if sha256(base / rel) != sha256(ROOT / rel):
                problems.append(f"checksum differs after extraction: {rel}")
        forbidden = [p for p in extracted if p.startswith(EXCLUDED_PREFIXES)]
        problems += [f"excluded path in archive: {p}" for p in forbidden]
        pdfinfo = shutil.which("pdfinfo")
        if pdfinfo:
            info = subprocess.run([pdfinfo, str(base / "report" / "main.pdf")],
                                  capture_output=True, text=True)
            if info.returncode != 0:
                problems.append(f"PDF does not open: {info.stderr.strip()}")
            else:
                pages = re.search(r"Pages:\s+(\d+)", info.stdout)
                print(f"[make_zip] extracted PDF opens: {pages.group(1) if pages else '?'} pages")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", action="store_true",
                        help="allow author TODO boxes in the report (draft archive)")
    args = parser.parse_args()

    files = candidate_files()
    problems = check_required(files, args.draft) + check_pdf_fresh()
    boxes = todo_boxes()
    if boxes:
        msg = f"report still has author boxes: {boxes} (total {sum(boxes.values())})"
        if args.draft:
            print(f"[make_zip] warning: {msg}")
        else:
            problems.append(msg)
    hits = language_scan(files)
    problems += [f"language scan: {h}" for h in hits]
    if problems:
        print("[make_zip] stopped:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print(f"[make_zip] language scan clean over {len(files)} files and the PDF text")

    suffix = "_DRAFT" if args.draft else ""
    archive = OUT_DIR / f"{ARCHIVE_NAME}{suffix}.zip"
    build(files, archive)
    problems = verify(files, archive)
    if problems:
        print("[make_zip] verification failed:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    raw = sum((ROOT / f).stat().st_size for f in files)
    by_top = {}
    for f in files:
        top = f.split("/", 1)[0] if "/" in f else "(root)"
        by_top[top] = by_top.get(top, 0) + (ROOT / f).stat().st_size
    print(f"[make_zip] {archive.relative_to(ROOT)}: {len(files)} files, "
          f"{raw / 1e6:.1f} MB uncompressed, {archive.stat().st_size / 1e6:.1f} MB compressed")
    for top, size in sorted(by_top.items(), key=lambda kv: -kv[1]):
        print(f"    {top:12s} {size / 1e6:7.2f} MB")
    print(f"[make_zip] SHA256 {sha256(archive)}")


if __name__ == "__main__":
    main()
