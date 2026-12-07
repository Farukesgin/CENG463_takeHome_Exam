"""Metric helpers and table export (CSV + LaTeX booktabs).

Classification and regression metric helpers are added in Phases 1-3.
"""

import html
import re

import pandas as pd

from src.config import TABLES
from src.utils import in_notebook


def escape_caption(text: str) -> str:
    """Escape LaTeX special characters in plain-text captions (backslash commands are kept)."""
    return re.sub(r"(?<!\\)([_%&#$])", r"\\\1", text)


def save_table(
    df: pd.DataFrame,
    name: str,
    caption: str,
    label: str,
    index: bool = False,
    float_format: str = "%.4f",
    resize: bool = False,
) -> None:
    """Save a table as results/tables/<name>.csv and results/tables/<name>.tex.

    resize=True scales the tabular to the text width (for wide tables). Inside a notebook
    the table is also shown inline.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)
    latex = df.to_latex(
        index=index,
        escape=True,
        float_format=float_format,
        caption=escape_caption(caption),
        label=label,
        position="htbp",
    )
    latex = latex.replace("\\begin{table}[htbp]", "\\begin{table}[htbp]\n\\centering", 1)
    if resize:
        latex = latex.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}", 1)
        latex = latex.replace("\\end{tabular}", "\\end{tabular}%\n}", 1)
    (TABLES / f"{name}.tex").write_text(latex, encoding="utf-8")
    if in_notebook():
        from IPython.display import HTML, display

        display(HTML(f"<b>Table {name}</b> (results/tables/{name}.csv, .tex): "
                     f"{html.escape(caption)}"), df)
