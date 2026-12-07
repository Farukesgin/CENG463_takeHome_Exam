"""Shared figure style and saving (PNG at 300 dpi + PDF)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import FIGURES  # noqa: E402
from src.utils import in_notebook  # noqa: E402

# Okabe-Ito colour-blind-safe palette
PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
]


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        }
    )


def save_fig(fig, name: str) -> None:
    """Save a figure as results/figures/<name>.png (300 dpi) and .pdf, then close it.

    Inside a notebook the figure is also shown inline.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    if in_notebook():
        show_figure(fig, name)
    plt.close(fig)


def show_figure(fig, name: str) -> None:
    """Show a figure inline in a notebook (a 100 dpi PNG preview; the saved files are unchanged)."""
    import io

    from IPython.display import HTML, Image, display

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    display(HTML(f"<b>Figure {name}</b> (results/figures/{name}.png, .pdf)"),
            Image(data=buffer.getvalue()))


set_style()
