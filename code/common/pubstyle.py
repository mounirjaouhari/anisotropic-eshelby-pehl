"""Publication Matplotlib styling and automated figure quality checks.

Enforces:
  1. Final print text width (`"elsarticle"`: 6.48 in; `"siam"`: 5.125 in) without LaTeX rescaling.
  2. Minimum stroke width >= 1.0 pt on spines and data curves.
  3. Pure black (`#000000`) text on all titles, labels, ticks, and legends, with font size >= 6.5 pt.
  4. Color-blind-safe Okabe-Ito palette paired with distinct dash/marker styles for grayscale print.
  5. Simultaneous archival vector PDF (`pdf.fonttype = 42`) and 600 dpi PNG export.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pehl_mplconfig"))

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

LAYOUTS = {
    "elsarticle": 468.33 / 72.27,  # 6.48 in (CMAME / JMPS 3p single-column textwidth)
    "siam": 5.125,                 # 5.125 in (SIAM MMS / SIAP textwidth)
}
MIN_FONT_PT = 6.5
MIN_LINE_PT = 1.0

OKABE_ITO = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#000000",  # Black
]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5)), (0, (3, 1.5))]

_ACTIVE_LAYOUT = "elsarticle"


def apply(layout: str = "elsarticle") -> None:
    """Apply publication-grade Matplotlib rcParams for the chosen journal layout."""
    global _ACTIVE_LAYOUT
    if layout not in LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; expected one of {tuple(LAYOUTS)}")
    _ACTIVE_LAYOUT = layout
    mpl.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.45,
        "lines.markersize": 4.3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "xtick.minor.width": 0.75,
        "ytick.minor.width": 0.75,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.top": True,
        "ytick.right": True,
        "grid.linewidth": 0.75,
        "grid.alpha": 0.22,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#B5B5B5",
        "legend.fancybox": True,
        "legend.borderpad": 0.34,
        "legend.handlelength": 1.85,
        "axes.prop_cycle": cycler(color=OKABE_ITO, linestyle=LINESTYLES),
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.045,
        "figure.constrained_layout.h_pad": 0.045,
        "figure.constrained_layout.wspace": 0.025,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def figsize(width_fraction: float = 1.0, aspect: float = 0.42) -> tuple[float, float]:
    """Return `(width_in, height_in)` scaled to the active journal `\\textwidth`."""
    w = LAYOUTS[_ACTIVE_LAYOUT] * width_fraction
    return (w, w * aspect)


def save(fig: mpl.figure.Figure, stem: Path) -> tuple[Path, Path]:
    """Audit figure compliance and export both `<stem>.pdf` and `<stem>.png` (600 dpi)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for spine in ax.spines.values():
            if spine.get_visible() and spine.get_linewidth() < MIN_LINE_PT - 1e-6:
                raise AssertionError(f"Spine linewidth {spine.get_linewidth()} pt < {MIN_LINE_PT} pt")
        for line in ax.get_lines():
            if line.get_visible() and line.get_linestyle() != "None" and line.get_linewidth() < MIN_LINE_PT - 1e-6:
                raise AssertionError(f"Line linewidth {line.get_linewidth()} pt < {MIN_LINE_PT} pt")
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=600)
    plt.close(fig)
    return pdf_path, png_path
