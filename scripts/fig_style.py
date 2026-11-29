"""Shared colorblind-safe matplotlib style and PNG/SVG size-constrained exporter for M19."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1A202C",
    "gray": "#718096",
}

MAX_WIDTH_PX = 1600
MAX_BYTES = 500_000


def apply_v2_style() -> None:
    """Apply shared publication-grade matplotlib style (>=12pt fonts, white background)."""
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 12,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def optimize_png(path: Path, *, max_width: int = MAX_WIDTH_PX, max_bytes: int = MAX_BYTES) -> None:
    """Ensure PNG is <= max_width px wide and <= max_bytes via downscale/quantization."""
    img = Image.open(path)
    if img.width > max_width:
        new_h = max(1, int(round(img.height * (max_width / img.width))))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        img.save(path, format="PNG", optimize=True)

    if path.stat().st_size > max_bytes:
        # Quantize to 256-color adaptive palette (preserving crisp text/plots under 500 KB)
        q_img = img.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        q_img.save(path, format="PNG", optimize=True)

    # If still > max_bytes, downscale progressively
    scale = 0.85
    while path.stat().st_size > max_bytes and img.width > 640:
        w = int(img.width * scale)
        h = int(img.height * scale)
        resized = img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB").quantize(
            colors=192, method=Image.Quantize.MEDIANCUT
        )
        resized.save(path, format="PNG", optimize=True)
        scale *= 0.85


def save_figure(
    fig: matplotlib.figure.Figure,
    out_png: Path,
    *,
    save_svg: bool = True,
    dpi: int = 200,
) -> None:
    """Save figure as optimized PNG (<=1600px, <500KB) and optional vector SVG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    if save_svg:
        fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    optimize_png(out_png)
