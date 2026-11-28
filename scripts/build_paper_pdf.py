"""Render docs/paper/REPORT.md into a multi-page PDF at docs/paper/REPORT.pdf."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def main() -> None:
    src = Path("docs/paper/REPORT.md").read_text(encoding="utf-8")
    out_pdf = Path("docs/paper/REPORT.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    wrapped: list[str] = []
    for line in src.splitlines():
        if not line.strip():
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(line, width=92))

    lines_per_page = 52
    with PdfPages(out_pdf) as pdf:
        for i in range(0, len(wrapped), lines_per_page):
            chunk = wrapped[i : i + lines_per_page]
            fig, ax = plt.subplots(figsize=(8.27, 11.69))
            ax.axis("off")
            ax.text(0.06, 0.95, "\n".join(chunk), va="top", family="monospace", fontsize=8.5)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
