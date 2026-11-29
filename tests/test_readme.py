"""Quality-gate tests for M19 data-driven README.md, figures, Mermaid, links, and claims."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image


def test_readme_size_and_metrics_sync() -> None:
    """README.md must be < 60 KB and match key metrics from readme_metrics.json."""
    readme = Path("README.md")
    assert readme.exists()
    txt = readme.read_text(encoding="utf-8")
    assert len(txt.encode("utf-8")) < 60_000

    m = json.loads(Path("docs/results/readme_metrics.json").read_text(encoding="utf-8"))
    assert str(m["m10"]["by_tag"]["static_db+none"]["event_iou_mean"]) in txt
    assert str(m["m14"]["e28_agg"]["kshot"]["mean_cov"]) in txt
    assert str(m["m15"]["e32_fp_red"]) in txt
    assert str(m["m17"]["ranking"]["gbdt"]) in txt


def test_readme_images_alt_text_and_size_limits() -> None:
    """All images in README must exist, have descriptive alt text, <=1600px, <500KB PNG, <25MB total."""
    txt = Path("README.md").read_text(encoding="utf-8")
    imgs = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", txt)
    assert len(imgs) >= 10
    for alt, target in imgs:
        if target.startswith("http"):
            continue
        assert len(alt.strip()) >= 10, f"Missing/short alt text for {target}"
        p = Path(target)
        assert p.exists(), f"Broken image link: {target}"
        if p.suffix == ".png":
            assert p.stat().st_size <= 500_000, f"PNG exceeds 500 KB: {p} ({p.stat().st_size})"
            im = Image.open(p)
            assert im.width <= 1600, f"PNG exceeds 1600 px wide: {p} ({im.width})"

    total_bytes = sum(p.stat().st_size for p in Path("docs/figures").iterdir() if p.is_file())
    assert total_bytes < 25 * 1024 * 1024


def test_readme_local_links_and_mermaid() -> None:
    """All local markdown links must resolve and Mermaid blocks must be syntactically valid."""
    txt = Path("README.md").read_text(encoding="utf-8")
    # Remove image links before checking normal links
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", txt)
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", cleaned)
    for target in links:
        if target.startswith("http") or target.startswith("#"):
            continue
        path_only = target.split("#", 1)[0]
        assert Path(path_only).exists(), f"Broken link in README.md: {target}"

    mermaid_blocks = re.findall(r"```mermaid\n(.*?)```", txt, flags=re.DOTALL)
    assert len(mermaid_blocks) >= 1
    for blk in mermaid_blocks:
        lines = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()]
        assert lines[0].startswith(("flowchart ", "graph ", "sequenceDiagram"))
        assert blk.count("[") == blk.count("]")
        assert blk.count('"') % 2 == 0


def test_readme_has_no_unsupported_claims() -> None:
    """CLAIMS.md must have zero UNSUPPORTED entries appearing in README.md."""
    m = json.loads(Path("docs/results/readme_metrics.json").read_text(encoding="utf-8"))
    txt = Path("README.md").read_text(encoding="utf-8")
    for c in m["claims"]:
        if c["status"] == "UNSUPPORTED":
            assert c["claim"] not in txt
