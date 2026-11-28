"""Capture 4 Playwright screenshots of the running ECHO-SAR workbench at 1440x900."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-gpu"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto("http://127.0.0.1:3000", wait_until="networkidle")
        page.wait_for_timeout(1200)

        # 1. workbench_swipe.png (default swipe view)
        page.screenshot(path=str(out_dir / "workbench_swipe.png"))

        # 2. workbench_compare.png (switch to Side-by-Side + scroll to comparison table)
        page.get_by_role("button", name="Side-by-Side").click()
        page.wait_for_timeout(800)
        page.locator("text=Algorithm Comparison").scroll_into_view_if_needed()
        page.screenshot(path=str(out_dir / "workbench_compare.png"))

        # 3. workbench_uncertainty.png (click first uncertain region in Review Uncertain Areas)
        page.get_by_role("button", name="Swipe").click()
        page.locator("text=Braided Channel Edge").click()
        page.wait_for_timeout(500)
        page.screenshot(path=str(out_dir / "workbench_uncertainty.png"))

        # 4. workbench_export.png (run detection job -> wait for SUCCEEDED -> export links visible)
        page.get_by_role("button", name="Run Detection").click()
        page.wait_for_selector("text=Download Flood Polygons (GeoJSON)", timeout=15000)
        page.wait_for_timeout(400)
        page.screenshot(path=str(out_dir / "workbench_export.png"))

        browser.close()

    for name in (
        "workbench_swipe.png",
        "workbench_compare.png",
        "workbench_uncertainty.png",
        "workbench_export.png",
    ):
        p_out = out_dir / name
        print(f"Captured {p_out} ({p_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
