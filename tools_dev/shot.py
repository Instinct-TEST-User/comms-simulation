"""Dev helper: drive the Streamlit dashboard in a real browser and screenshot it.

Not part of the app. Run with the project venv active, from the repo root:

    python tools_dev/shot.py baseline
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8501"
OUT = Path("/downloads/shots")


def wait_ready(page, timeout=90):
    page.goto(URL, wait_until="domcontentloaded")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if page.locator("[data-testid='stAppViewContainer']").count():
            text = page.inner_text("body")
            if "Information Theory" in text:
                time.sleep(2.0)
                return
        time.sleep(0.4)
    raise SystemExit("app did not render")


def main(name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=2)
        wait_ready(page)
        page.screenshot(path=str(OUT / f"{name}-01-top.png"), full_page=False)
        page.screenshot(path=str(OUT / f"{name}-full.png"), full_page=True)
        print("tabs:", [t.inner_text() for t in page.locator("[data-testid='stTab']").all()])
        print("height:", page.evaluate("document.body.scrollHeight"))
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "shot")
