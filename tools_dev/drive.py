"""Dev helper: run the dashboard in a real browser, screenshot it, tear it down.

Not part of the app. Usage (project venv active, from the repo root):

    python tools_dev/drive.py text
    python tools_dev/drive.py image
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

PORT = 8599
URL = f"http://127.0.0.1:{PORT}"
OUT = Path("/downloads/shots")
SAMPLE = Path("/tmp/sample-photo.png")
SAMPLE_TEXT = "information theory shows how a message survives a noisy channel"


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def start_app() -> subprocess.Popen:
    if not _port_free(PORT):
        raise SystemExit(f"port {PORT} already in use")
    env = dict(os.environ, STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
         "--server.headless", "true", "--server.fileWatcherType", "none"],
        cwd=str(Path(__file__).resolve().parents[1]), env=env,
        stdout=open("/tmp/streamlit.log", "wb"), stderr=subprocess.STDOUT,
    )
    deadline = time.time() + 60
    while time.time() < deadline:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", PORT)) == 0:
                return proc
        if proc.poll() is not None:
            raise SystemExit("streamlit exited: see /tmp/streamlit.log")
        time.sleep(0.3)
    raise SystemExit("streamlit did not open its port")


def settle(page: Page, timeout: float = 60.0) -> None:
    page.wait_for_timeout(800)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not page.locator("[data-testid='stStatusWidget']").count():
            page.wait_for_timeout(350)
            if not page.locator("[data-testid='stStatusWidget']").count():
                return
        page.wait_for_timeout(250)
    raise SystemExit("page stayed busy")


def open_page(page: Page) -> None:
    page.goto(URL, wait_until="domcontentloaded")
    page.wait_for_selector("h1", timeout=60000)
    settle(page)


def shot(page: Page, name: str, locator=None, full: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    if locator is not None:
        locator.screenshot(path=str(path))
    else:
        page.screenshot(path=str(path), full_page=full)
    print("saved", path)


def section(page: Page, key: str):
    return page.locator(f".st-key-{key}")


def shot_sections(page: Page, keys, prefix: str) -> None:
    page.wait_for_selector(f".st-key-{keys[0]}", timeout=240000)
    settle(page, timeout=240)
    for index, key in enumerate(keys, start=1):
        target = section(page, key)
        if not target.count():
            print("missing section", key)
            continue
        shot(page, f"{prefix}-{index:02d}-{key.replace('_', '-')}", locator=target.first)


def set_text(page: Page, value: str) -> None:
    area = page.locator("textarea").first
    area.click()
    area.fill(value)
    page.keyboard.press("Tab")
    settle(page)


def click_run(page: Page, which: int = 0) -> None:
    form = page.locator("[data-testid='stForm']").nth(which)
    form.get_by_role("button", name="Run transmission").click()
    settle(page, timeout=180)


TEXT_SECTIONS = [
    "text_input_summary", "text_frequency", "text_shannon_fano", "text_huffman",
    "text_bitstreams", "text_hamming_encode", "text_channel", "text_hamming_decode",
    "text_hamming_84", "text_source_decode", "text_reconstruction",
]

IMAGE_SECTIONS = [
    "image_original", "image_planes", "image_block_picker", "image_block_values", "image_dct",
    "image_quantisation", "image_zigzag", "image_dc", "image_runs", "image_huffman",
    "image_bitstream", "image_round_trip", "image_hamming_encode", "image_channel",
    "image_decoding", "image_reconstruction",
]


def scenario_text(page: Page) -> None:
    open_page(page)
    shot(page, "text-00-input")
    set_text(page, SAMPLE_TEXT)
    click_run(page, 0)
    shot_sections(page, TEXT_SECTIONS, "text")


def scenario_image(page: Page) -> None:
    open_page(page)
    page.get_by_role("tab", name="Image").click()
    settle(page)
    shot(page, "image-00-input")
    page.locator("[data-testid='stFileUploaderDropzoneInput']").first.set_input_files(str(SAMPLE))
    page.wait_for_timeout(4000)
    settle(page)
    click_run(page, 1)
    shot_sections(page, IMAGE_SECTIONS, "image")


def scenario_zoom(page: Page) -> None:
    open_page(page)
    page.get_by_role("tab", name="Image").click()
    settle(page)
    page.locator("[data-testid='stFileUploaderDropzoneInput']").first.set_input_files(str(SAMPLE))
    page.wait_for_timeout(4000)
    settle(page)
    click_run(page, 1)
    first = page.locator(".zoomwrap input").first
    first.click(force=True)
    page.wait_for_timeout(900)
    shot(page, "zoom-open")
    first.click(force=True)
    page.wait_for_timeout(500)


SCENARIOS = {"text": scenario_text, "image": scenario_image, "zoom": scenario_zoom}


def main(names: list[str]) -> None:
    proc = start_app()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 1100}, device_scale_factor=2)
            page.on("pageerror", lambda err: print("pageerror:", str(err)[:500]))
            for name in names:
                SCENARIOS[name](page)
            browser.close()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main(sys.argv[1:] or ["text"])
