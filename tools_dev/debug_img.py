import sys, signal
sys.path.insert(0, "tools_dev")
from drive import start_app, settle, open_page, SAMPLE
from playwright.sync_api import sync_playwright
proc = start_app()
try:
    with sync_playwright() as pw:
        b = pw.chromium.launch(); page = b.new_page(viewport={"width":1280,"height":1000})
        page.on("pageerror", lambda e: print("PAGEERROR", str(e)[:300]))
        open_page(page)
        page.get_by_role("tab", name="Image").click(); settle(page)
        print("forms:", page.locator("[data-testid='stForm']").count())
        page.locator("input[type='file']").first.set_input_files(str(SAMPLE)); settle(page)
        page.locator("[data-testid='stForm']").nth(1).locator("button").first.click(); settle(page)
        text = page.inner_text("body")
        print("has results:", "Transmission results" in text)
        for t in page.locator("[data-testid='stException']").all_inner_texts():
            print("EXC:", t[:600])
        print(text[:500].replace("\n"," | "))
        page.screenshot(path="/downloads/shots/debug-image.png")
        b.close()
finally:
    proc.send_signal(signal.SIGTERM); proc.wait(timeout=10)
