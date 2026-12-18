"""Reusable check: import a .excalidraw file into live excalidraw.com and
screenshot it, by mocking the File System Access API (Playwright's native
file-chooser event doesn't fire for showOpenFilePicker-based imports).
Usage: python check_excalidraw.py <file.excalidraw> <output.png>
"""
import sys
import json
from playwright.sync_api import sync_playwright

src_file, out_png = sys.argv[1], sys.argv[2]

with open(src_file, encoding="utf-8") as f:
    content = f.read()

init_script = """
(() => {
  const fileContent = %s;
  window.showOpenFilePicker = async () => {
    const file = new File([fileContent], %s, { type: 'application/json' });
    const handle = { kind: 'file', name: %s, getFile: async () => file };
    return [handle];
  };
})();
""" % (json.dumps(content), json.dumps(src_file), json.dumps(src_file))

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1700, "height": 1150})
    page.add_init_script(init_script)
    errors = []
    page.on("console", lambda msg: errors.append(f"{msg.type}: {msg.text}") if msg.type == "error" else None)
    page.goto("https://excalidraw.com", timeout=30000, wait_until="networkidle")
    page.wait_for_timeout(1000)
    page.locator("button.welcome-screen-menu-item", has_text="Open").click()
    page.wait_for_timeout(2000)
    page.keyboard.press("Shift+1")
    page.wait_for_timeout(500)
    page.screenshot(path=out_png)
    print("errors:", errors[:20])
    browser.close()
