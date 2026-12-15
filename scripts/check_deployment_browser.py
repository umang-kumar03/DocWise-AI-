"""Read the public Streamlit UI without account access or document submission."""
import re
import sys
import time
from urllib.parse import urlsplit

from playwright.sync_api import Error, sync_playwright

from check_deployment import MARKER, PUBLIC


def verify(page, url):
    host = urlsplit(url).hostname
    status = page.goto(url, wait_until="domcontentloaded", timeout=60000)
    deadline = time.monotonic() + 100
    states = set()
    while time.monotonic() < deadline:
        for frame in page.frames:
            try:
                if urlsplit(frame.url).hostname != host:
                    states.add("other host frame")
                    continue
                body = frame.locator("body").inner_text(timeout=1500)
                if "About Project" in body:
                    states.add("About Project present")
                    if MARKER not in body:
                        frame.get_by_text("About Project", exact=True).first.click(timeout=2500)
                    frame.get_by_text(MARKER, exact=False).first.wait_for(state="visible", timeout=5000)
                    if urlsplit(page.url).hostname == host:
                        print("::notice::DocWise rendered Grounding revision 2")
                        return True
                for label, pattern in [
                    ("sign-in", r"sign in|log in|continue with github"),
                    ("sleeping", r"asleep|wake up|sleeping"),
                    ("access denied", r"access denied|forbidden|permission|blocked"),
                    ("app error", r"traceback|error running app|exception|application error"),
                    ("starting", r"oven|starting up|booting|loading"),
                    ("connection error", r"connection|disconnected|websocket"),
                    ("DocWise", r"DocWise|upload pdfs"),
                    ("Streamlit", r"streamlit"),
                ]:
                    if re.search(pattern, body, re.I):
                        states.add(label)
            except Error:
                states.add("frame changed or unavailable")
        time.sleep(2)
    code = status.status if status else 0
    print(f"::warning::HTTP {code}, frames={len(page.frames)}, states={sorted(states)}")
    return False


if __name__ == "__main__":
    with sync_playwright() as playwright:
        local = "--local" in sys.argv
        browser = playwright.chromium.launch(executable_path="/usr/bin/chromium" if local else None)
        try:
            ok = verify(browser.new_page(), "http://127.0.0.1:8512" if local else PUBLIC)
        except Error as exc:
            print(f"::warning::Browser could not open the app ({type(exc).__name__})")
            ok = False
        finally:
            browser.close()
        raise SystemExit(0 if ok else 1)
