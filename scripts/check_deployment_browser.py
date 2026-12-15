"""Verify the public Streamlit build via the rendered UI, without account access."""
import re
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

from check_deployment import MARKER, PUBLIC


def run():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        try:
            page.goto(PUBLIC, wait_until="domcontentloaded", timeout=60000)
            about = page.get_by_text("About Project", exact=True)
            about.wait_for(state="visible", timeout=90000)
            if urlsplit(page.url).hostname != urlsplit(PUBLIC).hostname:
                raise RuntimeError("unexpected host")
            about.click()
            page.get_by_text(MARKER, exact=False).wait_for(state="visible", timeout=15000)
            print("::notice::Public DocWise app rendered Grounding revision 2")
            return True
        except Exception as error:
            # Never log browser content, cookies, redirect URLs or traceback details.
            body = page.locator("body").inner_text(timeout=5000)
            state = "unrecognized landing page"
            for label, pattern in [
                ("sign-in required", r"sign in|log in|continue with github"),
                ("sleeping", r"asleep|wake up|sleeping"),
                ("access denied", r"access denied|forbidden|permission"),
                ("app error", r"traceback|error running app|exception|application error"),
                ("starting", r"oven|starting up|booting"),
                ("DocWise visible without expected marker", r"DocWise|About Project"),
            ]:
                if re.search(pattern, body, re.I):
                    state = label
                    break
            same_host = urlsplit(page.url).hostname == urlsplit(PUBLIC).hostname
            print(f"::warning::Public app check failed ({type(error).__name__}, expected host={same_host}, {state})")
            return False
        finally:
            browser.close()


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
