"""Verify the public UI using a disposable generated grid and no LLM actions."""

import re
import sys
import time
from urllib.parse import urlsplit

from playwright.sync_api import Error, sync_playwright

from check_deployment import MARKER, PUBLIC


def sample_pdf():
    import pymupdf

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((45, 55), "Synthetic materials ledger. This document contains only demonstration data.")
        for i in range(4):
            page.draw_line((40, 90 + 30 * i), (400, 90 + 30 * i))
        for j in range(4):
            page.draw_line((40 + 120 * j, 90), (40 + 120 * j, 180))
        for i, row in enumerate([["Material", "2022", "2023"], ["Paper", "35", "48"], ["Glass", "21", "24"]]):
            for j, value in enumerate(row):
                page.insert_text((48 + 120 * j, 110 + 30 * i), value)
        return pdf.tobytes()


def exercise(frame):
    # Plain text and seven strokes, below the visual threshold. The first
    # question has no referent and must stop before retrieval or generation.
    stage = "upload"
    try:
        frame.locator("input[type=file]").set_input_files(
            {"name": "materials.pdf", "mimeType": "application/pdf", "buffer": sample_pdf()}
        )
        stage = "indexing"
        frame.locator(".dw-ok").first.wait_for(state="attached", timeout=135000)
        box = frame.get_by_placeholder("Ask a question about the selected documents…")
        box.fill("What about 2023?", timeout=135000)
        stage = "clarification"
        frame.locator('[data-testid="stChatInputSubmitButton"]').click(timeout=10000)
        frame.locator('[data-testid="stChatMessage"]').first.wait_for(timeout=15000)
        stage = "clarification response"
        frame.get_by_text("Which subject and document should I use?", exact=True).first.wait_for(timeout=25000)
        stage = "structured projection"
        box.fill("Show a table of Paper and Glass for 2023 and 2022")
        frame.locator('[data-testid="stChatInputSubmitButton"]').click(timeout=10000)
        frame.get_by_text("Copied 4 cells from the source.", exact=False).first.wait_for(timeout=25000)
        print("::notice::Reordered two rows by two years through the structured engine")
        stage = "metadata"
        box.fill("List the document names and page counts in a table.")
        frame.locator('[data-testid="stChatInputSubmitButton"]').click(timeout=10000)
        frame.get_by_text("Document properties from the PDF index.", exact=True).first.wait_for(timeout=25000)
        frame.get_by_text("Download complete table", exact=True).first.wait_for(timeout=10000)
        print("::notice::Document metadata and complete table export rendered")
        stage = "table extraction"
        frame.get_by_role("button", name="Extract Table", exact=True).click()
        frame.get_by_text("Found 1 relevant table(s).", exact=True).first.wait_for(timeout=25000)
        print("::notice::Synthetic PDF indexed, ambiguous question clarified and one table extracted")
        return True
    except Error:
        body = frame.locator("body").inner_text(timeout=3000)
        for label in [
            "Retrieving evidence",
            "sufficient information",
            "Traceback",
            "Processing",
            "processing failed",
            "failed",
            "Select at least one",
            "Request failed",
            "What about 2023?",
            "Which subject",
            "Processing materials.pdf",
            "indexed",
        ]:
            if label in body:
                print(f"::notice::Observed {label}")
        print(f"::warning::Synthetic PDF check failed at {stage}")
        return False
    finally:
        try:
            frame.get_by_role("button", name="✕", exact=True).first.click(timeout=5000)
        except Error:
            pass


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
                        about = frame.get_by_text(MARKER, exact=False).first.inner_text()
                        print("::notice::DocWise rendered Grounding revision 8")
                        for flag in ("local-service", "fastapi", "offline mode", "· live ·"):
                            if flag in about:
                                print(f"::notice::Runtime flag {flag}")
                        return exercise(frame)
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
            ok = verify(browser.new_page(), "http://127.0.0.1:8513" if local else PUBLIC)
        except Error as exc:
            print(f"::warning::Browser could not open the app ({type(exc).__name__})")
            ok = False
        finally:
            browser.close()
        raise SystemExit(0 if ok else 1)
