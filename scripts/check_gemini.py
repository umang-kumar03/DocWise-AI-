"""Verify that GEMINI_API_KEY works with the configured model (one tiny text call + one tiny image call).
Usage: GEMINI_API_KEY=... python scripts/check_gemini.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docwise.generation.llm import get_llm  # noqa: E402

try:
    llm = get_llm("gemini")
except Exception as e:
    sys.exit(f"Gemini not configured: {e}")
r = llm.generate("Reply with the single word OK.", max_output_tokens=10)
if r.text.strip().upper() != "OK":
    sys.exit("Unexpected text response")
print("text call:", repr(r.text.strip()), f"model={r.model} in={r.input_tokens} out={r.output_tokens} {r.latency_ms:.0f} ms")
import pymupdf  # noqa: E402
doc = pymupdf.open(); page = doc.new_page(width=200, height=100); page.insert_text((20, 50), "Revenue 240", fontsize=18)
png = page.get_pixmap(dpi=72).tobytes("png")
r = llm.generate("What number is written in the image? Reply with the number only.", images=[png], max_output_tokens=10)
if r.text.strip() != "240":
    sys.exit("Image number was not read correctly")
print("image call:", repr(r.text.strip()))
