"""Run the test suite and write docs/test_report.md from the JUnit XML (counts are never typed by hand).
Usage: python scripts/write_test_report.py"""
import datetime as dt
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
xml = Path("/tmp/docwise_junit.xml")
t0 = dt.datetime.now()
proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"],
                      cwd=ROOT, capture_output=True, text=True)
root = ET.parse(xml).getroot()
suite = root if root.tag == "testsuite" else root.find("testsuite")
cases = []
for c in suite.iter("testcase"):
    status = "passed"
    if c.find("failure") is not None or c.find("error") is not None:
        status = "failed"
    elif c.find("skipped") is not None:
        status = "skipped (" + (c.find("skipped").get("message") or "")[:80] + ")"
    cases.append((c.get("classname"), c.get("name"), status, float(c.get("time", 0))))
n = len(cases)
passed = sum(s == "passed" for *_, s, _ in cases)
failed = sum(s == "failed" for *_, s, _ in cases)
skipped = n - passed - failed
lines = ["# Test execution report", "",
         f"Generated {t0:%Y-%m-%d %H:%M} by `scripts/write_test_report.py` (Python {platform.python_version()}, CPU only, "
         f"GEMINI_API_KEY {'set' if os.environ.get('GEMINI_API_KEY') else 'NOT set'}).", "",
         f"**Executed: {n} · Passed: {passed} · Failed: {failed} · Skipped: {skipped}** (wall time {float(suite.get('time', 0)):.0f} s)", "",
         "The LLM is mocked (scripted responses) in all non-live tests: they verify routing, retrieval, gating, citation handling, "
         "calculator integration, API and UI wiring — **not** live Gemini answer quality. Live tests are skipped without a key.", "",
         "| Test module | Test | Result | s |", "|---|---|---|---|"]
lines += [f"| {m} | {t} | {s} | {d:.1f} |" for m, t, s, d in cases]
lines += ["", "Command: `python -m pytest -q`", ""]
(ROOT / "docs" / "test_report.md").write_text("\n".join(lines))
print(proc.stdout[-1500:])
print(f"executed={n} passed={passed} failed={failed} skipped={skipped}")
