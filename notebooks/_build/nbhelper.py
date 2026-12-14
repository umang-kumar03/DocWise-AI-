"""Tiny helper to author teaching notebooks: every code cell is preceded by a Hinglish explanation
with the six mandatory sections (Kya / Kyun / Kaise / Input / Output / Role)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


class NB:
    def __init__(self, title: str, intro: str):
        self.nb = nbf.v4.new_notebook()
        self.nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                 "language_info": {"name": "python"}, "colab": {"provenance": []}})
        self.md(f"# {title}\n\n{intro}")

    def md(self, text: str):
        self.nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def step(self, title: str, kya: str, kyun: str, kaise: str, inp: str, out: str, role: str, code: str,
             extra: str = ""):
        body = (f"## {title}\n\n### Kya kar rahe hain?\n{kya}\n\n### Kyun kar rahe hain?\n{kyun}\n\n"
                f"### Kaise kaam karta hai?\n{kaise}\n\n### Input kya hai?\n{inp}\n\n### Output kya milega?\n{out}\n\n"
                f"### Project mein iska role kya hai?\n{role}")
        if extra:
            body += f"\n\n{extra}"
        self.md(body)
        self.nb.cells.append(nbf.v4.new_code_cell(code.strip()))

    def interview(self, qa: list[tuple[str, str]]):
        self.md("### 🎯 Placement interview questions\n\n" + "\n\n".join(f"**Q: {q}**\n\nA: {a}" for q, a in qa))

    def save(self, path: Path):
        nbf.write(self.nb, str(path))


SETUP_CODE = r'''
# Colab + local setup (safe to re-run)
import os, sys, subprocess
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Option 1: upload DocWise_AI_Complete_Project.zip to /content (Files panel) – it is unzipped here.
    if not Path("/content/DocWise-AI").exists() and Path("/content/DocWise_AI_Complete_Project.zip").exists():
        subprocess.run(["unzip", "-q", "/content/DocWise_AI_Complete_Project.zip", "-d", "/content"], check=True)
    PROJECT_ROOT = Path("/content/DocWise-AI")
    if PROJECT_ROOT.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(PROJECT_ROOT / "requirements.txt")], check=True)
else:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("Project root:", PROJECT_ROOT, "| exists:", PROJECT_ROOT.exists(), "| Colab:", IN_COLAB)
'''
