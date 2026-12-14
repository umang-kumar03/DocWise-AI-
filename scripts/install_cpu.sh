#!/usr/bin/env bash
# Linux x86-64, Python 3.12. Run from the repository root.
set -eu
python -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.venv/bin/python -m pip install -c constraints-cloud.txt -r requirements-dev.txt
.venv/bin/python -m pip check
