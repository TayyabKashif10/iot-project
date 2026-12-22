#!/usr/bin/env bash
# Creates .venv, installs pinned dependencies and checks the SUMO install.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || "${PYTHON:-python3}" -m venv .venv
bin=.venv/bin; [ -d .venv/Scripts ] && bin=.venv/Scripts
"$bin/python" -m pip install --disable-pip-version-check -r requirements.lock
"$bin/python" -m pip install --disable-pip-version-check --no-deps -e .
"$bin/python" scripts/check_sumo.py
echo "Ready. Try: $bin/v2v demo intersection"
