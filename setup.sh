#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is required"; exit 1; }
python3 -m venv .venv-anpr || { echo "Install venv first: sudo apt install python3-venv"; exit 1; }
.venv-anpr/bin/python -m pip install -r requirements-ocr-secondary.txt
.venv-anpr/bin/python scripts/download_models.py
.venv-anpr/bin/python scripts/verify_models.py
echo "Setup done. Start the app with: ./run.sh"
