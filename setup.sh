#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is required"; exit 1; }
ANPR_VENV="${ANPR_VENV:-.venv-anpr}"
python3 -m venv "$ANPR_VENV" || { echo "Install venv first: sudo apt install python3-venv"; exit 1; }
"$ANPR_VENV/bin/python" -m pip install --upgrade pip
"$ANPR_VENV/bin/python" -m pip install -r requirements.txt
echo "Setup done. Start the app with: ./run.sh"
