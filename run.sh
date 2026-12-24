#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[ -x ".venv-anpr/bin/python" ] || { echo "Run ./setup.sh first"; exit 1; }
if [ -f camera.env ]; then set -a; . ./camera.env; set +a; fi
exec ".venv-anpr/bin/python" -m uvicorn app:app --host 127.0.0.1 --port "${PORT:-8000}"
