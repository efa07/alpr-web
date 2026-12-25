#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -f camera.env ]; then set -a; . ./camera.env; set +a; fi
case "${1:-}" in
    "") python_bin=.venv-anpr/bin/python ;;
    --cuda)
        python_bin=.venv-anpr-cuda/bin/python
        export ANPR_CONFIG="${ANPR_CONFIG:-anpr.cuda.json}"
        ;;
    *) echo "Usage: ./run.sh [--cuda]" >&2; exit 2 ;;
esac
[ -x "$python_bin" ] || { echo "Run ./setup.sh ${1:-} first"; exit 1; }
exec "$python_bin" -m uvicorn app:app --host 127.0.0.1 --port "${PORT:-8000}"
