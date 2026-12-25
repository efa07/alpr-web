#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is required"; exit 1; }
case "${1:-}" in
    "") env_dir=.venv-anpr; requirements=requirements-ocr-secondary.txt ;;
    --cuda) env_dir=.venv-anpr-cuda; requirements=requirements-cuda.txt ;;
    *) echo "Usage: ./setup.sh [--cuda]" >&2; exit 2 ;;
esac
python3 -m venv "$env_dir" || { echo "Install venv first: sudo apt install python3-venv"; exit 1; }
python_bin="$env_dir/bin/python"
if [[ ${1:-} == --cuda ]]; then
    export ANPR_CONFIG="${ANPR_CONFIG:-anpr.cuda.json}"
    "$python_bin" -m pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
fi
"$python_bin" -m pip install -r "$requirements"
"$python_bin" scripts/download_models.py
"$python_bin" scripts/verify_models.py
if [[ ${1:-} == --cuda ]]; then
    "$python_bin" scripts/offline_smoke.py
fi
echo "Setup done. Start the app with ./run.sh ${1:-}"
