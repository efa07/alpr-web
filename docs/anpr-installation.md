# Installation and offline operation

The inspected host is Zorin OS 18.2 (Ubuntu noble/Debian family), Python 3.12.3, i7-6500U, 2 physical cores/4 threads, 11,851 MiB RAM. Tesseract 5.3.4 and `amh` data were already installed. The application remains CPU-only. The upgraded environment is `.venv-anpr`; the original tracked `.venv` was restored for rollback.

Run from the repository directory:

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-amh
./setup.sh
.venv-anpr/bin/python -m pip install -r requirements-ocr-secondary.txt
.venv-anpr/bin/python -m pip check
```

`requirements.txt` pins the minimal runtime; `requirements-ocr-secondary.txt` adds CPU PaddleOCR/PaddlePaddle. `requirements-lock.txt` records the tested complete environment. Do not install CUDA or `paddlepaddle-gpu`. PaddleX requires `opencv-contrib-python==4.10.0.84`; only one OpenCV wheel should own `cv2`. Do not combine it with `opencv-python-headless` in the new environment. The original `.venv` is untouched by these commands.

Models are already provisioned locally on this workstation. On a fresh deployment with the checked-in manifest:

```bash
.venv-anpr/bin/python scripts/download_models.py
.venv-anpr/bin/python scripts/verify_models.py
.venv-anpr/bin/python scripts/offline_smoke.py
```

The downloader runs only when explicitly invoked. It checks pinned SHA256, bounds downloads, and handles the official Paddle archive. Runtime never calls model hubs. Initial FastPlateOCR/YOLO files were copied from the user's pre-existing cache and pinned; those hashes detect drift but are **not upstream-signed attestations**. Paddle and FSRCNN were explicitly downloaded from the verified upstream documentation/reference repository and then pinned. Source URLs, local paths, hashes, vocabulary and input/output metadata are in `models/manifest.json`. File contents are excluded from Git. Keep this reviewed manifest with your offline deployment backup.

If reusing an existing FastPlateOCR cache:

```bash
.venv-anpr/bin/python scripts/install_models.py --cache "$HOME/.cache/fast-plate-ocr"
```

Do not repin hashes merely to bypass a mismatch. Investigate the source or intentional model replacement. `offline_smoke.py` prohibits outbound socket connections while exercising FastPlateOCR, Paddle, the existing detector, Amharic and blank-image rejection.

Run the existing application with the upgrade enabled:

```bash
ANPR_ENABLED=1 ./run.sh
```

Default binding remains `127.0.0.1:8000`; camera configuration still comes from `camera.env` and `cameras.json`. No running production process was restarted during implementation. The shipped feature flag remains off pending camera-image validation. Initial warm-up is visible at `/api/recognition-status`; uploads receive HTTP 503 until ready. Use a second port for evaluation if the existing server is already running: `PORT=8001 ANPR_ENABLED=1 ./run.sh` (this also starts configured listeners, so avoid running two capture instances against the same capture directory).

Single crop or folder (JSON lines output):

```bash
.venv-anpr/bin/python scripts/recognize.py path/to/plate.jpg
.venv-anpr/bin/python scripts/recognize.py path/to/crops --mode accuracy --amharic
curl -F file=@path/to/plate.jpg 'http://127.0.0.1:8000/api/recognize?cropped=true'
curl -F file=@path/to/scene.jpg 'http://127.0.0.1:8000/api/recognize?cropped=false'
```

No image files are uploaded by setup, recognition, benchmark or training-preparation tools. `curl` above sends to the local application only. The direct folder CLI is sequential and reports cooperative budget overruns; the application supervisor enforces hard time limits.

Verification and benchmarks:

```bash
.venv-anpr/bin/python -m unittest discover -v
.venv-anpr/bin/python scripts/offline_smoke.py
.venv-anpr/bin/python scripts/stress_ocr.py --events 300
.venv-anpr/bin/python scripts/benchmark_ocr.py --engine legacy --input dataset/benchmark-crops --output reports/legacy
.venv-anpr/bin/python scripts/benchmark_ocr.py --engine combined --input dataset/benchmark-crops --output reports/combined
.venv-anpr/bin/python scripts/benchmark_ocr.py --labels dataset/annotations/test.csv --engine combined --output reports/labeled-test
.venv-anpr/bin/python scripts/benchmark_restoration.py dataset/benchmark-crops
```

For other folders use `--glob '*.jpg'`; default glob selects `*-plate.jpg`. Label-based evaluation refuses empty or unverified transcriptions. Use `--repeat 100` for a longer direct inference memory/latency run. Reports contain CSV and JSON, with missing accuracy fields explicitly null.

Sources checked for interfaces: [FastPlateOCR model zoo](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/), [PaddleOCR 3.3.1 recognition API](https://www.paddleocr.ai/v3.3.1/en/version3.x/module_usage/text_recognition.html), [CPU Paddle installation](https://www.paddleocr.ai/v3.3.1/en/quick_start.html), [ONNX Runtime Python](https://onnxruntime.ai/docs/api/python/api_summary.html), [OpenCV super-resolution](https://docs.opencv.org/4.x/d5/d29/tutorial_dnn_superres_upscale_image_single.html), [Tesseract](https://github.com/tesseract-ocr/tesseract).
