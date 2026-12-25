# Installation and offline operation

The inspected host is Zorin OS 18.2 (Ubuntu noble/Debian family), Python 3.12.3, i7-6500U, 2 physical cores/4 threads, 11,851 MiB RAM. Tesseract 5.3.4 and `amh` data were already installed. The default CPU environment is `.venv-anpr`.

Run from the repository directory:

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-amh
./setup.sh
.venv-anpr/bin/python -m pip check
```

The CPU setup installs `requirements-ocr-secondary.txt`, which includes the app dependencies and CPU inference libraries. Keep CPU and GPU packages in their respective virtual environments.

## NVIDIA CUDA

The production profile targets Linux x86-64 with Python 3.12 and an NVIDIA GPU compatible with CUDA 12.6. Install the system packages above and ensure the driver, CUDA 12.6 libraries and cuDNN 9 are available to the service process. Check the [Paddle GPU setup](https://www.paddleocr.ai/main/en/version3.x/paddlepaddle_installation.html) and [ONNX Runtime CUDA compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) before changing the GPU package versions.

```bash
nvidia-smi
./setup.sh --cuda
./run.sh --cuda
```

Setup creates `.venv-anpr-cuda`, installs PaddlePaddle GPU 3.2.0 from the official cu126 index and ONNX Runtime GPU 1.20.1, then verifies the models and runs the offline smoke test. Both commands default to `anpr.cuda.json`. An existing `ANPR_CONFIG` overrides that path, so ensure any custom profile also specifies `"device": "cuda"`. To select a particular GPU, set `CUDA_VISIBLE_DEVICES` before setup and startup. The app uses the first visible device.

The scene detector and FastPlateOCR request CUDA as the first ONNX provider. Unsupported operators may use CPU. PaddleOCR uses `gpu:0`. A failed CUDA session or Paddle GPU warm-up leaves the worker unready. Check `/api/recognition-status` and the server log before sending traffic. OpenCV preprocessing remains on CPU. This profile uses the shared OCR pipeline for uploads and gates. The optional upload-only Ultralytics reader requires its own weights and dependencies and is excluded from this environment.

## Offline verification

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

Run the application:

```bash
./run.sh
```

Default binding remains `127.0.0.1:8000`; camera configuration still comes from `camera.env` and `cameras.json`. Initial warm-up is visible at `/api/recognition-status`; uploads receive HTTP 503 until ready. Use a second port for evaluation if the existing server is already running: `PORT=8001 ./run.sh` (this also starts configured listeners, so avoid running two capture instances against the same capture directory).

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
.venv-anpr/bin/python scripts/benchmark_ocr.py --engine combined --input dataset/benchmark-crops --output reports/combined
.venv-anpr/bin/python scripts/benchmark_ocr.py --labels dataset/annotations/test.csv --engine combined --output reports/labeled-test
.venv-anpr/bin/python scripts/benchmark_restoration.py dataset/benchmark-crops
```

For other folders use `--glob '*.jpg'`; default glob selects `*-plate.jpg`. Label-based evaluation refuses empty or unverified transcriptions. Use `--repeat 100` for a longer direct inference memory/latency run. Reports contain CSV and JSON, with missing accuracy fields explicitly null.

Sources checked for interfaces: [FastPlateOCR model zoo](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/), [PaddleOCR 3.3.1 recognition API](https://www.paddleocr.ai/v3.3.1/en/version3.x/module_usage/text_recognition.html), [CPU Paddle installation](https://www.paddleocr.ai/v3.3.1/en/quick_start.html), [ONNX Runtime Python](https://onnxruntime.ai/docs/api/python/api_summary.html), [OpenCV super-resolution](https://docs.opencv.org/4.x/d5/d29/tutorial_dnn_superres_upscale_image_single.html), [Tesseract](https://github.com/tesseract-ocr/tesseract).
