# Ethiopian plate reader

The app records Dahua gate events, reads plate images with local OCR, and pairs entry and exit reads to calculate how long a vehicle stayed.

## Run on this machine

From the project directory:

```bash
./run.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Click **Read an image** to try a photo. The OCR worker takes a few seconds to load its models. Stop the server with **Ctrl+C**. To change the port, run `PORT=8080 ./run.sh`.

## Set up on a fresh Linux installation

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-amh
./setup.sh
./run.sh
```

Setup creates `.venv-anpr`, installs the CPU dependencies, and downloads and verifies the pinned models. After setup, recognition runs offline. See [installation and model checks](docs/anpr-installation.md).

## NVIDIA GPU production setup

On a Linux CUDA host, install the system packages above and follow the [GPU prerequisites](docs/anpr-installation.md#nvidia-cuda). Then run

```bash
./setup.sh --cuda
./run.sh --cuda
```

This uses a separate environment and [accuracy profile](anpr.cuda.json). Check `/api/recognition-status` for `"device": "cuda"`, `"ready": true` and both `fastplate` and `paddle` loaded. The default `./run.sh` keeps the local CPU configuration. Restart the server to apply changes.

## Cameras and vehicle visits

Dahua HTTP event capture is the default. Set camera URLs, entry or exit directions, and password variable names in `cameras.json`. Store the passwords in `camera.env` and restrict access with `chmod 600 camera.env`. Use `cameras.example.json` as a template and `CAMERAS_FILE` to select a different configuration. The app also supports a single event camera using `CAM_IP`, `CAM_USER`, and `CAM_PASS` when there is no camera file.

Dahua supplies capture events, direction and plate images. The app ignores the camera's plate text and displays its own OCR results. Gate OCR picks the clearest supporting photo for the accepted serial. For example, two clear reads of `C2121` can outvote one `C21211` with a repeated trailing digit. Exit matching first checks the full serial against open visits. For simple letter-prefix serials with at least four digits, it then checks for the same digits or one inserted or missing digit with the same prefix. A unique best candidate closes the visit. A tie stays in **Unmatched exits** for review.

The app associates event images on the same camera stream using an event ID if present, or a single unambiguous recent event. A dedicated entry or exit camera can also take a fresh gate snapshot when triggered by an event. That snapshot is treated as a live gate observation, since the camera cannot guarantee it shows the vehicle in the preceding event. When a dedicated gate supplies a regular full-frame JPEG, the local detector crops it only if it finds one plate. Notifications without usable images are omitted from the capture list. Set `"snapshot_on_event": false` on a camera if it already sends suitable images in the event stream.

The app groups frames by camera event ID or matching plate images from the same gate and direction. It saves one photo and one plate result as soon as two clear frames give the same high-confidence read. When the early evidence is weak or conflicting, it keeps collecting for up to 20 seconds from the first image. Later frames from a saved passage are grouped with that capture. A passage with no reliable read produces no saved capture or visit. Parking durations use the original gate timestamp.

SQLite merges repeat reads of the same plate at the same gate and in the same direction within 30 seconds. A recorded passage in the opposite direction starts a separate visit. A clearer photo with the same confirmed plate can replace the saved photo without creating another dashboard row or SQLite read. If the OCR worker connection closes, the app retries the same image once in the background. The dashboard reads capture activity and visits from SQLite. A partial exit match shows both the observed exit serial and the matched entrance serial.

On first access the app migrates existing history into the new schema. The `entrance` and `exit` tables link each gate photo to its accepted plate and timestamp in `visit_reads`. The `visits` table pairs arrivals and departures, and `other_captures` holds activity without a gate direction. Capture images and OCR metadata are under `captures/`. On entry, the app saves the plate and entry time in `captures-data/local-visits.sqlite3`. On exit, it closes the matching open visit and shows the elapsed time in **Vehicle activity** and **Vehicle visits**. Exits without a matching open visit appear under **Unmatched exits**.

For single-camera live video, set `CAPTURE_MODE=rtsp` and `CAMERA_URL` in `camera.env`. Use **Draw capture line** in the live view to save a capture when a plate crosses it. Both camera modes use the same local recognition pipeline.

To enable operator corrections, set `ANPR_REVIEW_TOKEN` in your shell or private `camera.env`. The app asks for that value when you click **Correct**. A verified gate serial updates the SQLite visit history using the original capture time, including earlier unmatched exits that now have a matching entry.

## Verify or tune

```bash
.venv-anpr/bin/python -B -m unittest discover -v
.venv-anpr/bin/python -B scripts/offline_smoke.py
```

[Preprocessing and camera tuning](docs/anpr-preprocessing.md) · [Configuration](docs/anpr-configuration.md) · [Benchmarks](docs/anpr-benchmark-results.md) · [Ethiopian model training results](docs/ethiopian-character-training-results.md)


## Ethiopian YOLO26 for uploads

The legacy upload reader is selected in `anpr.json`. The optional Ethiopian
YOLO26 reader uses the locally trained checkpoint at
`models/ethiopian-yolo/best.pt` and the project-root `plate_reader.py`.
The selected upload model loads once per server process at startup.
Uploads can be plate crops or full scenes. Full scenes still use the existing
plate detector before reading the crops. The upload page shows `code region number`
and marks missing parts or scores below `upload_yolo_review_threshold` for manual
review. The default threshold is 0.75, applied to the weakest character score.

For a fresh CPU-only setup, install the CPU wheels for PyTorch and torchvision
in `.venv-anpr` before running the requirements installation to avoid pulling
GPU wheels.

To switch uploads back, set `"upload_engine": "legacy"` in `anpr.json` and
restart the app with `./run.sh`. Set it back to `"ethiopian-yolo"` and restart
to enable the new reader again after copying the backed-up `best.pt` to
`models/ethiopian-yolo/best.pt`. The original configuration, source files, and
weights are in the timestamped `backup/` directory.

Camera events continue through the existing background OCR and SQLite visit
workflow. Using YOLO26 at the gates would require integrating it into that worker
and validating multi-frame agreement and stable plate identities against gate
crops before using its reads to match visits.
