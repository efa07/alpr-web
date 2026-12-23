> A CPU character detector has been trained on the Ethiopian YOLO v1 and v3 archives. See [training results](docs/ethiopian-character-training-results.md).

> **CPU-only Ethiopian OCR upgrade:** implementation and offline models are available behind `ANPR_ENABLED=1`. Use `ANPR_ENABLED=1 ./run.sh`; the upgraded dependencies are isolated in `.venv-anpr`. Start with [installation](docs/anpr-installation.md), [architecture](docs/anpr-architecture.md), [measured benchmarks](docs/anpr-benchmark-results.md), and [limitations/rollback](docs/anpr-troubleshooting.md). Automatic acceptance remains disabled until labeled validation. The original engine remains available with `ANPR_ENABLED=0 ANPR_VENV=.venv ./run.sh`.

# Plate reader

See [plate preprocessing](docs/anpr-preprocessing.md) for serial extraction, tuning and measured OCR comparisons.

Needs Linux (x86_64), Python 3.11 to 3.13, and internet for setup and first start.

## Set up (once)
    sudo apt update && sudo apt install -y python3 python3-venv unzip
    unzip alpr-web.zip
    cd alpr-web
    ./setup.sh

## Run
    ./run.sh

Open http://localhost:8000. Stop with Ctrl+C. The first uploaded-image read downloads OCR models if they are not already cached.

## Vehicle visits

In Dahua event mode, open **Vehicle visits** on the dashboard. An entry camera read creates an open visit. An exit read with the same full plate closes the visit and shows its stay duration. Exit reads without a matching open visit appear separately. Use the plate crop buttons to compare the entry and exit images when available.

The log uses the camera-reported plate, including letters, with case and whitespace normalized. It starts with new events after deployment and saves to `captures-data/visits.sqlite3`, outside the image directory served by the app. Existing records stay in the capture log. Matching also works when the local OCR upgrade is disabled.

The counts measure agreement between camera reads. Unmatched exits can also result from missing entry events or vehicles that were already inside when tracking began. Use the source crops to verify suspected OCR errors.

## Problems
- "Permission denied": run `bash setup.sh`, then `bash run.sh`.
- Port 8000 in use: `PORT=8080 ./run.sh`
- A half-finished setup: `rm -rf .venv && ./setup.sh`

## Camera events (default)
This app now uses the Dahua HTTP event workflow from `ANPR-Testing` by default.
It listens for camera ANPR events without opening RTSP video feeds. Plate numbers
come from the camera's recognition result and are displayed as digits only.
Uploaded images can still be read with the local OCR model.

Your existing `CAM_IP`, `CAM_USER`, and `CAM_PASS` in `camera.env` configure the
first camera automatically. Start with `./run.sh`, or restart a running instance
and refresh the browser. The page shows each camera's connection status.
Configure ANPR/vehicle detection and capture lines in the camera's own settings;
the app's drawn line applies only to the optional RTSP mode.

Images arriving in the event stream are matched to plate events using the full
camera plate text within 10 seconds, in either arrival order. If an event lacks
an image, the app requests `/cgi-bin/snapshot.cgi`. It extracts and straightens
the embedded plate crop using the firmware-specific format from `ANPR-Testing`.
Unsupported or unmatched snapshots leave the record visible without a photo;
full-scene snapshots are not substituted for plate crops. Camera readings do not
have an invented OCR confidence percentage.

New records are stored atomically in `captures/events/`, and plate JPEGs in
`captures/`. Existing captures remain visible. Duplicate events from the same
camera and full plate text are merged for 15 seconds. Image matching and duplicate
handling are isolated per camera. Timestamps for new events are receipt times in
GMT+3. Listeners reconnect after failures; there is no historical event replay
while the app is stopped or disconnected.

### Six cameras
`cameras.json` contains the six configured gates listed below. Edit it to change
addresses or credentials. `cameras.example.json` is a template for other setups.
Each camera needs a unique `id`, an HTTP(S)
Dahua event `url`, a `user`, and a `password_env` naming its password variable.
The current six cameras share `CAM_PASS`. For separate passwords, change each
camera's `password_env` and add those variables to `camera.env`, for example:
```
CAM_1_PASS='your-first-camera-password'
CAM_2_PASS='your-second-camera-password'
```
Continue through `CAM_6_PASS`, then restart. The example file alone does not
activate additional cameras. `CAMERAS_FILE` can select another configuration
file. Keep passwords in `camera.env`, not in URLs. Use `chmod 600 camera.env`.

### Dependencies and tests
For an existing installation, install the new dependencies with:
```
.venv/bin/pip install -r requirements.txt
```
Run checks without connecting to cameras:
```
.venv/bin/python -B -m unittest test_camera test_trigger test_dahua_events
```

## Optional live-video mode
Set `CAPTURE_MODE=rtsp` in `camera.env` and restart to restore the previous
single-camera live view, local OCR and drawn capture line. The settings below
apply only to that mode. Use `CAPTURE_MODE=events` to switch back.

Put your camera login in `camera.env`, then `chmod 600 camera.env` and `./run.sh`.
Captures are saved in `captures/`.

Camera captures wait until the plate is at least 120 pixels wide in the original
frame, then collect readings for at least 2 seconds. Among up to 15 eligible
frames from the last 6 seconds, the digits must agree at least 5 times and in at
least 70% of readings. Reads below 75% OCR confidence and blurry crops are ignored.
The sharpest matching plate image is saved, with the mean OCR confidence of
matching readings (this is not a measured probability of correctness).
Letters are ignored when comparing and saving plate numbers.

Optional settings in `camera.env`:
```
MIN_PLATE_WIDTH=120
CAPTURE_WAIT=2
MIN_CONF=0.75
READS_NEEDED=5
MIN_AGREEMENT=0.7
MIN_SHARPNESS=80
PLATE_DIGITS=0
```
Increase `MIN_PLATE_WIDTH` to require a closer car. Increase `CAPTURE_WAIT` to
observe it longer. Restart the app after changing these settings. A car that
never meets these requirements will not be captured. These settings need tuning
for your camera resolution and vehicle speed. Set `PLATE_DIGITS=5` only if all
plates should have exactly five digits; leave it at zero for variable lengths.
Sharpness uses variance of the Laplacian on crops resized to 120 pixels wide;
raise the threshold to reject more blur, or set it to zero to disable this filter.
The reader selects the largest plate per frame and resets votes when boxes no
longer overlap sufficiently or readings stop for two seconds. This reduces mixing
cars but does not track multiple cars independently. Repeated OCR mistakes are
still possible, especially with tilted plates or extra text near the digits.
# alpr-web

## Capture at a line
Restart the app after updating, refresh the page, and click **Draw capture line**.
Click or tap two endpoints on the live camera image. The yellow line is saved
immediately and persists across restarts. Place it where plates are close and
readable. **Remove line** restores automatic capture.

In line mode, the center of the largest detected plate must cross the drawn
segment in either direction. The first processed frame beyond the line is saved,
including its plate crop. OCR uses the preceding eligible readings and the usual
agreement rules, but does not wait two seconds after crossing. If there is not
enough agreement, OCR reads the crossing crop directly. A result with at least
85% OCR confidence (or `MIN_CONF`, if higher) is shown as a **Single-image reading**;
`PLATE_DIGITS` still applies. This fallback does not require five previous frames
or the minimum plate width. If direct OCR is also uncertain, the image is saved
as **Unreadable**. Single-image readings have not been confirmed across frames.
A small dead band
reduces jitter, and one crossing is allowed per continuous plate observation.

This tracks the plate, not the vehicle bumper. A plate must be detected on both
sides; missed detections, fast movement, occlusion, or multiple cars can cause
missed or duplicate events. Position the line across a single lane. The camera
and inference frame rate determine how close the saved frame is to the line.

### Configured gates and dashboard
`cameras.json` now configures these six cameras using the existing `CAM_PASS`
variable and the `admin` login:

| Address | Display name | Movement |
| --- | --- | --- |
| 192.168.18.15 | East Entrance 1 | Entry |
| 192.168.18.20 | West Entrance 2 | Entry |
| 192.168.18.16 | East Exit 1 | Exit |
| 192.168.18.21 | West Entrance 1 | Entry |
| 192.168.18.22 | West Exit 1 | Exit |
| 192.168.18.23 | East Exit 2 | Exit |

A camera's configured `direction` takes precedence over lane-based direction.
If a camera's credentials change, set its `user` and `password_env` individually.
Restart after configuration changes.

The dashboard shows connection status for each gate and the latest 100 captures.
Select a camera card or the camera dropdown, filter entries/exits, or search a
plate number. Summary counts describe these recent records, not all-time totals.
Click a plate thumbnail for a larger photo; **Read an image** opens the upload
reader. When the server cannot be reached, camera statuses are marked unknown
and the last capture list stays visible.
