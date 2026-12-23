# Ethiopian ANPR upgrade

## Repository findings

The application is a small Python 3.12/FastAPI service with a vanilla JavaScript frontend. There is no relational database, authentication framework, registered-vehicle database, access-control decision, or barrier-control integration in this repository. Durable records are JSON files under `captures/events` and RTSP JSONL records. No database migration was needed.

Six configured Dahua HTTP event listeners decode camera event text, match snapshots by **camera plus full camera-reported plate identity**, deduplicate for 15 seconds, and write dedicated plate JPEGs. Snapshot matching expires after ten seconds. The old default event path never invokes local OCR. Its displayed digits are camera predictions, not evaluated OCR ground truth.

The alternative RTSP path reads a latest-frame buffer, detects with YOLOv9-t-384, performs FastPlateOCR XS inference, selects the largest detection, and accumulates short-lived votes before line crossing or automatic capture. Existing geometry, capture-line endpoints, camera authentication and movement direction remain intact. The upload endpoint runs detection then OCR, falling back to whole-image OCR. The original engine already reused models; per-request model construction was **not** the root cause here.

Observed weaknesses:

- Python capture logic and JavaScript removed all nonnumeric characters, losing identity information.
- Event mode trusted camera OCR without running a local second opinion.
- The snapshot extractor could replace/recompress the original crop during rectification.
- Existing RTSP crops had no padding; votes retained up to 15 entire scene arrays.
- OCR confidence was presented without calibration, with no review decision or supported format definitions.
- The cached global recognizer has Latin/digit vocabulary, ten slots and no Ethiopian region label. It does not support Ethiopic script.
- No human-verified OCR test set or authoritative plate-format configuration was present.

## Implemented flow

`anpr.json`/`ANPR_ENABLED` controls the new path. It remains opt-in until local validation. Original bytes and camera identities are retained. Local results are additive `local_recognition` metadata; uncertain readings never replace camera identities or grant physical access.

HTTP events enqueue decoded plate crops and immediately resume listening. One persistent CPU inference process serves all cameras through a bounded supervisor queue. Models warm once; runtime loads only checksum-verified local files. A native inference overrun terminates and restarts the worker. Queue age, overflow and failures are visible in metadata/status. The process is deliberately isolated for a hard deadline; it is not a network microservice.

The worker assesses image quality, retains the original, optionally rectifies reliable corners, produces a small adaptive variant set, invokes FastPlateOCR and conditionally Paddle recognition-only, segments conservative two-row layouts, optionally invokes Amharic Tesseract and FSRCNN, validates configured formats, and ranks candidates. Distinct engine/frame observations are separated from correlated variants. Isotonic calibration is optional and bound to model/config fingerprints; no calibration artifact is enabled.

RTSP uses the existing capture thread and detector, buffers at most ten crops per track, selects up to three, and submits them together. Multi-detection ambiguity resets tracking; conservative IoU and size continuity are heuristics, not a guarantee of vehicle identity through occlusions. A selected crop may precede the saved crossing scene, which remains the actual crossing frame. Independent HTTP event IDs are not combined based on OCR strings.

## Components

- `anpr/config.py`: validated global/per-camera settings.
- `anpr/recognition/imaging.py`: padded crops, quality, conservative geometry, layout and enhancement.
- `engines.py`, `model_manager.py`: CPU OCR, optional Amharic/SR, cached local artifacts.
- `validation.py`, `plate_formats.json`: Unicode normalization and reviewed positional constraints.
- `fusion.py`, `calibration.py`: separate raw confidence and heuristic score, guarded acceptance.
- `consensus.py`: bounded quality selection and independent frame voting.
- `anpr/service.py`: bounded queue, persistent process, hard deadline, shutdown, overload reduction.
- `anpr/integration.py`, `anpr/rtsp.py`: existing event/video integration.
- `anpr/feedback.py`: optional authenticated operator corrections; never automatic retraining.

The direct Python pipeline checks deadlines between native calls. **Only the service supervisor enforces a hard deadline**. Offline batch benchmarks intentionally measure full work without killing the process.

## Deliberate limits

Quality scores are initial heuristics, not universal camera thresholds. Perspective, character-height and JPEG-artifact metrics remain null where reliable measurement is unavailable. No blind deconvolution, invented script classifier, speculative plate formats, quantized production model or OpenVINO deployment was added. Those need labels/measurements. Multi-line splitting is conservative; arbitrary region/category segmentation and 90-degree orientation recognition are not solved by a whitespace split. Review those samples.
