# Troubleshooting and rollback

- **HTTP 503 at startup:** the OCR worker is warming models. Check `/api/recognition-status`; allow several seconds. Missing/corrupt files appear as degraded model status. Run model verification and the offline smoke test. Do not repeatedly download at application startup.
- **Unreadable/review required:** inspect the original crop, framing, exposure and character size. All current heuristic decisions require review. No Ethiopian format definitions or validated calibration artifact are enabled. Strong neural scores do not establish complete identity correctness.
- **Wrong letters or regional text missing:** the global primary cannot represent Ethiopic characters. Use accuracy mode plus optional Amharic recognition for raw text evidence, or prepare a verified script-specific model. Do not alter the Latin vocabulary on pretrained weights.
- **Queue drops:** six simultaneous sources can queue work even with sub-350-ms per-image processing. Reduce redundant camera event rate, select better frames, or use fast mode per camera. Do not add six model workers on this two-core CPU. Acceptance standards remain unchanged.
- **Hard timeout:** the supervisor discards the result and restarts the process. Cold model loading is separated from the per-event limit. Frequent restarts mean the configured mode/budget is unsuitable; examine single-image and queue-inclusive measurements separately.
- **OpenCV import failure:** avoid overlapping OpenCV wheels. In `.venv-anpr`, install the pinned contrib wheel; system `libgl1`/`libglib2.0-0` are required by that distribution. The old `.venv` remains available.
- **Paddle unavailable:** the primary path continues and metadata contains the failure. Verify the pinned CPU package, local `models/paddle` files and checksum manifest. Set `secondary_enabled: false` to explicitly disable it. No document orientation/server detection models are used.
- **FSRCNN unavailable:** keep `super_resolution_enabled: false`. The installed model is 2×; setting 3× without a matching manifest/model fails safely. The current benchmark proves latency only, not an accuracy benefit.
- **Amharic unavailable:** check `tesseract --list-langs`; install `tesseract-ocr-amh`. Amharic is optional and uses a short-lived Tesseract executable, not a Python interpreter per plate. It is disabled in the normal real-time path.
- **Review save denied:** configure `ANPR_REVIEW_TOKEN` outside Git and restart. The UI asks for operator credentials. No existing authentication was removed; this repository originally had no operator login framework.
- **No camera metadata on old captures:** the feature enriches newly received crops. Use the folder recognition CLI to evaluate historical images; it does not rewrite existing records automatically.
- **ASGI tests stall inside a restricted sandbox:** a local cross-thread event-loop wakeup stalled in this execution sandbox. The same mocked-camera HTTP test passed outside it. Run the full suite normally on the host; no camera or internet connection is needed for the unit/API suite.

## Rollback

Stop the upgraded application using its normal process/service controls, then:

```bash
ANPR_ENABLED=0 ANPR_VENV=.venv ./run.sh
```

This selects the restored original Python environment and original OCR path. The compatible additive API fields, original crop preservation and Unicode-safe display remain in the code. For an exact UI/code rollback, restore the changed source files from your version-control revision after preserving any subsequent local edits. No database reset or capture deletion is needed. Existing camera records and new metadata coexist; legacy code ignores sidecars. New runtime dependencies can remain in `.venv-anpr` without affecting `.venv`.

Files modified in the original application: `app.py`, `camera.py`, `dahua_events.py`, `plate_image.py`, `static/app.js`, `static/index.html`, `requirements.txt`, `setup.sh`, `run.sh`, `README.md`. New implementation lives in `anpr/`, tooling in `scripts/`, tests in `tests/`, model metadata in `models/`, documentation in `docs/`, and measurements in `reports/`. Existing capture files and the supplied archive were preserved.

## Remaining validation work

Human review of dataset transcriptions and authoritative Ethiopian format definitions remain blockers to a trustworthy accuracy claim. Real per-region, per-category, nighttime, glare, severe blur, multi-line and mixed-script accuracy; calibrated false-acceptance rate; multi-frame accuracy gains; quantization/OpenVINO accuracy; custom FastPlateOCR fine-tuning/export; and long-duration production soak remain pending. The finite load test is not proof of indefinite leak freedom. Fine-tuning wrappers are prepared but were not executed without verified labels and matching training checkpoints.

The application has no barrier-control code. New `NEEDS_REVIEW`/`UNREADABLE` decisions must not be treated as authorization if a downstream system is later connected. The legacy feature flag restores the original behavior and its original limitations.
