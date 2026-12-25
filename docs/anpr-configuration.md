# Configuration

`anpr.json` is read through `ANPR_CONFIG` or its repository default. Start the application with `./run.sh`. The local OCR worker starts automatically. Restart after changing models, global thread counts or mode. Per-camera keys under `cameras` use IDs from `cameras.json`; RTSP uses `rtsp`.

Recommended for the inspected i7-6500U, two physical cores/four threads, 11.6 GiB RAM:

| Setting | Default | Meaning |
|---|---:|---|
| device | cpu | cpu or cuda, shared across cameras |
| mode | balanced | fast/balanced/accuracy |
| inference_threads | 1 | Shared ONNX/Paddle threads; allowed 1–2 |
| max_queue_size | 20 | Pending plate jobs; bounded rejection on overflow |
| queue_max_age_seconds | 3 | Drop stale work; independent of inference budget |
| max_processing_time_ms | 1000 | Hard per-job worker limit after startup |
| max_variants | 3 | Quality-dependent upper bound, at most 4 |
| padding | 0.08 | Detector crop padding, clipped to scene |
| clahe_clip | 2 | CLAHE with 8×8 tiles |
| sharpness_reference | 250 | Per-camera Laplacian normalization heuristic |
| max_crop_pixels | 524288 | Bound crop memory and processing |
| secondary_enabled | true | Lazy object reuse; service warms enabled engines |
| amharic_enabled | false | Tesseract amh in accuracy mode only |
| super_resolution_enabled | false | Keep disabled until labeled improvement |
| best_frames / max_buffer_size | 3 / 10 | RTSP selection/buffer bounds |
| observation_window_ms | 800 | RTSP crop observation window |
| calibration_file | null | No automatic acceptance without reviewed calibration |

`fast` uses one original crop and primary OCR. `balanced` permits geometry/adaptive candidates and conditional secondary recognition. `accuracy` allows a larger configured variant budget and optional Amharic; set `max_variants: 4` and a measured larger time allowance if necessary. Existing clean-image early exit requires both a strong raw primary score and a verified format. Without verified definitions, balanced mode conservatively seeks a second opinion.

The CUDA profile uses accuracy mode, up to five frames per passage, a two-second budget per frame, and up to four alternative serial crops in a single PaddleOCR batch with the primary crop. Serial crops from one frame still count as one vote. A split vote can resolve to an observed serial with two usable reads, a unique lead and a majority at each character position. Strong conflicting reads still block matching, subject to the existing repeated-edge exception.

Under memory pressure (less than 1 GiB available), or above 85% CPU use in CPU mode, the worker limits retries and preserves enabled serial extraction. Metadata reports `workload_reduced`. This does not relax acceptance thresholds; a changed pipeline fingerprint invalidates calibration.

Status: `GET /api/recognition-status` reports readiness, backlog, drops, timeouts, loaded/missing models and worker memory. Initial model warm-up has a 45-second startup guard, separate from per-plate latency. A hard timeout forces review/unreadable and restarts the worker; restarting repeatedly indicates an unsuitable time budget/model.

Set `ANPR_REVIEW_TOKEN` outside source control to enable authenticated correction writes. The UI requests it when an operator saves a correction and does not persist it. Existing read-only pages/camera credentials are unchanged. Deployment still binds to loopback by default. Store feedback and its source images under the same access and retention controls; export skips expired crops. No retention policy was present, so no images are deleted automatically.
