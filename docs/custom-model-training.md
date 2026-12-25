# Custom Ethiopian OCR preparation

A lightweight character detector was trained on both YOLO archives. Its held-out scores and reproduction commands are in [the two-archive training report](ethiopian-character-training-results.md). The FastPlateOCR fine-tuning workflow below remains available for verified transcriptions. Production inference supports CPU and NVIDIA CUDA. The provided archive contains 253 images (228 train, 25 test, no usable validation split), 32 character/category classes and 2,499 boxes. Its `data.yaml` appears twice; the import reads its actual class mapping and validates each annotation. The generic `-` and `None` classes, mixed-script identifiers, rotated images, and multiple text regions prevent blindly reconstructing a complete identity by sorting character boxes.

Import the actual supplied format:

```bash
.venv-anpr/bin/python scripts/import_yolo_dataset.py 'Ethiopian plate nuber.v3i.yolo26.zip'
```

Review `dataset/review.csv` alongside its image files and annotation boxes. `proposal` is explicitly unverified x-order text, **not ground truth**. Fill `text` with the intended complete transcription, optional registration/region/category fields, `layout`, camera/date, `vehicle_id` and `event_id`. Set `verified=true` only after an operator checks the image. Avoid including illegible characters or treating region letters as registration characters. Prepare separate region/registration crops where reliable annotated boundaries permit it; preserve label provenance. The importer never treats category class IDs as literal registration digits.

Group-aware preparation and stats:

```bash
.venv-anpr/bin/python scripts/prepare_dataset.py dataset/review.csv
.venv-anpr/bin/python scripts/generate_training_config.py dataset/review.csv
.venv-anpr/bin/python scripts/augment_dataset.py dataset/annotations/train.csv
```

Preparation unions shared events, known vehicle identities, augmentation filename groups and identical image hashes before deterministic 70/15/15 splits. Train/validation/test CSVs preserve metadata. `*-fastplate.csv` uses the actual upstream `image_path,plate_text` schema with paths relative to the CSV. Missing vehicle/event relationships cannot be recovered automatically from filenames; inspect camera/date generalization and possible leakage before training. Keep an additional independent calibration split and never tune on the final test set.

Augmentation operates only on verified training rows and retains their event and split identifiers. Implemented modest motion/defocus blur, JPEG artifacts, low resolution, noise, low light, exposure, rotation and shadow. Inspect whether augmented characters remain legible. Rain, occlusion, dirt and realistic glare synthesis are not enabled without label-preserving validation.

Use FastPlateOCR 1.1.0's documented Keras training framework in a **separate training environment**. A matching upstream `.keras`/weights checkpoint and architecture YAML are required; the inference `.onnx` file is not a fine-tuning checkpoint. Get compatible architecture/checkpoint assets from the [official model zoo](https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/) and use the [training interface](https://ankandrew.github.io/fast-plate-ocr/latest/training/cli/train/). No large training dependencies were installed into production.

```bash
python3 -m venv .venv-train
.venv-train/bin/python -m pip install 'fast-plate-ocr[train]==1.1.0'
.venv-train/bin/python scripts/train_ethiopian_model.py \
  --train dataset/annotations/train-fastplate.csv \
  --validation dataset/annotations/validation-fastplate.csv \
  --model-config path/to/matching-model-config.yaml \
  --plate-config training/plate_config.yaml --weights path/to/matching-checkpoint.weights.h5
```

The wrapper validates labels, prints the command, and only trains when `--execute` is explicitly supplied. The training backend and its dependencies must be installed in that separate environment as documented upstream. External GPU training is optional and never required for inference. Changing vocabulary or maximum slots requires compatible output heads/checkpoint adaptation; do not simply relabel an existing ONNX output alphabet. No automatic partial weight-transfer implementation is claimed here.

Export a trained artifact with upstream numerical export validation enabled:

```bash
.venv-train/bin/python scripts/export_onnx.py path/to/model.keras \
  --plate-config training/plate_config.yaml --output models/custom_ethiopian
```

The runtime requires a `uint8` NHWC input with the matching plate configuration. Use a new manifest entry with reviewed SHA256 for both ONNX and config, set `primary_model` to that entry, restart, run model smoke tests and the same held-out benchmark, and compare false acceptance, registration accuracy, script coverage and CPU latency before enabling. Do not deploy a model solely because training loss improved. Quantization/OpenVINO experiments must pass the same checks; neither is enabled.

Operator feedback:

```bash
.venv-anpr/bin/python scripts/export_feedback.py --output dataset/corrections.csv
.venv-anpr/bin/python scripts/prepare_dataset.py dataset/corrections.csv --output dataset/correction-annotations
```

The UI's Correct action requires `ANPR_REVIEW_TOKEN`. Corrections are append-only records under `captures/feedback`; they never silently alter camera evidence, retrain, or deploy a model. Export uses the latest verified correction per capture and excludes images already removed by retention.

Calibration: `scripts/calibrate_confidence.py` consumes CSV with `event_id,verified,split,ranking_score,exact_complete`, where `split=calibration`. It writes a non-deployable candidate by default. Evaluate on a separate labeled test split, attach a validation report, inspect false-acceptance confidence intervals, and explicitly approve a release artifact. Runtime additionally requires matching model/config fingerprint, at least 200 held-out events, valid observed format, completeness, original-image support, engine/frame agreement and adequate ambiguity margin. No such artifact is currently enabled.
