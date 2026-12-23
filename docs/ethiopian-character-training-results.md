# Ethiopian character detector training

Both ZIPs were used for a 30-epoch CPU training run with PaddlePaddle 3.2.0. The model learns character and category box detections from the 32 classes in the supplied archives. A spatial decoder can propose a registration string from detected glyphs. The dataset has generic labels for some glyphs, which limits what the model can transcribe.

The archives contain two image versions for each of 253 source names. Both versions were kept in the same split. Exact byte matches and shared unordered glyph signatures were grouped conservatively, and the original test assignments from either archive took precedence over validation or train assignments. There were 228 training images from 114 source groups, 152 validation images from 76 groups and 126 test images from 63 groups. This controls known overlap. Vehicle-level independence remains unverified.

The best validation checkpoint was epoch 24. On held-out images, the character detector matched 284 of 1,276 labeled boxes at IoU 0.50 with the correct class, for **22.8% precision, 22.3% recall and 22.5% F1**. On the 122 images where a reference string could be reconstructed from the annotation boxes, the new model matched 2 strings and the current FastPlateOCR model matched 18. The approximate reference uses the dominant aligned run of labeled glyphs. Full plate identity and verified registration accuracy remain unmeasured. The exports depict related versions of each image, so the 126 observations should not be treated as independent.

| CPU runtime | Exact matches against box-derived reference | P50 | P95 |
|---|---:|---:|---:|
| Ethiopian character detector | 2 / 122 | 3.62 ms | 4.82 ms |
| Current FastPlateOCR | 18 / 122 | 41.32 ms | 45.39 ms |

The existing primary remains the default. The exported model occupies approximately 275 KiB and is installed locally under `models/ethiopian-characters/`. Its registered files are checksum-verified. Set `ethiopian_characters_enabled` to `true` in `anpr.json` for an opt-in review candidate in balanced or accuracy mode. Candidate agreement involving this experimental model is excluded from automatic acceptance.

Reproduce training, installation and the held-out comparison from the repository root:

```bash
.venv-anpr/bin/python -m pip install -r requirements-ocr-secondary.txt
OPENBLAS_NUM_THREADS=1 .venv-anpr/bin/python scripts/train_ethiopian_characters.py \
  'Ethiopian plate nuber.v1i.yolo26.zip' 'Ethiopian plate nuber.v3i.yolo26.zip'
.venv-anpr/bin/python scripts/install_ethiopian_characters.py training-output/ethiopian-characters
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-anpr/bin/python scripts/evaluate_ethiopian_characters.py \
  'Ethiopian plate nuber.v1i.yolo26.zip' 'Ethiopian plate nuber.v3i.yolo26.zip'
```

Training metrics and split membership are in `reports/ethiopian-character-training.json`. Inference measurements are in `reports/ethiopian-character-inference.json`. The checkpoint is under `training-output/ethiopian-characters/`. The image data and trained binaries stay local. The archive metadata identifies both source versions as CC BY 4.0. [Dataset v1](https://universe.roboflow.com/alpnr/ethiopian-plate-nuber/dataset/1), [Dataset v3](https://universe.roboflow.com/alpnr/ethiopian-plate-nuber/dataset/3).
