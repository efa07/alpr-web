# Plate preprocessing

The Dahua listener saves the original camera crop and, when local OCR is enabled, queues its decoded image in the OCR worker. In RTSP mode, the worker receives selected frames from the tracked plate. The image reader submits crops through the same worker. The new preprocessor runs on those in-memory crops before local FastPlateOCR or PaddleOCR. Gate matching uses exact agreement between high-scoring local serial crops. The serial can omit a region or category, so this match alone does not verify the vehicle identity.

`anpr.preprocessing.PlatePreprocessor.process(image)` accepts a BGR uint8 array. It returns the original, the rectified full plate, the grayscale serial crop, the OCR-ready image, candidate geometry, layout, confidence scores, fallback and timing. Missing outputs are `None`. Confidence scores describe geometric evidence and image quality. PaddleOCR's confidence remains a separate model score. In production, the app stores only result metadata and keeps the existing original capture.

## Algorithm

- A bounded thumbnail supplies Otsu, high-brightness, adaptive-threshold and Canny masks. Morphological closing joins small border breaks. Convex hulls, polygon approximation and rotated rectangles generate candidate boundaries.
- Area, agreement with the hull, brightness, contrast with the exterior and border edge support rank proposals. Contact with the image boundary is penalized. Text evidence from warped candidates helps distinguish a reflective plate from vehicle trim.
- Convex corners define the perspective warp on the original input pixels, with dimensions derived from opposite edge lengths. A rotated rectangle or the original image is available when corner evidence is weak.
- Connected components from two threshold styles are scored using height, relative stroke width, density, baseline consistency, horizontal spacing and alignment. Compact top rows and smaller side markings are outside the dominant serial region. Small circular markings are downweighted using size and row agreement, so circular digits within the serial can remain.
- The serial crop retains grayscale image pixels with safe padding. Minor baseline tilt is corrected on an expanded canvas. Uneven exposure, noise and low resolution can trigger gamma correction, CLAHE, mild denoising or bounded interpolation. Optional retry candidates include alternate bounds, original serial pixels, CLAHE, adaptive threshold and Otsu. Long plates can also get a second crop excluding a small right-side marking, or a wider crop covering two overlapping rows with different endpoints. Compact plates get a padded lower row. Balanced mode can skip retries for clean reads. Accuracy mode batches the configured alternatives and ranks the observed strings using confidence, support across variants, glyph count and serial shape.
- PaddleOCR evaluates the serial image within the existing deadline. Candidate text is reported under `registration_crop_read`. FastPlateOCR and the full plate pipeline remain available. Ambiguity remains subject to review and an uncertain serial does not participate in full-identity fusion or visit matching.

## Enable and tune

Use the existing runtime dependencies, OpenCV and NumPy. The serial OCR uses PaddleOCR on the configured device.

```bash
./setup.sh
./run.sh
```

Set `preprocessing_enabled` in `anpr.json` to toggle the new stage in balanced or accuracy mode. Fast mode uses the existing fast route. Set `secondary_enabled` to enable the PaddleOCR serial read. The captured photo dialog includes **Rectified plate** and **Serial crop** previews.

Use `preprocessing_options` globally or in a camera override. Start with the defaults and compare original and extracted images before changing thresholds.

| Option | Default | Effect |
|---|---:|---|
| `detection_width` | 384 | Maximum thumbnail side for boundary detection |
| `max_boundaries` | 3 | Maximum shortlisted distinct quadrilaterals |
| `min_plate_area` | 0.065 | Minimum relative plate area in the supplied image |
| `min_boundary_score` | 0.46 | Minimum boundary evidence to rectify |
| `min_row_score` | 0.61 | Minimum evidence to emit a serial crop |
| `min_relative_height` | 0.24 | Smallest candidate glyph relative to the plate |
| `min_row_components` | 3 | Minimum spatial evidence for a row |
| `max_gap_heights` | 0.90 | Widest gap between glyphs in units of glyph height |
| `target_glyph_height` | 34 | Target pixel size for small glyphs |
| `max_alternatives` | 2 | Maximum additional serial OCR attempts |
| `enhancement_enabled` | true | Enable pixel enhancement and threshold variants |
| `illumination_normalization` | false | Optional light-background normalization |
| `denoise_method` | bilateral | Bilateral, gaussian or none |
| `upscale_interpolation` | cubic | Cubic or lanczos |
| `morphology` | none | Optional open or close on thresholded retries |

Poor separation, clipped endpoints, isolated reflections and touching or fragmented glyphs can still yield uncertain crops. Detected groups are geometric hypotheses, with no classification of Amharic characters and no assumptions about a fixed serial length. Heavily clipped or occluded boundaries may fall back to a rotated rectangle or the original evidence. There is no independent line-based reconstruction for missing edges. Full-page scenes should still go through the existing detector. Debugging does not save files in the normal worker path.

## Evaluation and debug output

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-anpr/bin/python -B \
  scripts/evaluate_preprocessing.py /home/server/Pictures/pp{1,2,3,4}.jpg \
  --labels /path/to/manually-transcribed-labels.json --output /tmp/plate-check --debug
```

The optional label file maps input filenames to manually transcribed serials. The debug switch writes the original, grayscale thumbnail, binary mask, edges, boundary overlay, rectified plate, component overlay, raw serial crop, ready image and contact sheet. Green indicates selected components, red excluded components, blue the boundary and yellow uncertain components. The evaluator compares PaddleOCR on the original image, rectified full plate, first serial crop and final ranked serial. The ranked result measures one frame before gate voting and eligibility checks.

| Set | Readable labels | Original exact / CER | Full rectified exact / CER | Serial exact / CER | Mean / P95 preprocessing |
|---|---:|---|---|---|---|
| Four development images | 4 | 0/4 / 91.3% | 1/4 / 17.4% | 4/4 / 0% | 17.4 / 21.6 ms |
| Separate saved captures | 6 of 8 | 0/6 / 38.9% | 1/6 / 19.4% | 6/6 / 0% | 22.7 / 30.9 ms |

One OpenCV thread was used on the i7-6500U. The runs produced boundaries and serial crops for 4/4 development images and 8/8 separate images, with zero fallback outcomes in those runs. Two separate frames were visually ambiguous and excluded from correctness scoring. There were no visible serial character omissions in the ten scored crops. These are small local samples, with no population-level estimate of incorrect character removal or full plate identity accuracy. A preprocessing-only process peaked at approximately 63 MiB RSS, up from 54 MiB after loading OpenCV and the images. The benchmark process including PaddleOCR peaked at 435–438 MiB RSS.

The persistent app worker returned `10591`, `C61748`, `C80791` and `A50650` on the four development images, with about 223–321 ms total processing per image after warm-up. The full automated suite passed 65 tests, including five new preprocessing tests. No production camera reconnection or database migration was needed.
