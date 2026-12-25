"""Export optional debug images and measure the existing OCR before and after cropping."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import resource

from anpr.config import load_config
from anpr.recognition.pipeline import RecognitionPipeline
from scripts.benchmark_ocr import distance


def comparison(images):
    canvas = np.full((380, 930, 3), 238, np.uint8)
    for idx, (title, image) in enumerate(images.items()):
        col, row = idx % 3, idx // 3
        x, y = col*310, row*190
        cv2.putText(canvas, title.replace('_', ' '), (x+10, y+23), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (30, 30, 30), 1, cv2.LINE_AA)
        if image is None:
            continue
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        h, w = image.shape[:2]
        scale = min(290/w, 150/h)
        preview = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))))
        canvas[y+31:y+31+preview.shape[0], x+10:x+10+preview.shape[1]] = preview
    return canvas


def clean(text):
    return ''.join(text.upper().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--labels', type=Path, help='JSON mapping from filename to independently transcribed serial')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=10)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    labels = json.loads(args.labels.read_text()) if args.labels else {}
    cv2.setNumThreads(1)
    config = load_config()
    pipeline = RecognitionPipeline(config)
    worker = pipeline.preprocessor
    engine = pipeline.secondary
    engine.recognize(np.full((40, 120, 3), 180, np.uint8))
    args.output.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot read {path}')
        for _ in range(args.repetitions):
            start = perf_counter()
            result = worker.process(image)
            times.append((perf_counter()-start)*1000)
        before = clean(engine.recognize(image).text)
        rectified = result.rectified_plate
        complete = clean(engine.recognize(rectified).text) if rectified is not None else None
        output = result.ocr_ready_image
        after = clean(engine.recognize(cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)).text) if output is not None else None
        ranked = pipeline._read_registration(result, perf_counter()+config.max_processing_time_ms/1000) if output is not None else None
        rows.append({'file': path.name, 'expected': labels.get(path.name), 'original_ocr': before,
                     'ranked_serial': ranked['text'] if ranked else None, 'registration_crop_read': ranked,
                     'rectified_ocr': complete, 'serial_ocr': after, **result.metadata()})
        if args.debug:
            result = worker.process(image, debug=True)
            folder = args.output / path.stem
            folder.mkdir(exist_ok=True)
            for i, (name, content) in enumerate(result.debug_images.items(), 1):
                cv2.imwrite(str(folder/f'{i:02d}_{name}.png'), content)
            keys = ('original', 'plate_boundary', 'rectified_plate', 'groups', 'serial_original', 'ocr_ready')
            cv2.imwrite(str(folder/'comparison.png'),
                        comparison({key: result.debug_images.get(key) for key in keys}))
    verified = [row for row in rows if row['expected']]
    metrics = {}
    if verified:
        for name in ('original_ocr', 'rectified_ocr', 'serial_ocr', 'ranked_serial'):
            metrics[name] = {
                'exact': sum(row[name] == row['expected'] for row in verified),
                'cer': sum(distance(row[name] or '', row['expected']) for row in verified) /
                       sum(len(row['expected']) for row in verified),
            }
    report = {'device': config.device, 'mode': config.mode,
              'images': len(rows), 'labeled_images': len(verified), 'preprocessing_runs': len(times),
              'mean_ms': float(np.mean(times)), 'p95_ms': float(np.percentile(times, 95)),
              'peak_process_rss_mib_including_paddle': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              'plate_boundaries_found': sum(bool(row['plate_corners']) for row in rows),
              'serial_crops_returned': sum(row['serial_ocr'] is not None for row in rows),
              'fallbacks': sum(row['fallback_used'] != 'none' for row in rows),
              'ocr_metrics': metrics, 'results': rows}
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
