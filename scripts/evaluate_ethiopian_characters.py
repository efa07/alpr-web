"""Benchmark the exported detector and existing OCR against the held-out boxes."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from anpr.config import Config
from anpr.recognition.engines import FastPlateEngine
from anpr.recognition.ethiopian_characters import EthiopianCharacterEngine, registration
from anpr.recognition.model_manager import ModelManager
from scripts.train_ethiopian_characters import load_archives, split_samples


def evaluate(archives, output):
    cv2.setNumThreads(1)
    data, labels = load_archives(archives)
    held_out = split_samples(data, labels)['test']
    manager = ModelManager(Config())
    engines = {'ethiopian-characters': EthiopianCharacterEngine(manager), 'fastplateocr': FastPlateEngine(manager)}
    results = {}
    for name, engine in engines.items():
        engine.recognize(held_out[0]['image'])
        latencies = []
        correct, eligible, returned = 0, 0, 0
        for sample in held_out:
            image = sample['image']
            target = [(labels[label], 1., box) for label, box in sample['boxes']]
            reference, _ = registration(target, image.shape[1] / image.shape[0])
            start = perf_counter()
            actual = engine.recognize(image).text
            latencies.append((perf_counter() - start) * 1000)
            if reference:
                eligible += 1
                returned += bool(actual)
                correct += (reference == actual)
        results[name] = dict(eligible=eligible, returned=returned, exact=correct,
                             p50_ms=float(np.percentile(latencies, 50)), p95_ms=float(np.percentile(latencies, 95)))
    report = {'images': len(held_out), 'source_groups': len({s['group'] for s in held_out}),
              'reference': 'Dominant glyph run reconstructed from held-out boxes. Approximation, not a verified registration transcription.',
              'results': results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs=2, type=Path)
    parser.add_argument('--output', type=Path, default=Path('reports/ethiopian-character-inference.json'))
    args = parser.parse_args()
    evaluate(args.archives, args.output)
