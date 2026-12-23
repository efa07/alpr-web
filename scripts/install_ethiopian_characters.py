"""Install a locally trained character model and pin its inference files."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anpr.config import ROOT
from anpr.recognition.model_manager import sha256


def install(source):
    training = json.loads((source / 'evaluation.json').read_text())
    destination = ROOT / 'models' / 'ethiopian-characters'
    destination.mkdir(parents=True, exist_ok=True)
    paths = {}
    files = []
    for key, suffix in [('model', '.json'), ('weights', '.pdiparams')]:
        export = source / ('character_detector' + suffix)
        target = destination / (export.name if key == 'weights' else 'inference.json')
        shutil.copyfile(export, target)
        paths[key] = str(target.relative_to(ROOT))
        files.append({'path': paths[key], 'sha256': sha256(target)})
    manifest = ROOT / 'models' / 'manifest.json'
    data = json.loads(manifest.read_text())
    data['models']['ethiopian-characters'] = {
        **paths, 'name': 'Ethiopian character detector', 'version': '1',
        'provider': 'Paddle CPU', 'distribution': 'local-training',
        'source': training['sources'], 'dataset_license': 'CC BY 4.0',
        'input_dimensions': [1, 1, 96, 192], 'output_format': 'character heatmap and bounding box geometry',
        'labels': training['labels'], 'threshold': training['threshold'], 'files': files,
    }
    temporary = manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    install(parser.parse_args().source)
