"""Train a small CPU character detector on the two character-box archives."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import paddle
from paddle import nn
from paddle.nn import functional as F
import yaml

from anpr.recognition.ethiopian_characters import WIDTH, HEIGHT, STRIDE, decode, iou, prepare_image, registration


def load_archives(paths):
    samples, labels = [], None
    for path in paths:
        with ZipFile(path) as archive:
            config = yaml.safe_load(archive.read('data.yaml'))
            if labels is not None and labels != config['names']:
                raise ValueError('The archives use different class maps')
            labels = config['names']
            version = config['roboflow']['version']
            for name in sorted(set(archive.namelist())):
                if '/images/' not in name or not name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                split, _, basename = name.split('/')
                raw = archive.read(name)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f'Unable to decode {name}')
                boxes = []
                for line in archive.read(f'{split}/labels/{Path(basename).stem}.txt').decode().splitlines():
                    key, *coordinates = line.split()
                    box = tuple(map(float, coordinates))
                    if len(box) != 4 or not all(0 <= value <= 1 for value in box) or min(box[2:]) <= 0:
                        raise ValueError(f'Invalid box in {name}')
                    boxes.append((int(key), box))
                samples.append(dict(group=basename.split('.rf.')[0], split=split, version=version,
                                    image=image, boxes=boxes, digest=hashlib.sha256(raw).hexdigest()))
    return samples, labels


def split_samples(samples, labels):
    # Merge shared filenames, byte-identical images, and conservative character
    # signatures (including unordered glyphs) before respecting held-out splits.
    groups = {}
    def root(key):
        while groups.get(key, key) != key:
            key = groups[key]
        return key

    seen = {}
    for sample in samples:
        group = sample['group']
        glyphs = sorted(labels[k] for k, _ in sample['boxes'] if labels[k].isalnum() and len(labels[k]) == 1)
        keys = [('sha256', sample['digest'])]
        if len(glyphs) >= 5:
            keys.append(('glyph_signature', tuple(glyphs)))
        for key in keys:
            groups[root(group)] = root(seen.setdefault(key, group))
    priorities = {'train':0, 'valid':1, 'test':2}
    assignment = {}
    for sample in samples:
        group = root(sample['group'])
        split = sample['split']
        if priorities[split] > priorities.get(assignment.get(group), -1):
            assignment[group] = split
    result = defaultdict(list)
    for sample in samples:
        result[assignment[root(sample['group'])]].append(sample)
    return result


class CharacterDetector(nn.Layer):
    def __init__(self, classes):
        super().__init__()
        blocks = []
        for in_channels, out_channels, stride in [(1,24,2),(24,32,2),(32,48,1),(48,48,1),(48,48,1)]:
            blocks.extend([nn.Conv2D(in_channels, out_channels, 3, stride=stride, padding=1, bias_attr=False),
                           nn.BatchNorm2D(out_channels), nn.ReLU()])
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Conv2D(48, classes, 1, bias_attr=paddle.ParamAttr(initializer=nn.initializer.Constant(-3)))
        self.box = nn.Conv2D(48, 4, 1)

    def forward(self, image):
        features = self.features(image)
        return self.classifier(features), F.sigmoid(self.box(features))


def make_batch(samples, num_classes, rng=None):
    gh, gw = HEIGHT//STRIDE, WIDTH//STRIDE
    images, targets, boxes = [], [], []
    for sample in samples:
        image = prepare_image(sample['image'])
        if rng:
            image = np.clip(image * rng.uniform(.65, 1.3) + rng.uniform(-.12, .12), 0, 1)
            if rng.random() < .25:
                image[0] = cv2.GaussianBlur(image[0], (3, 3), rng.uniform(.4, 1.1))
        values = np.zeros((num_classes, gh, gw), 'float32')
        geometry = np.zeros((4, gh, gw), 'float32')
        for label, (cx, cy, w, h) in sample['boxes']:
            x, y = min(cx*gw, gw-1e-4), min(cy*gh, gh-1e-4)
            col, row = int(x), int(y)
            if values[:, row, col].any():
                continue
            values[label, row, col] = 1
            geometry[:, row, col] = x-col, y-row, w, h
        images.append(image)
        targets.append(values)
        boxes.append(geometry)
    return tuple(paddle.to_tensor(np.stack(items)) for items in (images, targets, boxes))


def loss(model, samples, classes, rng):
    images, labels, geometry = make_batch(samples, classes, rng)
    logits, predicted = model(images)
    probability = F.sigmoid(logits)
    weights = (labels - probability).abs().square()
    positives = labels.sum().clip(min=1)
    classification = (F.binary_cross_entropy_with_logits(logits, labels, reduction='none')*weights).sum()/positives
    regression = (F.smooth_l1_loss(predicted, geometry, reduction='none') * labels.max(axis=1, keepdim=True)).sum()/positives
    return classification + 5*regression


def evaluate(predict, samples, labels, threshold):
    true = predicted = matched = 0
    per_version = defaultdict(Counter)
    for sample in samples:
        prediction = decode(predict(prepare_image(sample['image'])[None]), labels, threshold)
        target = [(labels[label], 1., box) for label, box in sample['boxes']]
        aspect = sample['image'].shape[1] / sample['image'].shape[0]
        expected, _ = registration(target, aspect)
        actual, _ = registration(prediction, aspect)
        counts = per_version[sample['version']]
        counts['images'] += 1
        counts['candidate_targets'] += bool(expected)
        counts['candidate_exact'] += bool(expected and actual == expected)
        used = set()
        true += len(target)
        predicted += len(prediction)
        for label, _, box in prediction:
            candidates = [(iou(box, gt), i) for i, (name, _, gt) in enumerate(target) if name == label and i not in used]
            best_overlap, index = max(candidates, default=(0., -1))
            if best_overlap >= .5:
                used.add(index)
                matched += 1
    return dict(images=len(samples), ground_truth_boxes=true, predictions=predicted, matched_boxes=matched,
                precision=matched/max(1,predicted), recall=matched/max(1,true),
                f1=2*matched/max(1,true+predicted), by_version={k:dict(v) for k,v in per_version.items()})


def train(args):
    cv2.setNumThreads(1)
    paddle.set_device('cpu')
    paddle.seed(args.seed)
    rng = random.Random(args.seed)
    data, labels = load_archives(args.archives)
    splits = split_samples(data, labels)
    print({k:(len(v),len({s['group'] for s in v})) for k,v in splits.items()}, flush=True)
    if any(not splits[k] for k in ('train','valid','test')):
        raise ValueError('Train, validation and test groups are required')
    args.output.mkdir(parents=True, exist_ok=True)
    model = CharacterDetector(len(labels))
    optimizer = paddle.optimizer.AdamW(learning_rate=.002, parameters=model.parameters())
    checkpoint = args.output / 'best.pdparams'
    best = -1.
    threshold = .25
    if args.export_only:
        best_epoch = json.loads((args.output/'checkpoint.json').read_text())['best_epoch']
    else:
        for epoch in range(1, args.epochs+1):
            model.train()
            rng.shuffle(splits['train'])
            losses = []
            for start in range(0,len(splits['train']),16):
                value = loss(model, splits['train'][start:start+16],len(labels),rng)
                value.backward()
                optimizer.step()
                optimizer.clear_grad()
                losses.append(float(value))
            model.eval()
            with paddle.no_grad():
                score = evaluate(lambda x: [t.numpy()[0] for t in model(paddle.to_tensor(x))], splits['valid'], labels, threshold)
            print(f'epoch {epoch}: loss={np.mean(losses):.4f} validation_f1={score["f1"]:.4f}', flush=True)
            if score['f1'] > best:
                paddle.save(model.state_dict(), str(checkpoint))
                best, best_epoch = score['f1'], epoch
                (args.output/'checkpoint.json').write_text(json.dumps({'best_epoch': best_epoch})+'\n')
    model.set_state_dict(paddle.load(str(checkpoint)))
    model.eval()
    spec = [paddle.static.InputSpec([1,1,HEIGHT,WIDTH], 'float32', 'image')]
    with TemporaryDirectory(prefix='paddle-export-') as cache:
        with patch('paddle.jit.dy2static.utils.get_temp_dir', return_value=cache):
            paddle.jit.save(paddle.jit.to_static(model, input_spec=spec, full_graph=True),
                            str(args.output/'character_detector'))
    with paddle.no_grad():
        validation = evaluate(lambda x: [t.numpy()[0] for t in model(paddle.to_tensor(x))],splits['valid'],labels,threshold)
        test = evaluate(lambda x: [t.numpy()[0] for t in model(paddle.to_tensor(x))],splits['test'],labels,threshold)
    report = dict(seed=args.seed, epochs=args.epochs, best_epoch=best_epoch, labels=labels, threshold=threshold,
                  validation=validation,test=test, split_counts={k:dict(Counter(s['version'] for s in v)) for k,v in splits.items()},
                  split_groups={k:sorted({s['group'] for s in v}) for k,v in splits.items()},
                  sources=[{'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.archives])
    (args.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs=2, type=Path)
    parser.add_argument('--output', type=Path, default=Path('training-output/ethiopian-characters'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--export-only', action='store_true', help='Resume a completed checkpoint without retraining')
    train(parser.parse_args())
