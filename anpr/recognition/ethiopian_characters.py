"""Preprocessing and decoding shared by character detector training and inference."""
import cv2
import numpy as np

WIDTH, HEIGHT, STRIDE = 192, 96, 4


def prepare_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)[None].astype('float32') / 255


def decode(output, labels, threshold=.25):
    logits, geometry = output[0], output[1]
    confidence = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
    best = confidence.argmax(axis=0)
    values = confidence.max(axis=0)
    locations = np.argwhere((values >= threshold) & (values == cv2.dilate(values, np.ones((3, 3), np.uint8))))
    detections = []
    for y, x in sorted(locations, key=lambda p: -values[tuple(p)])[:40]:
        dx, dy, w, h = geometry[:, y, x]
        cx, cy = (x + np.clip(dx, 0, 1)) / (WIDTH / STRIDE), (y + np.clip(dy, 0, 1)) / (HEIGHT / STRIDE)
        box = (float(cx), float(cy), float(np.clip(w, .005, 1)), float(np.clip(h, .005, 1)))
        if any(iou(box, d[2]) > .45 for d in detections):
            continue
        detections.append((labels[best[y, x]], float(values[y, x]), box))
    return detections


def iou(a, b):
    overlap = 1.
    for axis in (0, 1):
        overlap *= max(0., min(a[axis] + a[axis+2]/2, b[axis] + b[axis+2]/2)
                       - max(a[axis] - a[axis+2]/2, b[axis] - b[axis+2]/2))
    return overlap / max(1e-8, a[2]*a[3] + b[2]*b[3] - overlap)


def registration(detections, aspect):
    """Read the dominant aligned glyph run. Return a candidate, without inferring plate fields."""
    glyphs = [(label, score, (cx * aspect, cy, w * aspect, h))
              for label, score, (cx, cy, w, h) in detections if len(label) == 1 and label.isalnum()]
    codes = [((x * aspect), y) for label, _, (x, y, _, _) in detections if label.startswith('code-')]
    best = []
    best_axis = 0
    for axis in (0, 1):
        cross = 1 - axis
        for _, _, anchor in glyphs:
            row = [g for g in glyphs if abs(anchor[cross] - g[2][cross]) <= .55 * max(anchor[cross+2], g[2][cross+2])
                   and .55 <= g[2][cross+2] / max(anchor[cross+2], 1e-8) <= 1.8]
            row.sort(key=lambda g: g[2][axis])
            if (len(row), sum(g[1] for g in row)) > (len(best), sum(g[1] for g in best)):
                best, best_axis = row, axis
    if len(best) < 3:
        return '', []
    if codes:
        center = np.mean([g[2][best_axis] for g in best])
        code = min(codes, key=lambda c: abs(c[best_axis] - center))
        if code[best_axis] > center:
            best.reverse()
    elif best_axis == 1:
        return '', []
    return ''.join(g[0] for g in best), [g[1] for g in best]


class EthiopianCharacterEngine:
    """Optional registration candidate from the locally trained Paddle model."""

    model_name = 'ethiopian-characters'

    def __init__(self, manager):
        self.manager = manager

    def _load(self, entry):
        from paddle import inference

        model_path = self.manager.config.path(entry['model'])
        weights_path = self.manager.config.path(entry['weights'])
        config = inference.Config(str(model_path), str(weights_path))
        config.disable_gpu()
        config.set_cpu_math_library_num_threads(self.manager.config.inference_threads)
        config.disable_glog_info()
        predictor = inference.create_predictor(config)
        return predictor, entry['labels'], entry['threshold']

    def detect(self, image):
        predictor, labels, threshold = self.manager.get(self.model_name, self._load)
        tensor = predictor.get_input_handle(predictor.get_input_names()[0])
        tensor.copy_from_cpu(prepare_image(image)[None])
        predictor.run()
        outputs = [predictor.get_output_handle(name).copy_to_cpu()[0]
                   for name in predictor.get_output_names()]
        # The classifier channel count distinguishes the two export outputs.
        outputs.sort(key=lambda value: value.shape[0], reverse=True)
        return decode(outputs, labels, threshold)

    def recognize(self, image):
        from time import perf_counter
        from .schemas import OCRResult

        start = perf_counter()
        height, width = image.shape[:2]
        text, scores = registration(self.detect(image), width / height)
        return OCRResult(self.model_name, text, float(np.mean(scores)) if scores else None,
                         scores, (perf_counter() - start) * 1000)
