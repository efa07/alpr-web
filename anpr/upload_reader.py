"""Upload-only adapter for the locally trained Ethiopian character detector."""
from collections.abc import Mapping
import math
from threading import Lock


class UploadPlateReader:
    def __init__(self, config):
        from plate_reader import read_plate
        from ultralytics import YOLO

        weights = config.path('models/ethiopian-yolo/best.pt')
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.model = YOLO(str(weights), task='detect')
        self.read_plate = read_plate
        self.threshold = config.upload_yolo_review_threshold
        self.lock = Lock()

    def read(self, crop):
        with self.lock:
            raw = self.read_plate(self.model, crop)
        if raw is None:
            raw = {}
        elif not isinstance(raw, Mapping):
            raw = dict(zip(('code', 'region', 'number', 'confidence'), raw, strict=True))
        parts = {
            key: str(raw[key]).strip().upper() if raw.get(key) is not None else ''
            for key in ('code', 'region', 'number')
        }
        confidence = raw.get('confidence')
        confidence = float(confidence) if confidence is not None else None
        if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
            confidence = None
        missing = [key for key, value in parts.items() if not value]
        reasons = ['Missing ' + ', '.join(missing)] if missing else []
        if confidence is None:
            reasons.append('No confidence score')
        elif confidence < self.threshold:
            reasons.append('Low confidence')

        text = ' '.join(filter(None, parts.values()))
        return {
            **parts,
            'engine': 'ethiopian-yolo',
            'text': text,
            'confidence': confidence,
            'requires_review': bool(reasons),
            'review_reasons': reasons,
            'recognition': {
                'status': 'NEEDS_REVIEW' if reasons else 'ACCEPTED',
                'normalized_text': text,
                'overall_confidence': confidence,
                'requires_review': bool(reasons),
                'candidates': [],
            },
        }
