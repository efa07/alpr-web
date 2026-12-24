"""Persist local OCR metadata and derive the plate shown in capture history."""
import json
import logging
from pathlib import Path
import re

import cv2
import numpy as np

from .service import get_service
from .recognition.schemas import RecognitionResult

log = logging.getLogger(__name__)


def local_read(result):
    """Return a display candidate and whether it can match a serial-only visit."""
    crop = result.get('registration_crop_read') or {}
    candidate = crop.get('text')
    if isinstance(candidate, str) and re.fullmatch(r'[A-Z0-9]{3,12}', candidate) and any(c.isdigit() for c in candidate):
        geometry = (result.get('preprocessing') or {}).get('segmentation_confidence') or 0
        eligible = (crop.get('confidence') or 0) >= .95 and geometry >= .80 and crop.get('frame_agreement', True)
        return candidate, eligible
    return result.get('normalized_text') or '', False


def gate_observations(crops, camera_id, *, limit=None, minimum_quality=.45):
    from hashlib import sha256

    from .config import load_config
    from .recognition.consensus import FrameObservation
    from .recognition.imaging import ImageQualityAnalyzer

    config = load_config(camera_id)
    analyzer = ImageQualityAnalyzer(config)
    ranked = []
    for crop in dict.fromkeys(crops):
        image = cv2.imdecode(np.frombuffer(crop, np.uint8), cv2.IMREAD_COLOR)
        try:
            quality = analyzer.analyze(image)
        except ValueError:
            continue
        if quality['quality_score'] >= minimum_quality:
            ranked.append((crop, FrameObservation(sha256(crop).hexdigest(), 0, image, quality)))
    ranked.sort(key=lambda item: item[1].quality['quality_score'], reverse=True)
    return ranked[:config.best_frames if limit is None else limit]


def enrich_capture(row, crop_bytes, root, *, ranked_crops=(), on_selected=None,
                   on_rejected=None, on_early_ready=None, expected_plate=None):
    metadata_dir = Path(root) / 'recognition'
    metadata_dir.mkdir(exist_ok=True)
    dest = metadata_dir / (row['id'] + '.json')
    if dest.exists() and expected_plate is None:
        return

    def persist(result):
        text, eligible = local_read(result)
        if expected_plate is not None and text != expected_plate:
            on_rejected()
            return
        if on_early_ready:
            agreement = (result.get('registration_crop_read') or {}).get('early_agreement')
            if not eligible or not agreement:
                on_rejected()
                return
        if on_rejected and not eligible:
            on_rejected()
            return
        if row.get('direction') in ('entry', 'exit'):
            result = {**result, 'normalized_text': text, 'candidates': []}
            if result.get('raw_text') != text:
                result.pop('raw_text', None)
        if on_selected:
            selected, frame = next(
                ((crop, frame) for crop, frame in ranked_crops if frame.frame_id == result.get('selected_frame_id')),
                ranked_crops[0] if len(ranked_crops) == 1 else (None, None),
            )
            if frame is None:
                on_rejected()
                return
            if on_early_ready and not on_early_ready():
                on_rejected()
                return
            on_selected(selected, result, text, frame.quality['quality_score'])
        else:
            temp = dest.with_suffix('.tmp')
            temp.write_text(json.dumps(result, ensure_ascii=False))
            temp.replace(dest)
            from visits import VisitStore
            VisitStore.for_captures(Path(root)).save_other(read_metadata(row.copy(), root))

    if len(ranked_crops) > 1:
        image = [frame for _, frame in ranked_crops]
    elif ranked_crops:
        image = ranked_crops[0][1].crop
    else:
        image = cv2.imdecode(np.frombuffer(crop_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        persist(RecognitionResult(errors=['Unreadable camera crop']).to_dict())
        return

    def finished(future):
        try:
            persist(future.result())
        except Exception:
            if on_rejected:
                on_rejected()
            log.exception('Could not save local recognition for capture %s', row['id'])

    try:
        get_service().submit(image, row.get('camera_id'), row['id'], callback=finished)
    except (ValueError, RuntimeError) as exc:
        persist(RecognitionResult(errors=[str(exc)]).to_dict())


def read_metadata(row, root):
    # Hide camera readings on old records as well as new ones.
    row.pop('raw_camera_text', None)
    row.pop('plate_identity', None)
    row.update(plate='', confidence=None, recognition='local_pending')
    path = Path(root) / 'recognition' / (row['id'] + '.json')
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        return row
    text, eligible = local_read(result)
    row.update(local_recognition=result, plate=text, recognition='local_ocr', visit_match_eligible=eligible)
    return row
