"""Operator-verified feedback; no automatic training or model promotion."""
import json
import re
import time
from pathlib import Path
from .recognition.validation import normalize

ERROR_CATEGORIES={'character_confusion','motion_blur','low_resolution','incorrect_cropping',
    'incorrect_region','missing_character','extra_character','nighttime','glare','incorrect_layout','other'}


def save_feedback(root,capture_id,text,category,operator,*,on_gate_correction=None):
    root=Path(root)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,160}',capture_id): raise ValueError('Invalid capture ID')
    if not isinstance(text,str) or not 1<=len(text.strip())<=64 or any(ord(c)<32 and c not in '\n\t' for c in text):
        raise ValueError('Correction must contain 1–64 printable characters')
    if category not in ERROR_CATEGORIES: raise ValueError('Invalid error category')
    image=root/(capture_id+'-plate.jpg')
    if not image.is_file(): raise FileNotFoundError('Capture crop not found or expired')
    event_path=root/'events'/(capture_id+'.json')
    event=json.loads(event_path.read_text()) if event_path.exists() else {}
    meta_path=root/'recognition'/(capture_id+'.json')
    meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
    corrected = normalize(text)
    gate_review = on_gate_correction is not None and event.get('direction') in ('entry', 'exit')
    if gate_review and (not re.fullmatch(r'[A-Z0-9]{3,12}', corrected) or not any(c.isdigit() for c in corrected)):
        raise ValueError('Enter the plate serial shown in the crop, using 3–12 letters or digits and at least one digit')
    row={'capture_id':capture_id,'image_file':image.name,'raw_text':text,'corrected_text':corrected,
        'original_prediction':meta.get('normalized_text'), 'confidence':meta.get('overall_confidence'),
        'quality':meta.get('quality'), 'camera_id':event.get('camera_id','rtsp'),
        'capture_time':event.get('time'), 'verified_at':time.time(),'operator':operator,
        'error_category':category,'verified':True,'event_id':capture_id}
    directory=root/'feedback';directory.mkdir(exist_ok=True)
    # Append-only revision files preserve correction history.
    path=directory/(capture_id+'-'+str(time.time_ns())+'.json')
    with path.open('x') as stream: json.dump(row,stream,ensure_ascii=False)
    if gate_review:
        on_gate_correction({**event, 'id': capture_id, 'plate_identity': corrected})
        row['visit_updated'] = True
    return row
