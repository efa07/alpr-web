"""Additive metadata: preserve camera identities and existing durable capture records."""
import json
import logging
from pathlib import Path
import cv2
import numpy as np
from .service import enabled,get_service
from .recognition.schemas import RecognitionResult

log=logging.getLogger(__name__)


def enrich_capture(row,crop_bytes,root):
    if not enabled(): return
    metadata_dir=Path(root)/'recognition'; metadata_dir.mkdir(exist_ok=True)
    dest=metadata_dir/(row['id']+'.json')
    if dest.exists(): return
    def persist(result):
        temp=dest.with_suffix('.tmp')
        temp.write_text(json.dumps(result,ensure_ascii=False))
        temp.replace(dest)
    image=cv2.imdecode(np.frombuffer(crop_bytes,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        persist(RecognitionResult(errors=['Unreadable camera crop']).to_dict()); return
    def finished(future):
        try: persist(future.result())
        except Exception: log.exception('Could not save recognition metadata')
    try: get_service().submit(image,row.get('camera_id'),row['id'],callback=finished)
    except (ValueError,RuntimeError) as exc:
        persist(RecognitionResult(errors=[str(exc)]).to_dict())


def read_metadata(row,root):
    path=Path(root)/'recognition'/(row['id']+'.json')
    try: row['local_recognition']=json.loads(path.read_text())
    except (OSError,ValueError): pass
    return row
