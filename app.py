import logging
import time
import os
import sqlite3
from contextlib import asynccontextmanager
from concurrent.futures import TimeoutError
from anpr.service import get_service
from anpr.recognition.imaging import crop_plate

import camera
import dahua_events
import trigger
from visits import GATE_REPEAT_SECONDS
import cv2
import numpy as np
from fastapi import Body, FastAPI, File, HTTPException, UploadFile, Header
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles

MODE = os.getenv('CAPTURE_MODE', 'events')
if MODE not in ('events', 'rtsp'):
    raise ValueError('CAPTURE_MODE must be events or rtsp')
listeners = []
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    service = get_service()
    stop_rtsp = None
    service.start()
    try:
        if MODE == 'events':
            for config in dahua_events.configurations():
                listener = dahua_events.AnprListener(config)
                listener.start()
                listeners.append(listener)
        elif camera.camera_url():
            from anpr.rtsp import RTSPRecognition
            stop_rtsp = camera.start(RTSPRecognition())
        yield
    finally:
        if stop_rtsp:
            stop_rtsp()
        for listener in listeners:
            listener.stop()
        for listener in listeners:
            listener.join(timeout=.2)
        listeners.clear()
        service.close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/captures", StaticFiles(directory=camera.DIR), name="captures")


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/api/captures")
def captures():
    items = camera.recent(100) + dahua_events.recent(100)
    items.sort(key=lambda item: item['time'], reverse=True)
    items = items[:100]
    gate_reads = [item for item in items if item.get('direction') in ('entry', 'exit')]
    details = {}
    if gate_reads:
        try:
            details = dahua_events.visit_store().capture_details([item['id'] for item in gate_reads])
        except (OSError, sqlite3.Error):
            log.exception('Could not load visit details for recent gate captures')
        else:
            for item in gate_reads:
                detail = details.get(item['id'])
                if not detail:
                    continue
                item.update(plate=detail['plate'], visit_match_eligible=True)
                if detail['stay_seconds'] is not None:
                    item['stay_seconds'] = detail['stay_seconds']
                if detail['verified_plate']:
                    item.update(plate=detail['verified_plate'], recognition='operator_verified', visit_match_eligible=True)
                if detail['photo_revision'] is not None:
                    item['photo_revision'] = detail['photo_revision']
    confirmed = []
    last_by_plate = {}
    for item in reversed(items):
        direction = item.get('direction')
        if direction in ('entry', 'exit'):
            detail = details.get(item['id'])
            if not detail:
                continue
            plate = item['plate']
            gate = (item.get('camera_id') or item.get('camera_name'), direction)
            seen_at = detail['seen_at']
            previous = last_by_plate.get(plate)
            last_by_plate[plate] = (gate, seen_at)
            if previous and previous[0] == gate and 0 <= seen_at - previous[1] <= GATE_REPEAT_SECONDS:
                continue
        confirmed.append(item)
    statuses = [listener.status for listener in listeners]
    return {"mode": MODE, "online": any(c['online'] for c in statuses) if MODE == 'events' else camera.state['online'],
            "cameras": statuses, "items": confirmed[::-1]}


@app.get("/api/visits")
def vehicle_visits():
    try:
        overview = dahua_events.visit_store().overview()
    except (OSError, sqlite3.Error) as exc:
        raise HTTPException(503, "Vehicle visit database unavailable.") from exc
    for visit in overview['visits']:
        for gate in ('entry', 'exit'):
            visit[gate + '_photo'] = visit_photo(visit[gate + '_capture_id'])
    for exit_read in overview['recent_unmatched']:
        exit_read['photo'] = visit_photo(exit_read['capture_id'])
    return overview


def visit_photo(capture_id):
    if capture_id:
        filename = f'{capture_id}-plate.jpg'
        if (dahua_events.EVENT_DIR.parent / filename).is_file():
            return filename
    return None


@app.get("/live")
def live():
    if MODE == "events":
        raise HTTPException(409, "Live streaming is disabled in event mode.")
    def frames():
        while True:
            if camera.state["online"] and camera.state["jpeg"]:
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + camera.state["jpeg"] + b"\r\n"
            time.sleep(0.2)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=f")


@app.get("/api/capture-line")
def capture_line():
    return {"line": trigger.get_line()}


@app.put("/api/capture-line")
def update_capture_line(payload: dict = Body(...)):
    if MODE == "events":
        raise HTTPException(409, "Configure the capture line in the camera settings in event mode.")
    if "line" not in payload:
        raise HTTPException(400, "Missing line.")
    try:
        return {"line": trigger.set_line(payload["line"])}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/recognize")
def recognize(file: UploadFile = File(...), cropped: bool | None = None):
    payload = file.file.read(16 * 1024 * 1024 + 1)
    if len(payload) > 16 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 16 MB upload limit")
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(BytesIO(payload)) as header:
            if header.width * header.height > 24_000_000:
                raise HTTPException(413, 'Image exceeds 24 megapixels')
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(400, "That file isn't a readable image. Try a JPG or PNG.")
    data = np.frombuffer(payload, np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise HTTPException(400, "That file isn't a readable image. Try a JPG or PNG.")

    return recognize_image(frame, cropped)


@app.get('/api/recognition-status')
def recognition_status():
    return get_service().status()


def recognize_image(frame, cropped=None):
    service = get_service()
    if not service.status()['ready']:
        service.start()
        raise HTTPException(503, 'OCR models are warming up; retry shortly')
    if frame.shape[0] * frame.shape[1] > 24_000_000:
        raise HTTPException(413, 'Image exceeds 24 megapixels')
    # Small uploaded crops bypass full-scene detection. Explicit crop behavior is
    # selected with cropped=true/false for layouts outside this heuristic.
    is_crop = cropped if cropped is not None else frame.shape[0] <= 512 and frame.shape[1] <= 1024
    crops = [(frame, None)] if is_crop else []
    if not is_crop:
        from anpr.detector import detect_plates
        try:
            detections = detect_plates(frame)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, 'Plate detector unavailable; submit a cropped plate with cropped=true') from exc
        for d in sorted(detections, key=lambda d: d.confidence, reverse=True)[:5]:
            b = d.bounding_box
            try: crops.append(crop_plate(frame, (b.x1,b.y1,b.x2,b.y2), service.config.padding))
            except ValueError: continue
    plates = []
    details = []
    for crop, complete in crops:
        try:
            future = service.submit(crop, complete=complete)
            result = future.result(timeout=service.config.queue_max_age_seconds + service.config.max_processing_time_ms / 1000 + 1)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except TimeoutError:
            future.cancel()
            raise HTTPException(504, 'OCR queue wait exceeded')
        details.append(result)
        registration = result.get('registration_crop_read')
        if result['normalized_text'] or registration:
            plates.append({'text': result['normalized_text'] or registration['text'], 'confidence': result['overall_confidence'],
                           'recognition': result})
    return {'plates': plates, 'full_image': is_crop, 'recognitions': details}


@app.post('/api/recognition-review')
def recognition_review(payload: dict = Body(...), authorization: str | None = Header(default=None)):
    import secrets
    from anpr.feedback import save_feedback
    token = os.getenv('ANPR_REVIEW_TOKEN')
    if not token:
        raise HTTPException(403, 'Operator review is disabled until ANPR_REVIEW_TOKEN is configured')
    if not authorization or not secrets.compare_digest(authorization, 'Bearer ' + token):
        raise HTTPException(401, 'Operator credentials required')
    try:
        return save_feedback(
            camera.DIR, payload.get('capture_id', ''), payload.get('text', ''),
            payload.get('error_category', 'other'), 'authorized-local-operator',
            on_gate_correction=dahua_events.visit_store().correct,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except (OSError, sqlite3.Error) as exc:
        raise HTTPException(503, 'Could not save the correction to the visit history') from exc


@app.get('/api/plate-preview/{capture_id}')
def plate_preview(capture_id: str, variant: str = 'original'):
    import re
    from dataclasses import replace
    from anpr.config import load_config
    from anpr.recognition.imaging import ImageQualityAnalyzer, AdaptiveImageEnhancer
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,160}', capture_id) or variant not in ('original','adaptive','rectified','threshold','serial'):
        raise HTTPException(400, 'Invalid crop or variant')
    path = camera.DIR / (capture_id + '-plate.jpg')
    if not path.is_file():
        raise HTTPException(404, 'Capture crop not found or expired')
    if variant == 'original':
        return FileResponse(path, media_type='image/jpeg')
    image = cv2.imread(str(path))
    config = replace(load_config(), mode='accuracy', max_variants=4)
    try:
        if variant in ('rectified', 'serial'):
            from anpr.preprocessing import PlatePreprocessor, PreprocessingConfig
            processed = PlatePreprocessor(PreprocessingConfig(**config.preprocessing_options)).process(image)
            selected = processed.ocr_ready_image if variant == 'serial' else processed.rectified_plate
            if selected is None:
                raise HTTPException(422, 'No reliable region found for this preview')
        else:
            quality = ImageQualityAnalyzer(config).analyze(image)
            quality['quality_score'] = min(.4, quality['quality_score'])
            variants = AdaptiveImageEnhancer(config).variants(image, quality)
            selected = next((im for name, im in variants if name == variant), image)
        ok, encoded = cv2.imencode('.png', selected)
        if not ok:
            raise ValueError('Cannot encode preview')
    except (ValueError, cv2.error):
        raise HTTPException(400, 'Cannot enhance this crop')
    return Response(encoded.tobytes(), media_type='image/png', headers={'Cache-Control':'no-store'})
