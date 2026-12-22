import time
import os
import threading
from contextlib import asynccontextmanager
from statistics import mean

import camera
import dahua_events
import trigger
import cv2
import numpy as np
from fast_alpr import ALPR
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

MODE = os.getenv('CAPTURE_MODE', 'events')
if MODE not in ('events', 'rtsp'):
    raise ValueError('CAPTURE_MODE must be events or rtsp')
listeners = []
alpr = None
ocr_lock = threading.Lock()


def get_alpr():
    global alpr
    if alpr is None:
        alpr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end",
                    ocr_model="cct-xs-v2-global-model")
    return alpr


@asynccontextmanager
async def lifespan(app):
    if MODE == 'events':
        listeners.extend(dahua_events.AnprListener(c) for c in dahua_events.configurations())
        for listener in listeners:
            listener.start()
    else:
        camera.start(get_alpr())
    try:
        yield
    finally:
        for listener in listeners:
            listener.stop()
        for listener in listeners:
            listener.join(timeout=.2)
        listeners.clear()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/captures", StaticFiles(directory=camera.DIR), name="captures")


def to_plate(ocr):
    if ocr is None or not ocr.text:
        return None
    conf = ocr.confidence
    if isinstance(conf, list):  # some versions return one score per character
        conf = mean(conf) if conf else 0.0
    return {"text": ocr.text, "confidence": float(conf)}


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/api/captures")
def captures():
    items = camera.recent(100) + dahua_events.recent(100)
    items.sort(key=lambda item: item['time'], reverse=True)
    statuses = [listener.status for listener in listeners]
    return {"mode": MODE, "online": any(c['online'] for c in statuses) if MODE == 'events' else camera.state['online'],
            "cameras": statuses, "items": items[:100]}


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
def recognize(file: UploadFile = File(...)):
    data = np.frombuffer(file.file.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise HTTPException(400, "That file isn't a readable image. Try a JPG or PNG.")

    with ocr_lock:
        engine = get_alpr()
        plates = [p for r in engine.predict(frame) if (p := to_plate(r.ocr))]
        if plates:
            return {"plates": plates, "full_image": False}

        # Tight crops may have no detectable plate inside them.
        p = to_plate(engine.ocr.predict(frame))
        return {"plates": [p] if p else [], "full_image": True}
