import time
from statistics import mean

import camera
import cv2
import numpy as np
from fast_alpr import ALPR
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()
alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
)
camera.start(alpr)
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
    return {"online": camera.state["online"], "items": camera.recent()}


@app.get("/live")
def live():
    def frames():
        while True:
            if camera.state["online"] and camera.state["jpeg"]:
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + camera.state["jpeg"] + b"\r\n"
            time.sleep(0.2)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=f")


@app.post("/api/recognize")
def recognize(file: UploadFile = File(...)):
    data = np.frombuffer(file.file.read(), np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise HTTPException(400, "That file isn't a readable image. Try a JPG or PNG.")

    plates = [p for r in alpr.predict(frame) if (p := to_plate(r.ocr))]
    if plates:
        return {"plates": plates, "full_image": False}

    # Tight plate crops often have no detectable "plate inside", so OCR the whole image.
    p = to_plate(alpr.ocr.predict(frame))
    return {"plates": [p] if p else [], "full_image": True}
