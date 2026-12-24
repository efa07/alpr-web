"""Reads the camera in the background and saves one capture per car."""
import json
import logging
import os
import threading
import time
from pathlib import Path
from urllib.parse import quote

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
import cv2

log = logging.getLogger(__name__)

DIR = Path("captures")
DIR.mkdir(exist_ok=True)
LOG = DIR / "captures.jsonl"
state = {"jpeg": None, "online": False}


def camera_url():
    if os.getenv("CAMERA_URL"):
        return os.environ["CAMERA_URL"]
    user, pw = os.getenv("CAM_USER"), os.getenv("CAM_PASS")
    if not user or not pw:
        return None
    ip = os.getenv("CAM_IP", "192.168.18.20")
    return (f"rtsp://{quote(user, safe='')}:{quote(pw, safe='')}@{ip}:554"
            "/cam/realmonitor?channel=1&subtype=0")


def recent(limit=20):
    if not LOG.exists():
        return []
    from anpr.integration import read_metadata
    return [read_metadata(json.loads(line), DIR) for line in LOG.read_text().splitlines()[-limit:]][::-1]


def start(recognition):
    url = camera_url()
    if not url:
        return None
    stop = threading.Event()
    frame_lock = threading.Lock()
    latest = None

    def grab():
        nonlocal latest
        while not stop.is_set():
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            try:
                last_jpeg = 0
                while cap.isOpened() and not stop.is_set():
                    ok, frame = cap.read()
                    if not ok or stop.is_set():
                        break
                    with frame_lock:
                        latest = frame
                    state["online"] = True
                    now = time.monotonic()
                    if now - last_jpeg > 0.2:
                        last_jpeg = now
                        small = cv2.resize(frame, (960, max(1, frame.shape[0] * 960 // frame.shape[1])))
                        ok, jpeg = cv2.imencode(".jpg", small)
                        if ok:
                            state["jpeg"] = jpeg.tobytes()
                    if "://" not in url:
                        stop.wait(0.1)
            except cv2.error:
                log.exception("RTSP camera read failed")
            finally:
                cap.release()
                state.update(online=False, jpeg=None)
                with frame_lock:
                    latest = None
            stop.wait(3)

    def detect():
        nonlocal latest
        while not stop.is_set():
            with frame_lock:
                frame, latest = latest, None
            if frame is None:
                stop.wait(0.05)
                continue
            try:
                recognition.process(frame, DIR)
            except Exception:
                log.exception("RTSP plate processing failed")

    threads = [
        threading.Thread(target=grab, name="rtsp-reader", daemon=True),
        threading.Thread(target=detect, name="rtsp-recognition", daemon=True),
    ]
    for thread in threads:
        thread.start()

    def shutdown():
        stop.set()
        for thread in threads:
            thread.join(timeout=.2)

    return shutdown
