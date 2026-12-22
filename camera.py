"""Reads the camera in the background and saves one capture per car."""
import json, os, threading, time
from collections import Counter
from pathlib import Path
from statistics import mean
from urllib.parse import quote

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
import cv2

MIN_CONF = 0.6      # ignore weaker reads
READS_NEEDED = 3    # reads of one car before saving
COOLDOWN = 60       # seconds before the same plate is saved again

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
    return [json.loads(line) for line in LOG.read_text().splitlines()[-limit:]][::-1]


def start(alpr):
    url = camera_url()
    if not url:
        return
    latest = {"frame": None}

    def grab():  # keeps only the newest frame, so detection never lags behind
        while True:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            last_jpeg = 0
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                state["online"] = True
                latest["frame"] = frame
                if time.time() - last_jpeg > 0.2:
                    last_jpeg = time.time()
                    small = cv2.resize(frame, (960, frame.shape[0] * 960 // frame.shape[1]))
                    state["jpeg"] = cv2.imencode(".jpg", small)[1].tobytes()
                if "://" not in url:  # video file used for testing
                    time.sleep(0.1)
            cap.release()
            state["online"] = False
            time.sleep(3)

    def detect():
        votes, last_seen, saved = [], 0, {}
        done = None
        while True:
            frame, latest["frame"] = latest["frame"], None
            if votes and time.time() - last_seen > 2:  # car has left
                votes = []
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                reads = []
                for r in alpr.predict(frame):
                    if r.ocr and r.ocr.text:
                        c = r.ocr.confidence
                        c = mean(c) if isinstance(c, list) else c
                        if c >= MIN_CONF:
                            b = r.detection.bounding_box
                            reads.append(((b.x2 - b.x1) * (b.y2 - b.y1), r.ocr.text, float(c), b))
                if not reads:
                    continue
                _, text, conf, b = max(reads, key=lambda x: x[0])  # nearest plate
                last_seen = time.time()
                votes = (votes + [text])[-10:]
                best, count = Counter(votes).most_common(1)[0]
                if count < READS_NEEDED or text != best:
                    continue
                if time.time() - saved.get(best, 0) < COOLDOWN:
                    saved[best] = time.time()
                    continue
                saved[best] = time.time()
                stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{best}"
                crop = frame[max(b.y1, 0):b.y2, max(b.x1, 0):b.x2]
                cv2.imwrite(str(DIR / f"{stamp}-plate.jpg"), crop)
                cv2.imwrite(str(DIR / f"{stamp}-full.jpg"), frame)
                with LOG.open("a") as f:
                    f.write(json.dumps({"plate": best, "confidence": conf, "id": stamp,
                                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                votes = []
            except Exception as e:  # one bad frame must not stop the gate
                print("Detection error:", e)

    threading.Thread(target=grab, daemon=True).start()
    threading.Thread(target=detect, daemon=True).start()
