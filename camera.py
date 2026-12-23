"""Reads the camera in the background and saves one capture per car."""
import json, os, threading, time
from collections import Counter
from pathlib import Path
from statistics import mean
from urllib.parse import quote

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
import cv2
import trigger

MIN_CONF = float(os.getenv("MIN_CONF", "0.75"))
READS_NEEDED = int(os.getenv("READS_NEEDED", "5"))
MIN_AGREEMENT = float(os.getenv("MIN_AGREEMENT", "0.7"))
MIN_SHARPNESS = float(os.getenv("MIN_SHARPNESS", "80"))
PLATE_DIGITS = int(os.getenv("PLATE_DIGITS", "0"))  # 0 allows variable lengths
COOLDOWN = 60       # seconds before the same plate is saved again
MIN_PLATE_WIDTH = int(os.getenv("MIN_PLATE_WIDTH", "120"))  # pixels in original frame
CAPTURE_WAIT = float(os.getenv("CAPTURE_WAIT", "2"))  # seconds of close-up readings


def sharpness(crop):
    """Compare edge detail at a common width so larger crops aren't penalized."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (120, max(1, round(gray.shape[0] * 120 / gray.shape[1]))))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def overlaps(a, b):
    """Conservative continuity check; uncertain associations start a new vote."""
    intersection = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    union = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - intersection
    return union > 0 and intersection / union >= 0.15


def choose_capture(samples, elapsed):
    """Require strong agreement, then select the sharpest matching image."""
    if elapsed < CAPTURE_WAIT or not samples:
        return None
    best, count = Counter(s[0] for s in samples).most_common(1)[0]
    if count < READS_NEEDED or count <= len(samples) / 2 or count / len(samples) < MIN_AGREEMENT:
        return None
    matches = [s for s in samples if s[0] == best]
    sample = max(matches, key=lambda s: (s[5], s[2], s[1]))
    return sample, mean(s[1] for s in matches)


def read_crossing(alpr, crop, choice):
    """Use frame agreement when available; otherwise OCR the crossing crop itself."""
    if choice:
        return choice[0][0], choice[1], "multiple_frames"
    try:
        ocr = alpr.ocr.predict(crop)
        if ocr and ocr.text:
            text = ''.join(ch for ch in ocr.text if ch in '0123456789')
            c = ocr.confidence
            conf = float((mean(c) if c else 0) if isinstance(c, list) else c)
            if (text and conf >= max(MIN_CONF, 0.85)
                    and (not PLATE_DIGITS or len(text) == PLATE_DIGITS)):
                return text, conf, "single_image"
    except Exception as e:
        # An OCR failure must not prevent saving the crossing photo.
        print("Crossing OCR error:", e)
    return '', 0, "unreadable"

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
        votes, saved = [], {}
        first_seen = None
        last_box, last_seen = None, 0
        active_line = trigger.get_line()
        crossing = trigger.Crossing()
        while True:
            frame, latest["frame"] = latest["frame"], None
            now = time.monotonic()
            line = trigger.get_line()
            if now - last_seen > 2 or line != active_line:
                votes, first_seen, last_box = [], None, None
                crossing = trigger.Crossing()
                active_line = line
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                if getattr(alpr, "upgraded", False):
                    alpr.process(frame, DIR)
                    continue
                results = alpr.predict(frame)
                if not results:
                    continue
                def area_of(result):
                    b = result.detection.bounding_box
                    return (b.x2 - b.x1) * (b.y2 - b.y1)
                r = max(results, key=area_of)
                b = r.detection.bounding_box
                if last_box is not None and not overlaps(last_box, b):
                    votes, first_seen = [], None
                    crossing = trigger.Crossing()
                last_box, last_seen = b, now
                point = ((b.x1+b.x2)/2/frame.shape[1], (b.y1+b.y2)/2/frame.shape[0])
                crossed = crossing.update(point, line) if line else False
                crop = frame[max(0, b.y1):min(frame.shape[0], b.y2), max(0, b.x1):min(frame.shape[1], b.x2)]
                if not crop.size:
                    continue
                votes = [s for s in votes if now - s[6] <= 6]
                text, conf = '', 0
                if r.ocr and r.ocr.text:
                    text = ''.join(ch for ch in r.ocr.text if ch in '0123456789')
                    c = r.ocr.confidence
                    conf = float((mean(c) if c else 0) if isinstance(c, list) else c)
                quality = sharpness(crop)
                if (text and conf >= MIN_CONF and b.x2-b.x1 >= MIN_PLATE_WIDTH
                        and (not PLATE_DIGITS or len(text) == PLATE_DIGITS)
                        and quality >= MIN_SHARPNESS):
                    if first_seen is None:
                        first_seen = now
                    votes = (votes + [(text, conf, area_of(r), b, frame, quality, now)])[-15:]
                elapsed = now - first_seen if first_seen is not None else 0
                choice = choose_capture(votes, CAPTURE_WAIT if line else elapsed)
                if line:
                    if not crossed:
                        continue
                    # Always preserve the crossing image, even without reliable OCR.
                    best, conf, recognition = read_crossing(alpr, crop, choice)
                    best_frame = frame
                else:
                    if choice is None:
                        continue
                    (best, _, _, b, best_frame, _, _), conf = choice
                    recognition = "multiple_frames"
                    if time.time() - saved.get(best, 0) < COOLDOWN:
                        saved[best] = time.time()
                        continue
                stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns()}-{best or 'unreadable'}"
                crop = best_frame[max(b.y1, 0):b.y2, max(b.x1, 0):b.x2]
                if not cv2.imwrite(str(DIR / f"{stamp}-plate.jpg"), crop):
                    crossing.fired = False
                    raise OSError("Could not save plate image")
                if not cv2.imwrite(str(DIR / f"{stamp}-full.jpg"), best_frame):
                    crossing.fired = False
                    raise OSError("Could not save full image")
                with LOG.open("a") as f:
                    f.write(json.dumps({"plate": best, "confidence": conf, "id": stamp,
                                        "trigger": "line" if line else "automatic",
                                        "recognition": recognition,
                                        "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                saved[best] = time.time()
                votes, first_seen = [], None
            except Exception as e:  # one bad frame must not stop the gate
                print("Detection error:", e)

    threading.Thread(target=grab, daemon=True).start()
    threading.Thread(target=detect, daemon=True).start()
