"""Dahua HTTP event capture, adapted from ANPR-Testing (no RTSP required)."""
import json
import logging
import sqlite3
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.auth import HTTPDigestAuth
from plate_image import extract_plate_image
from visits import VisitStore

EVENT_DIR = Path('captures/events')
log = logging.getLogger(__name__)


def visit_store():
    # Keep SQLite outside the directory exposed through /captures.
    captures_dir = EVENT_DIR.parent
    private_dir = captures_dir.with_name(captures_dir.name + '-data')
    return VisitStore(private_dir / 'visits.sqlite3')


def record_visit(row):
    try:
        visit_store().record(row)
    except (OSError, ValueError, sqlite3.Error):
        log.exception('Could not update visit database for capture %s', row['id'])


def now_gmt3():
    return datetime.now(timezone(timedelta(hours=3)))

def now_iso():
    return now_gmt3().strftime('%Y-%m-%d %H:%M:%S GMT+3')

def normalize_plate(plate: str) -> str:
    return re.sub(r"\s+", "", plate).upper()


def safe_plate(plate: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", plate).strip("-")
    return cleaned or "UNKNOWN"


def map_direction(lane: str | None, entry_lanes: list[str], exit_lanes: list[str]) -> str:
    if lane is None or lane == "":
        return ""

    if lane in entry_lanes:
        return "entry"

    if lane in exit_lanes:
        return "exit"

    return "unknown"


def find_string_by_key(data: Any, key: str) -> str | None:
    if isinstance(data, dict):
        value = data.get(key)
        if isinstance(value, str) and value != "":
            return value

        for nested in data.values():
            found = find_string_by_key(nested, key)
            if found is not None:
                return found

    if isinstance(data, list):
        for item in data:
            found = find_string_by_key(item, key)
            if found is not None:
                return found

    return None


def parse_dahua_event(event: dict[str, Any]) -> dict[str, Any]:
    traffic_car = event.get("TrafficCar") if isinstance(event.get("TrafficCar"), dict) else {}
    plate_node = event.get("Plate") if isinstance(event.get("Plate"), dict) else {}
    obj = event.get("Object") if isinstance(event.get("Object"), dict) else {}

    plate = None
    for candidate in (
        traffic_car.get("PlateNumber"),
        plate_node.get("PlateNumber"),
        obj.get("Text"),
        event.get("PlateNumber"),
        find_string_by_key(event, "PlateNumber"),
        find_string_by_key(event, "Text"),
    ):
        if isinstance(candidate, str) and candidate.strip() != "" and candidate.strip().upper() != "UNKNOWN":
            plate = candidate
            break

    lane = None
    for lane_key in ("Lane", "lane", "Channel", "RoadwayNo"):
        if event.get(lane_key) not in (None, ""):
            lane = str(event[lane_key])
            break

    return {
        "plate_number": normalize_plate(plate) if plate else None,
        "lane": lane,
        "captured_at": now_iso(),
    }


def extract_events_from_body(body: str, content_type: str) -> list[dict[str, Any]]:
    body = body.strip()
    if body == "":
        return []

    looks_json = "json" in content_type or body.startswith("{") or body.startswith("[")
    if looks_json:
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None

        if isinstance(payload, dict):
            events = payload.get("Events")
            if isinstance(events, list):
                return [item for item in events if isinstance(item, dict)]
            return [payload]

        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]

    match = re.search(r"data=(\{.*\})\s*$", body, flags=re.DOTALL)
    if match is None:
        return []

    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []

    if not isinstance(data, dict):
        return []

    events = data.get("Events")
    if isinstance(events, list):
        return [item for item in events if isinstance(item, dict)]

    meta: dict[str, Any] = {}
    code_match = re.search(r"Code=([^;]+)", body)
    if code_match is not None:
        meta["Code"] = code_match.group(1)

    return [{**meta, **data}]


def parse_headers(raw_headers: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw_headers.split("\r\n"):
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        headers[name.strip().lower()] = value.strip()
    return headers


def extract_boundary(content_type: str) -> str | None:
    match = re.search(r'boundary="?([^";\s]+)"?', content_type, flags=re.IGNORECASE)
    if match is None:
        return None
    return match.group(1)


def split_part(part: bytes) -> tuple[bytes, bytes] | None:
    for separator in (b"\r\n\r\n", b"\n\n"):
        split = part.split(separator, 1)
        if len(split) == 2:
            return split[0], split[1]
    return None


def extract_jpeg_bytes(body: bytes) -> bytes | None:
    start = body.find(b"\xff\xd8")
    if start < 0:
        return None

    image = body[start:]
    end = image.rfind(b"\xff\xd9")
    if end >= 0:
        return image[: end + 2]

    return image.rstrip(b"\r\n")



class AnprListener(threading.Thread):
    def __init__(self, config):
        super().__init__(daemon=True)
        self.camera_url = config['url']
        self.camera_user = config['user']
        self.camera_password = config['password']
        self.camera_id = config['id']
        self.camera_name = config['name']
        self.host = urlparse(self.camera_url).hostname
        self.direction = config.get('direction', '')
        self.dedupe_seconds = 15
        self.entry_lanes = config.get('entry_lanes', ['1'])
        self.exit_lanes = config.get('exit_lanes', ['2'])
        self.store = CaptureStore(config)
        self._stopping = threading.Event()
        self.status = {'id': self.camera_id, 'name': self.camera_name,
                       'host': self.host, 'direction': self.direction,
                       'online': False, 'message': 'Starting event listener'}

    def set_status(self, state, message, connected):
        self.status = {'id': self.camera_id, 'name': self.camera_name,
                       'host': self.host, 'direction': self.direction,
                       'online': connected, 'message': message}

    def stop(self) -> None:
        self._stopping.set()

    def run(self) -> None:
        if self.camera_url == "" or self.camera_user == "":
            self.set_status("error", "ANPR_CAMERA_URL and ANPR_CAMERA_USER are required.", False)
            return

        if self.camera_password == "":
            self.set_status("error", "Set the camera password environment variable in camera.env, then restart.", False)
            return

        while not self._stopping.is_set():
            try:
                self._listen_once()
            except requests.RequestException as error:
                self.set_status("error", "Camera connection failed; retrying", False)
            except Exception as error:  # noqa: BLE001 - keep the viewer alive
                self.set_status("error", "Event listener error; retrying", False)

            if self._stopping.is_set():
                break

            self.set_status("retrying", "Reconnecting to the camera in 5 seconds...", False)
            self._stopping.wait(5)

    def _listen_once(self) -> None:
        self.set_status("connecting", "Connecting to camera events", False)

        with requests.get(
            self.camera_url,
            auth=HTTPDigestAuth(self.camera_user, self.camera_password),
            headers={"Accept": "multipart/x-mixed-replace"},
            stream=True,
            timeout=(15, 30),
        ) as response:
            if response.status_code < 200 or response.status_code >= 300:
                raise requests.HTTPError(f"Camera returned HTTP {response.status_code}")

            content_type = response.headers.get("Content-Type", "")
            boundary = extract_boundary(content_type)
            if boundary is None:
                raise RuntimeError(f"Missing multipart boundary in Content-Type: {content_type}")

            self.set_status("listening", "Connected. Waiting for a vehicle in front of the camera.", True)

            delimiter = f"--{boundary}".encode("utf-8")
            buffer = b""
            raw = response.raw
            raw.decode_content = False
            # Older urllib3 versions only expose read1 on the underlying
            # http.client response. A fixed-size read can stall on quiet feeds.
            read_chunk = getattr(raw, "read1", None)
            if read_chunk is None:
                original = getattr(raw, "_original_response", None)
                read_chunk = getattr(original, "read1", None)

            while not self._stopping.is_set():
                chunk = read_chunk(8192) if read_chunk else raw.read(1)
                if not chunk:
                    break

                buffer += chunk
                if len(buffer) > 32 * 1024 * 1024:
                    raise RuntimeError("Camera multipart message exceeds 32 MB")

                while True:
                    position = buffer.find(delimiter)
                    if position < 0:
                        break

                    part = buffer[:position]
                    buffer = buffer[position + len(delimiter) :]

                    self._handle_part(part)

                    if buffer.startswith(b"--"):
                        self.set_status("stopped", "Camera ended the event stream.", False)
                        return

                    if buffer.startswith(b"\r\n"):
                        buffer = buffer[2:]
                    elif buffer.startswith(b"\n"):
                        buffer = buffer[1:]

            if not self._stopping.is_set():
                self.set_status("stopped", "Camera stream closed.", False)

    def _handle_part(self, part: bytes) -> None:
        part = part.lstrip(b"\r\n")
        if part in (b"", b"--"):
            return

        split = split_part(part)
        if split is None:
            image = extract_jpeg_bytes(part)
            if image:
                self._store_snapshot(image)
            return

        raw_headers, body = split
        headers = parse_headers(raw_headers.decode("latin-1", errors="replace"))
        content_type = headers.get("content-type", "text/plain").lower()
        image = extract_jpeg_bytes(body)

        if image is None and ("image/jpeg" in content_type or "image/jpg" in content_type):
            length = int(headers["content-length"]) if headers.get("content-length", "").isdigit() else len(body)
            image = body[: max(0, length)].rstrip(b"\r\n")

        if image:
            self._store_snapshot(image)
            return

        text_body = body.decode("utf-8", errors="replace")
        events = extract_events_from_body(text_body, content_type)
        if not events:
            return

        for event in events:
            self._handle_plate_event(event)
            if not parse_dahua_event(event)["plate_number"]:
                code = str(event.get("Code") or event.get("code") or "event")
                if code in {"NewFile", "TrafficManualSnap", "TrafficJunction"} or event.get("File"):
                    print(f"[{now_gmt3().strftime('%H:%M:%S')}] camera event without plate ({code})")

    def _store_snapshot(self, image: bytes) -> None:
        image_file = self.store.attach_snapshot(image)
        if image_file:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] plate crop saved {image_file}")

    def _handle_plate_event(self, event: dict[str, Any]) -> None:
        parsed = parse_dahua_event(event)
        plate = parsed["plate_number"]
        if not plate:
            return

        direction = self.direction or map_direction(parsed["lane"], self.entry_lanes, self.exit_lanes)
        capture, merged = self.store.add_plate(
            plate=plate,
            lane=parsed["lane"],
            captured_at=parsed["captured_at"],
            direction=direction,
            dedupe_seconds=self.dedupe_seconds,
        )

        if merged:
            lane = capture["lane"] if capture else (parsed["lane"] or "-")
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] merged {plate} lane={lane or '-'}")
            if capture and not capture.get("image_file"):
                self._grab_camera_snapshot()
            return

        if capture is None:
            return

        if not capture["image_file"]:
            self._grab_camera_snapshot()

        print(
            f"[{now_gmt3().strftime('%H:%M:%S')}] LIVE {plate} "
            f"lane={capture['lane'] or '-'} dir={capture['direction'] or '-'}"
        )

    def _grab_camera_snapshot(self) -> None:
        parsed = urlparse(self.camera_url)
        snapshot_url = f"{parsed.scheme}://{parsed.netloc}/cgi-bin/snapshot.cgi"

        try:
            response = requests.get(
                snapshot_url,
                auth=HTTPDigestAuth(self.camera_user, self.camera_password),
                timeout=8,
            )
        except requests.RequestException as error:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] snapshot download failed: {error}")
            return

        image = extract_jpeg_bytes(response.content)
        if response.status_code != 200 or image is None:
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] snapshot download HTTP {response.status_code}")
            return

        self._store_snapshot(image)




class CaptureStore:
    """One camera's matching state; durable records use unique IDs, not plates."""
    def __init__(self, config):
        self.config = config
        self.waiting, self.pending, self.recent = {}, {}, {}
        EVENT_DIR.mkdir(parents=True, exist_ok=True)

    def expire(self, now):
        for mapping, ttl in ((self.waiting, 10), (self.pending, 10), (self.recent, 15)):
            for key, (created, _) in list(mapping.items()):
                if now - created >= ttl:
                    del mapping[key]
            while len(mapping) > 20:
                del mapping[min(mapping, key=lambda key: mapping[key][0])]

    def persist(self, row):
        path = EVENT_DIR / (row['id'] + '.json')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(row))
        temp.replace(path)

    def save_image(self, row, crop):
        filename = row['id'] + '-plate.jpg'
        (EVENT_DIR.parent / filename).write_bytes(crop)
        row['image_file'] = filename
        self.persist(row)
        from anpr.integration import enrich_capture
        enrich_capture(dict(row), crop, EVENT_DIR.parent)

    def add_plate(self, plate, lane, captured_at, direction, dedupe_seconds):
        now = time.monotonic()
        self.expire(now)
        previous = self.recent.get(plate)
        if previous and now - previous[0] < dedupe_seconds:
            row = previous[1]
            known = ('entry', 'exit')
            opposite = direction in known and row['direction'] in known and direction != row['direction']
            if not opposite:
                if lane and not row['lane']:
                    row['lane'] = lane
                    self.persist(row)
                if direction in known and row['direction'] not in known:
                    row['direction'] = direction
                    self.persist(row)
                record_visit(row)
                return dict(row), True
        row = {'id': 'event-' + uuid.uuid4().hex,
               'plate': ''.join(c for c in plate if c in '0123456789'),
               'plate_identity': plate, 'raw_camera_text': plate,
               'camera_id': self.config['id'], 'camera_name': self.config['name'],
               'time': captured_at, 'lane': lane or '', 'direction': direction,
               'confidence': None, 'recognition': 'camera', 'trigger': 'event',
               'image_file': ''}
        self.persist(row)
        record_visit(row)
        self.recent[plate] = (now, row)
        self.waiting.pop(plate, None)
        image = self.pending.pop(plate, None)
        if image:
            self.save_image(row, image[1])
        else:
            self.waiting[plate] = (now, row)
        return dict(row), False

    def attach_snapshot(self, binary):
        extracted = extract_plate_image(binary)
        if extracted is None:
            return None
        plate, crop = extracted
        plate = normalize_plate(plate)
        now = time.monotonic()
        self.expire(now)
        waiting = self.waiting.pop(plate, None)
        if waiting is None:
            self.pending[plate] = (now, crop)
            return None
        row = waiting[1]
        self.save_image(row, crop)
        return row['image_file']


def configurations():
    path = Path(os.getenv('CAMERAS_FILE', 'cameras.json'))
    if path.exists():
        entries = json.loads(path.read_text())
    else:
        entries = [{'id': 'camera-1', 'name': 'Camera 1',
                    'url': os.getenv('ANPR_CAMERA_URL') or
                        f"http://{os.getenv('CAM_IP', '192.168.18.20')}/cgi-bin/eventManager.cgi?action=attach&codes=[All]",
                    'user': os.getenv('CAM_USER', 'admin'), 'password_env': 'CAM_PASS'}]
    if not isinstance(entries, list) or not entries:
        raise ValueError('cameras.json must contain a nonempty list of cameras')
    configs, ids = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Each camera must be an object')
        cid = entry.get('id')
        if not isinstance(cid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', cid) or cid in ids:
            raise ValueError('Camera IDs must be unique letters, digits, underscores or hyphens')
        ids.add(cid)
        url = entry.get('url', '')
        parsed = urlparse(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Camera URL must be HTTP(S), with credentials configured separately')
        configs.append({**entry, 'name': entry.get('name', cid),
                        'user': entry.get('user', 'admin'),
                        'password': os.getenv(entry.get('password_env', 'CAM_PASS'), '')})
    return configs


def recent(limit=20):
    rows = []
    for path in EVENT_DIR.glob('*.json'):
        try:
            from anpr.integration import read_metadata
            rows.append(read_metadata(json.loads(path.read_text()), EVENT_DIR.parent))
        except (OSError, ValueError):
            continue
    return sorted(rows, key=lambda row: row['time'], reverse=True)[:limit]
