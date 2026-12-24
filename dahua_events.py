"""Dahua HTTP event capture, adapted from ANPR-Testing (no RTSP required)."""
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from collections import deque
from hashlib import sha256

import requests
from requests.auth import HTTPDigestAuth
from plate_image import extract_plate_image
from visits import VisitStore

EVENT_DIR = Path('captures/events')
log = logging.getLogger(__name__)


def visit_store():
    # Keep SQLite outside the directory exposed through /captures.
    return VisitStore.for_captures(EVENT_DIR.parent)


def now_gmt3():
    return datetime.now(timezone(timedelta(hours=3)))

def now_iso():
    return now_gmt3().strftime('%Y-%m-%d %H:%M:%S GMT+3')

def map_direction(lane: str | None, entry_lanes: list[str], exit_lanes: list[str]) -> str:
    if lane is None or lane == "":
        return ""

    if lane in entry_lanes:
        return "entry"

    if lane in exit_lanes:
        return "exit"

    return "unknown"


VEHICLE_EVENT_CODES = {'TrafficJunction', 'TrafficGate', 'TrafficManualSnap', 'TrafficParking',
                       'TrafficParkingSpaceParking', 'TrafficParkingSpaceNoParking'}


def parse_dahua_event(event: dict[str, Any]) -> dict[str, Any] | None:
    code = event.get('Code') or event.get('code') or event.get('EventCode')
    if not isinstance(code, str) or code not in VEHICLE_EVENT_CODES:
        return None
    action = event.get('Action') or event.get('action')
    if isinstance(action, str) and action.lower() == 'stop':
        return None
    lane = next((str(event[key]) for key in ('Lane', 'lane', 'Channel', 'RoadwayNo')
                 if event.get(key) not in (None, '')), None)
    identifier = event.get('EventID') or event.get('EventId')
    event_id = str(identifier) if isinstance(identifier, (str, int)) and len(str(identifier)) <= 100 else None
    return {'lane': lane, 'event_id': event_id, 'captured_at': now_iso()}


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

    meta = {}
    for name in ('Code', 'action'):
        match = re.search(rf'(?:^|;){name}=([^;]+)', body)
        if match:
            meta[name] = match.group(1)
    events = data.get('Events')
    if isinstance(events, list):
        return [{**meta, **item} for item in events if isinstance(item, dict)]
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
        self.snapshot_on_event = config.get('snapshot_on_event', self.direction in ('entry', 'exit'))
        self.last_snapshot_attempt = -float('inf')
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
        self.store.passages.close()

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
        self.store.passages.close()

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
            # Use an explicit matching event ID if the camera includes it.
            event_id = headers.get('x-event-id') or headers.get('event-id')
            self._store_snapshot(image, event_id)
            return

        for event in extract_events_from_body(body.decode('utf-8', errors='replace'), content_type):
            self._handle_vehicle_event(event)

    def _store_snapshot(self, image: bytes, event_id=None) -> None:
        if self.store.attach_snapshot(image, event_id):
            print(f"[{now_gmt3().strftime('%H:%M:%S')}] plate crop queued for local OCR: {self.camera_id}")

    def _handle_vehicle_event(self, event: dict[str, Any]) -> None:
        parsed = parse_dahua_event(event)
        if parsed is None:
            return
        direction = self.direction or map_direction(parsed['lane'], self.entry_lanes, self.exit_lanes)
        row = self.store.add_event(parsed['lane'], parsed['captured_at'], direction, parsed['event_id'])
        if row and not row['image_file'] and self.snapshot_on_event and self.direction in ('entry', 'exit'):
            now = time.monotonic()
            if now - self.last_snapshot_attempt >= 2:
                self.last_snapshot_attempt = now
                self._grab_gate_snapshot(row)

    def _grab_gate_snapshot(self, row):
        # A live snapshot is a new observation from this dedicated gate, not
        # proof that it depicts the vehicle in the preceding event.
        parsed = urlparse(self.camera_url)
        url = f'{parsed.scheme}://{parsed.netloc}/cgi-bin/snapshot.cgi'
        image = self._read_gate_snapshot(url, timeout=3)
        if not image:
            return
        captured_at = now_iso()
        if extract_plate_image(image):
            self.store.attach_live_snapshot(row, image, captured_at=captured_at)
            return

        from anpr.config import load_config
        from anpr.detector import locate_single_plate_jpeg
        from anpr.recognition.consensus import same_plate_track

        crops = []
        box = None
        try:
            first = locate_single_plate_jpeg(image)
            if not first:
                return
            crop, box = first
            crops.append(crop)
            config = load_config(self.camera_id)
            deadline = time.monotonic() + config.observation_window_ms / 1000
            for _ in range(config.best_frames - 1):
                remaining = deadline - time.monotonic()
                if remaining <= .12 or self._stopping.wait(.12):
                    break
                frame = self._read_gate_snapshot(url, timeout=min(.35, remaining - .12))
                if not frame or time.monotonic() > deadline:
                    break
                if frame == image:
                    continue
                next_plate = locate_single_plate_jpeg(frame)
                if not next_plate or not same_plate_track(box, next_plate[1]):
                    break
                crops.append(next_plate[0])
                box = next_plate[1]
        except Exception:
            log.exception('Could not track plate in gate snapshots for %s', self.camera_id)
        if crops:
            self.store.save_live_crops(row, crops, captured_at, box=box)

    def _read_gate_snapshot(self, url, timeout):
        try:
            with requests.get(url, auth=HTTPDigestAuth(self.camera_user, self.camera_password),
                              timeout=(timeout, timeout), stream=True) as response:
                response.raise_for_status()
                data = bytearray()
                deadline = time.monotonic() + timeout
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > 8*1024*1024 or time.monotonic() > deadline:
                        return
        except requests.RequestException:
            log.warning('Could not fetch live plate snapshot from camera %s', self.camera_id)
            return
        return extract_jpeg_bytes(bytes(data))



class CaptureStore:
    """Pair event metadata with images on one camera's stream, without plate text."""

    pair_seconds = 3
    limit = 20

    def __init__(self, config):
        from anpr.gate_passages import GatePassages

        self.config = config
        self.waiting = deque(maxlen=self.limit)
        self.images = deque(maxlen=self.limit)
        self.seen_events = deque(maxlen=self.limit)
        self.seen_images = deque(maxlen=self.limit)
        self.seen_scenes = deque(maxlen=self.limit)
        self.passages = GatePassages(self.save_image, self.retain_crops, self.refine_photo)
        EVENT_DIR.mkdir(parents=True, exist_ok=True)

    def expire(self, now):
        for queue in (self.waiting, self.images):
            while queue and now - queue[0][0] >= self.pair_seconds:
                queue.popleft()
        for queue in (self.seen_events, self.seen_images, self.seen_scenes):
            while queue and now - queue[0][0] >= 15:
                queue.popleft()

    def persist(self, row):
        path = EVENT_DIR / (row['id'] + '.json')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(row))
        temp.replace(path)

    def new_row(self, lane, captured_at, direction):
        return {'id': 'event-' + uuid.uuid4().hex, 'plate': '',
                'camera_id': self.config['id'], 'camera_name': self.config['name'],
                'time': captured_at, 'lane': lane or '', 'direction': direction,
                'confidence': None, 'recognition': 'local_pending', 'trigger': 'event',
                'image_file': ''}

    def collect_images(self, row, crops, *, box=None):
        capture_id = self.passages.collect(row, crops, box)
        if capture_id is None:
            return None
        row['image_file'] = capture_id + '-plate.jpg'
        return row['image_file']

    def retain_crops(self, crops, limit, *, minimum_quality=.45):
        from anpr.integration import gate_observations

        return [crop for crop, _ in gate_observations(crops, self.config['id'], limit=limit,
                                                     minimum_quality=minimum_quality)]

    def refine_photo(self, row, crops, done):
        from anpr.integration import gate_observations

        info = visit_store().capture_details([row['id']]).get(row['id'])
        if not info or info['verified_plate'] or info['photo_revision'] is None:
            done()
            return
        ranked = gate_observations(crops, self.config['id'], minimum_quality=.60)
        if not ranked or ranked[0][1].quality['quality_score'] < info['photo_revision'] + .03:
            done()
            return
        self.save_image(row, crops, on_rejected=done, expected_plate=info['plate'], on_completed=done, ranked=ranked)

    def save_image(self, row, crops, *, on_rejected, on_early_ready=None, expected_plate=None,
                   on_completed=None, ranked=None):
        from anpr.integration import enrich_capture, gate_observations

        row = row.copy()
        row.pop('_camera_event_id', None)
        filename = row['id'] + '-plate.jpg'
        row['image_file'] = filename
        root = EVENT_DIR.parent

        def publish_unassigned(crop):
            (root / filename).write_bytes(crop)
            self.persist(row)
            visit_store().save_other(row)

        def publish_confirmed(crop, result, plate, score):
            def save(capture_id, update_photo=True, earlier_time=None):
                event_file = EVENT_DIR / (capture_id + '.json')
                target = (json.loads(event_file.read_text()) if event_file.exists()
                          else {**row, 'id': capture_id, 'image_file': capture_id + '-plate.jpg'})
                if earlier_time:
                    target['time'] = earlier_time
                if update_photo:
                    photo = root / target['image_file']
                    metadata = root / 'recognition' / (capture_id + '.json')
                    metadata.parent.mkdir(exist_ok=True)
                    for path, contents in ((photo, crop), (metadata, json.dumps(result, ensure_ascii=False).encode())):
                        temporary = path.with_suffix('.tmp')
                        temporary.write_bytes(contents)
                        temporary.replace(path)
                if capture_id == row['id'] or earlier_time:
                    self.persist(target)

            visit_store().record_gate_capture({**row, 'plate_identity': plate, 'local_recognition': result}, score, save)
            if on_completed:
                on_completed()

        if row['direction'] in ('entry', 'exit'):
            if ranked is None:
                ranked = gate_observations(crops, self.config['id'], minimum_quality=.60 if on_early_ready else .45)
            if len(ranked) >= (2 if on_early_ready else 1):
                enrich_capture(row, ranked[0][0], root,
                               ranked_crops=ranked, on_selected=publish_confirmed, on_rejected=on_rejected,
                               on_early_ready=on_early_ready, expected_plate=expected_plate)
            else:
                on_rejected()
        elif crops:
            publish_unassigned(crops[0])
            enrich_capture(row, crops[0], root)

    @staticmethod
    def take(items, event_id):
        if event_id is not None:
            matches = [item for item in items if item[1] == event_id]
            if len(matches) == 1:
                items.remove(matches[0])
                return matches[0]
            if any(item[1] is not None for item in items):
                return None
        if len(items) == 1:
            item = items[0]
            if event_id is None or item[1] is None:
                return items.popleft()
        return None

    def add_event(self, lane, captured_at, direction, event_id=None):
        now = time.monotonic()
        self.expire(now)
        if event_id is not None:
            if any(seen == event_id for _, seen in self.seen_events):
                return
            self.seen_events.append((now, event_id))
        row = self.new_row(lane, captured_at, direction)
        if event_id is not None:
            row['_camera_event_id'] = event_id
        known = self.passages.event_row(event_id)
        if known:
            row['image_file'] = known['id'] + '-plate.jpg'
            return row
        matching = [item for item in self.images if event_id is not None and item[1] == event_id]
        if matching:
            for item in matching:
                self.images.remove(item)
        else:
            image = self.take(self.images, event_id)
            if image:
                matching = [image]
        if matching:
            self.collect_images(row, [item[2] for item in matching])
        else:
            self.waiting.append((now, event_id, row))
        return row

    def new_crop(self, binary, *, allow_scene=False):
        now = time.monotonic()
        self.expire(now)
        crop = extract_plate_image(binary)
        if crop is None and allow_scene:
            scene_key = sha256(binary).digest()
            if any(seen == scene_key for _, seen in self.seen_scenes):
                return None
            self.seen_scenes.append((now, scene_key))
            from anpr.detector import crop_single_plate_jpeg
            try:
                crop = crop_single_plate_jpeg(binary)
            except Exception:
                log.exception('Local plate detection failed for camera %s', self.config['id'])
                return None
        if crop is None:
            return None
        digest = sha256(crop).digest()
        if any(seen == digest for _, seen in self.seen_images):
            return None
        self.seen_images.append((now, digest))
        return crop

    def attach_live_snapshot(self, row, binary, *, captured_at=None):
        crop = self.new_crop(binary, allow_scene=True)
        if crop is None:
            return None
        return self.save_live_crops(row, [crop], captured_at or now_iso(), already_seen=True)

    def save_live_crops(self, row, crops, captured_at, *, already_seen=False, box=None):
        if not already_seen:
            now = time.monotonic()
            self.expire(now)
            previous = {digest for _, digest in self.seen_images}
            unique = {sha256(crop).digest(): crop for crop in crops}
            crops = [crop for digest, crop in unique.items() if digest not in previous]
            if not crops:
                return None
            self.seen_images.extend((now, digest) for digest in unique if digest not in previous)
        live_row = {**row, 'time': captured_at, 'lane': '', 'capture_source': 'gate_snapshot'}
        for item in list(self.waiting):
            if item[2]['id'] == row['id']:
                self.waiting.remove(item)
                break
        return self.collect_images(live_row, crops, box=box)

    def attach_snapshot(self, binary, event_id=None):
        direction = self.config.get('direction')
        crop = self.new_crop(binary, allow_scene=direction in ('entry', 'exit'))
        if crop is None:
            return None
        known = self.passages.event_row(event_id)
        if known:
            self.collect_images(known, [crop])
            return None
        now = time.monotonic()
        waiting = self.take(self.waiting, event_id)
        if waiting:
            row = waiting[2]
            if event_id is not None:
                row['_camera_event_id'] = event_id
            return self.collect_images(row, [crop])
        if direction in ('entry', 'exit'):
            # On a dedicated gate stream, the image itself establishes direction.
            # Avoid attaching it to an arbitrary event if multiple are pending.
            row = self.new_row(None, now_iso(), direction)
            if event_id is not None:
                row['_camera_event_id'] = event_id
            return self.collect_images(row, [crop])
        if self.waiting:
            # Without a direction or reliable pairing key, discard the association.
            return None
        self.images.append((now, event_id, crop))
        return None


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
        if 'snapshot_on_event' in entry and type(entry['snapshot_on_event']) is not bool:
            raise ValueError('snapshot_on_event must be boolean')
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
            row = json.loads(path.read_text())
            if not row.get('image_file'):
                continue
            rows.append(read_metadata(row, EVENT_DIR.parent))
        except (OSError, ValueError):
            continue
    return sorted(rows, key=lambda row: row['time'], reverse=True)[:limit]
