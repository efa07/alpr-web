"""Collect frames for a short time before publishing a single gate capture."""
from collections import deque
from dataclasses import dataclass, field
import logging
from threading import Lock, Timer
import time

import cv2
import numpy as np

from .recognition.consensus import same_plate_track

log = logging.getLogger(__name__)


def plate_sample(crop):
    gray = cv2.imdecode(np.frombuffer(crop, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    sample = cv2.resize(gray, (144, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    deviation = sample.std()
    return (sample - sample.mean()) / deviation if deviation >= 12 else None


def matches_sample(a, b, *, tracked):
    if a is None or b is None:
        return False
    matrix = np.eye(2, 3, dtype=np.float32)
    try:
        score, matrix = cv2.findTransformECC(a, b, matrix, cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, .001))
    except cv2.error:
        return False
    if score < (.82 if tracked else .94):
        return False
    aligned = cv2.warpAffine(b, matrix, (144, 48), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # Well-aligned crops should agree locally too, including on a single changed glyph.
    threshold = .88 if score >= .94 else .37
    informative = 0
    for left in range(7, 117, 8):
        a_section = a[7:-7, left:left + 20]
        b_section = aligned[7:-7, left:left + 20]
        a_centered = a_section - a_section.mean()
        b_centered = b_section - b_section.mean()
        a_scale = np.linalg.norm(a_centered)
        b_scale = np.linalg.norm(b_centered)
        blank = .12 * np.sqrt(a_section.size)
        if max(a_scale, b_scale) < blank:
            continue
        if min(a_scale, b_scale) < blank or np.sum(a_centered * b_centered) < threshold * a_scale * b_scale:
            return False
        informative += 1
    return informative >= 3


@dataclass(eq=False)
class Passage:
    row: dict
    started: float
    last_seen: float
    sample: object
    box: object
    event_ids: dict = field(default_factory=dict)
    crops: list = field(default_factory=list)
    timer: Timer | None = None
    early_crops: tuple = ()
    checking_early: bool = False
    deadline_reached: bool = False
    refining: bool = False


class GatePassages:
    quiet_seconds = 3.4
    window_seconds = 20
    reappearance_seconds = 12
    event_seconds = 30
    max_passages = 64
    max_crops = 10

    def __init__(self, publish, retain_crops, refine=None):
        self.publish = publish
        self.retain_crops = retain_crops
        self.refine = refine
        self.pending = {}
        self.recent = deque(maxlen=self.max_passages)
        self.lock = Lock()
        self.closed = False

    def collect(self, row, crops, box=None):
        now = time.monotonic()
        sample = plate_sample(crops[-1])
        event_id = row.get('_camera_event_id')
        early = ()
        refine = False
        with self.lock:
            if self.closed:
                return None
            passages = [*self.pending.values(), *self.recent]
            match = self.find_passage(passages, row, event_id, now, sample, box)
            if match is None:
                if len(self.pending) >= self.max_passages:
                    log.warning('Too many active capture windows for %s', row['camera_id'])
                    return None
                match = Passage(row.copy(), now, now, sample, box)
                self.pending[row['id']] = match
            match.last_seen = now
            if sample is not None and (box is not None or match.box is None):
                match.sample, match.box = sample, box
            if event_id is not None:
                match.event_ids = {
                    key: seen for key, seen in match.event_ids.items() if now - seen < self.event_seconds
                }
                match.event_ids[event_id] = now
            capture_id = match.row['id']
            if capture_id in self.pending and now - match.started < self.window_seconds:
                match.crops = list(dict.fromkeys([*match.crops, *crops]))
                if len(match.crops) > self.max_crops:
                    match.crops = self.retain_crops(match.crops, self.max_crops)
                if match.timer is None:
                    remaining = max(0, match.started + self.window_seconds - time.monotonic())
                    match.timer = Timer(remaining, self.finish, (capture_id,))
                    match.timer.daemon = True
                    match.timer.start()
                early = self.prepare_early(match)
            elif self.refine and match in self.recent and not match.refining:
                match.refining = True
                refine = True
        if early:
            self.publish_early(match, early)
        if refine:
            self.refine_passage(match, crops)
        return capture_id

    def refine_passage(self, passage, crops):
        def done():
            with self.lock:
                passage.refining = False

        try:
            self.refine(passage.row, crops, done)
        except Exception:
            done()
            log.exception('Could not check for a clearer photo for %s', passage.row['id'])

    def event_row(self, event_id):
        if event_id is None:
            return None
        now = time.monotonic()
        with self.lock:
            for passage in [*self.pending.values(), *self.recent]:
                seen = passage.event_ids.get(event_id)
                if seen is not None and now - seen < self.event_seconds:
                    return {**passage.row, '_camera_event_id': event_id}
        return None

    def find_passage(self, passages, row, event_id, now, sample, box):
        candidates = [
            passage for passage in passages
            if passage.row['direction'] == row['direction']
            and (not row['lane'] or not passage.row['lane'] or row['lane'] == passage.row['lane'])
        ]
        for passage in candidates:
            seen = passage.event_ids.get(event_id)
            if seen is not None and now - seen < self.event_seconds:
                return passage

        # Time only bounds the comparison. A nearby plate must also look alike.
        if row['direction'] not in ('entry', 'exit'):
            return None
        nearby = [
            passage for passage in candidates
            if now - passage.last_seen < self.reappearance_seconds
            or now - passage.started < self.window_seconds
        ]
        matches = []
        for passage in sorted(nearby, key=lambda candidate: candidate.last_seen, reverse=True):
            # A longer gap or a change in position requires the stricter appearance check.
            tracked = (now - passage.last_seen < self.quiet_seconds
                       and box is not None and passage.box is not None and same_plate_track(box, passage.box))
            if matches_sample(passage.sample, sample, tracked=tracked):
                matches.append(passage)
        return matches[0] if len(matches) == 1 else None

    def remove_pending(self, capture_id):
        passage = self.pending.pop(capture_id)
        passage.timer.cancel()
        self.recent.append(passage)
        return passage

    def finish(self, capture_id):
        with self.lock:
            passage = self.pending.get(capture_id)
            if passage is None:
                return
            if passage.checking_early:
                passage.deadline_reached = True
                return
            passage = self.remove_pending(capture_id)
        self.publish_passage(passage)

    def prepare_early(self, passage):
        if (self.closed or passage.checking_early or passage.deadline_reached
                or passage.row['direction'] not in ('entry', 'exit') or len(passage.crops) < 2):
            return ()
        crops = tuple(self.retain_crops(passage.crops, None, minimum_quality=.60))
        if len(crops) < 2 or crops == passage.early_crops:
            return ()
        passage.early_crops = crops
        passage.checking_early = True
        return crops

    def publish_early(self, passage, crops):
        capture_id = passage.row['id']

        def ready():
            with self.lock:
                if self.pending.get(capture_id) is not passage:
                    return False
                self.remove_pending(capture_id)
                passage.crops = []
                passage.early_crops = ()
                return True

        def reject():
            followup = ()
            final = False
            with self.lock:
                if self.pending.get(capture_id) is passage:
                    passage.checking_early = False
                    final = passage.deadline_reached
                    if not final:
                        followup = self.prepare_early(passage)
                elif passage in self.recent:
                    self.recent.remove(passage)
            if final:
                self.finish(capture_id)
            elif followup:
                self.publish_early(passage, followup)

        try:
            self.publish(passage.row, crops, on_rejected=reject, on_early_ready=ready)
        except Exception:
            reject()
            log.exception('Could not check gate capture %s early', capture_id)

    def publish_passage(self, passage):
        crops, passage.crops = passage.crops, []
        passage.early_crops = ()

        def reject():
            with self.lock:
                if passage in self.recent:
                    self.recent.remove(passage)

        try:
            self.publish(passage.row, crops, on_rejected=reject)
        except Exception:
            reject()
            log.exception('Could not publish gate capture %s', passage.row['id'])

    def flush(self):
        with self.lock:
            pending = list(self.pending)
        for capture_id in pending:
            self.finish(capture_id)

    def close(self):
        now = time.monotonic()
        with self.lock:
            self.closed = True
            due = []
            for key, passage in list(self.pending.items()):
                if now - passage.started >= self.window_seconds:
                    due.append(key)
                else:
                    self.remove_pending(key)
        for capture_id in due:
            self.finish(capture_id)
