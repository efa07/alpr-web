"""Normalized, persistent capture line and single-plate crossing detection."""
import json
import math
import threading
from pathlib import Path

PATH = Path('capture-line.json')
_lock = threading.Lock()


def validate(line):
    if line is None:
        return None
    if not isinstance(line, list) or len(line) != 2:
        raise ValueError('Choose two endpoints for the line.')
    for point in line:
        if not isinstance(point, list) or len(point) != 2 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in point
        ):
            raise ValueError('Line points must be inside the camera image.')
    if math.dist(*line) < .05:
        raise ValueError('Draw a longer line.')
    return tuple(tuple(p) for p in line)


try:
    _line = validate(json.loads(PATH.read_text()))
except (OSError, ValueError, TypeError):
    _line = None


def get_line():
    return _line


def set_line(line):
    global _line
    value = validate(line)
    with _lock:
        temp = PATH.with_suffix('.tmp')
        temp.write_text(json.dumps(value))
        temp.replace(PATH)
        _line = value
    return value


class Crossing:
    def __init__(self):
        self.previous = None
        self.fired = False

    def update(self, point, line):
        if self.fired:
            return False
        a, b = line
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        distance = (dx * (point[1] - a[1]) - dy * (point[0] - a[0])) / length
        # Ignore a narrow band around the line to suppress detector jitter.
        if abs(distance) < .008:
            return False
        old = self.previous
        self.previous = (point, distance)
        if old is None or old[1] * distance >= 0:
            return False
        t = old[1] / (old[1] - distance)
        hit = tuple(old[0][i] + t * (point[i] - old[0][i]) for i in (0, 1))
        along = ((hit[0]-a[0])*dx + (hit[1]-a[1])*dy) / length**2
        if 0 <= along <= 1:
            self.fired = True
            return True
        return False
