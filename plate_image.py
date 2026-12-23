"""Read the dedicated plate JPEG appended by the Dahua ANPR camera."""

import struct
from io import BytesIO
from math import hypot
from statistics import median

from PIL import Image


def extract_plate_image(snapshot: bytes) -> tuple[str, bytes] | None:
    """Return the camera's plate number and straightened crop, never the scene."""
    try:
        with Image.open(BytesIO(snapshot), formats=["JPEG"]) as scene:
            # This firmware uses a 2044-byte binary JPEG comment. Offsets are
            # relative to the start of the comment, except the JPEG position,
            # which is relative to the start of the entire snapshot.
            metadata = next(
                (data for marker, data in scene.applist
                 if marker == "COM" and len(data) == 2044 and data.startswith(b"\x01\x10\x00\xee")),
                None,
            )
            if metadata is None:
                return None

            plate = metadata[20:40].split(b"\0", 1)[0].decode("ascii").strip()
            offset, length = struct.unpack_from("<II", metadata, 368)
            if not plate or offset < 2 or not 0 < length <= len(snapshot) - offset:
                return None
            if snapshot[offset - 2:offset] != b"\xff\xd9":
                return None

            crop = snapshot[offset:offset + length]
            if not crop.startswith(b"\xff\xd8") or crop.find(b"\xff\xd9") != length - 2:
                return None
            with Image.open(BytesIO(crop), formats=["JPEG"]) as image:
                if image.width > scene.width // 2 or image.height > scene.height // 2:
                    return None
                image.load()
                return plate, crop  # Preserve original compressed bytes; rectify only as an OCR variant.
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        # Incomplete frames or a different camera format must not save a scene.
        return None


def _fit_edge(points: list[tuple[int, int]]) -> tuple[float, float] | None:
    """Robust line fit to ignore reflections and gaps in the plate border."""
    if len(points) < 8:
        return None
    samples = points[::max(1, len(points) // 48)]
    span = (points[-1][0] - points[0][0]) / 3
    slopes = [(v - y) / (u - x) for x, y in samples for u, v in samples if u - x >= span]
    slope = median(slopes)
    intercept = median(y - slope * x for x, y in points)
    if sum(abs(y - slope * x - intercept) <= 2 for x, y in points) < len(points) * 0.55:
        return None
    return slope, intercept


def _plate_quad(image: Image.Image) -> tuple[float, ...] | None:
    """Locate the reflective face of a plate within a Dahua thumbnail."""
    w, h = image.size
    if not (48 <= w <= 1024 and 20 <= h <= 512):
        return None
    gray = image.convert("L")
    values = sorted(gray.getdata())
    dark, bright = values[len(values) // 5], values[len(values) * 93 // 100]
    if bright - dark < 45:
        return None
    threshold = (dark + bright) / 2
    pixels = gray.load()
    upper, lower = [], []
    for x in range(w):
        ys = [y for y in range(h) if pixels[x, y] >= threshold]
        if len(ys) >= h * 0.14:
            upper.append((x, ys[0]))
            lower.append((x, ys[-1] + 1))
    if len(upper) < w * 0.5:
        return None
    top, bottom = _fit_edge(upper), _fit_edge(lower)
    if top is None or bottom is None:
        return None

    # Sample across the face at equal fractions of its height. This keeps
    # each scan between the sloping edges even on a steeply tilted plate.
    left, right = [], []
    for step in range(3, 28):
        row = []
        for x, _ in upper:
            y0 = top[0] * x + top[1]
            y1 = bottom[0] * x + bottom[1]
            y = round(y0 + (y1 - y0) * step / 30)
            if 0 <= y < h and pixels[x, y] >= threshold:
                row.append(x)
        if row:
            left.append((step, row[0]))
            right.append((step, row[-1] + 1))
    start, end = _fit_edge(left), _fit_edge(right)
    if start is None or end is None:
        return None

    def corner(side, edge, step):
        x = side[0] * step + side[1]
        return x, edge[0] * x + edge[1]

    tl = corner(start, top, 0)
    bl = corner(start, bottom, 30)
    br = corner(end, bottom, 30)
    tr = corner(end, top, 0)
    if any(not (0 <= x <= w and 0 <= y <= h) for x, y in (tl, bl, br, tr)):
        return None
    if min(tr[0] - tl[0], br[0] - bl[0]) < w * 0.55:
        return None
    if min(bl[1] - tl[1], br[1] - tr[1]) < h * 0.28:
        return None
    return tl + bl + br + tr


def straighten_plate(image: Image.Image, original: bytes) -> bytes:
    """Map the plate corners to a rectangle, preserving uncertain crops."""
    quad = _plate_quad(image)
    if quad is None:
        return original
    x0, y0, x1, y1, x2, y2, x3, y3 = quad
    width = round((hypot(x3 - x0, y3 - y0) + hypot(x2 - x1, y2 - y1)) / 2)
    height = round((hypot(x1 - x0, y1 - y0) + hypot(x2 - x3, y2 - y3)) / 2)
    if width >= image.width - 2 and height >= image.height - 2:
        return original
    result = image.transform((width, height), Image.Transform.QUAD, quad, Image.Resampling.BICUBIC)
    output = BytesIO()
    result.save(output, "JPEG", quality=97, subsampling=0)
    return output.getvalue()
