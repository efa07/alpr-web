"""Read an Ethiopian plate crop with the trained YOLO character model.

Usage: python plate_reader.py best.pt plate.jpg
"""
import json
import sys

import numpy as np


def assemble(chars):
    """chars: list of (label, confidence, (x1, y1, x2, y2)) in pixels."""
    code, glyphs = None, []
    for label, conf, (x1, y1, x2, y2) in chars:
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        if label.startswith("code-"):
            if code is None or conf > code[1]:
                code = (label[5:], conf, center)
        elif label not in ("-", "None"):  # '-' is Amharic
            glyphs.append((label, conf, center, max(x2 - x1, y2 - y1)))
    if not glyphs:
        return {"code": code and code[0], "region": "", "number": "", "confidence": 0.0}

    # The serial number uses the large characters; region letters are smaller.
    tallest = np.percentile([g[3] for g in glyphs], 90)
    serial = [g for g in glyphs if g[3] >= 0.72 * tallest]
    region = [g for g in glyphs if g[3] < 0.72 * tallest]

    # Reading direction = the line through the serial (handles tilted and sideways plates).
    points = np.array([g[2] for g in serial])
    axis = np.array([1.0, 0.0])
    if len(serial) > 1:
        axis = np.linalg.svd(points - points.mean(0))[2][0]
    if code:
        if np.dot(code[2] - points.mean(0), axis) > 0:  # code badge comes first
            axis = -axis
    elif (axis[0] if abs(axis[0]) > abs(axis[1]) else axis[1]) < 0:
        axis = -axis
    down = np.array([-axis[1], axis[0]])

    serial.sort(key=lambda g: np.dot(g[2], axis))
    if len(region) > 1:  # stacked (top to bottom) or side by side (left to right)
        spread = np.ptp(np.array([g[2] for g in region]), axis=0)
        direction = max((axis, down), key=lambda d: abs(np.dot(spread, np.abs(d))))
        region.sort(key=lambda g: np.dot(g[2], direction))

    used = [g[1] for g in serial + region] + ([code[1]] if code else [])
    return {
        "code": code and code[0],
        "region": "".join(g[0] for g in region),
        "number": "".join(g[0] for g in serial),
        "confidence": round(float(min(used)), 3),  # weakest character
    }


def read_plate(model, image):
    result = model.predict(image, conf=0.25, agnostic_nms=True, verbose=False)[0]
    boxes = result.boxes
    return assemble([
        (result.names[int(c)], p, b)
        for c, p, b in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
    ])


if __name__ == "__main__":
    from ultralytics import YOLO

    print(json.dumps(read_plate(YOLO(sys.argv[1]), sys.argv[2])))
