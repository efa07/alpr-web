"""Find reflective plate boundaries on a bounded detection thumbnail."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Boundary:
    corners: np.ndarray
    score: float
    method: str


def ordered(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    # Angular order gives a non-crossing cycle. Orient its long edge across the image.
    center = points.mean(axis=0)
    angles = np.arctan2(*(points - center)[:, ::-1].T)
    points = points[np.argsort(angles)]
    start = int(np.argmin(points.sum(axis=1)))
    points = np.roll(points, -start, axis=0)
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 80:
        return None
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if lengths[0] + lengths[2] < lengths[1] + lengths[3]:
        points = np.roll(points, -1, axis=0)
        if points[1, 0] < points[0, 0]:
            points = np.roll(points, -2, axis=0)
    return points


def dimensions(corners):
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return round((edges[0] + edges[2])/2), round((edges[1] + edges[3])/2)


def warp(image, corners):
    width, height = dimensions(corners)
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target),
                               (width, height), flags=cv2.INTER_CUBIC)


def detect(image, config, debug=None):
    height, width = image.shape[:2]
    scale = min(1, config.detection_width / max(height, width))
    preview = (cv2.resize(image, (max(1, round(width*scale)), max(1, round(height*scale))),
                          interpolation=cv2.INTER_AREA) if scale < 1 else image)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if min(gray.shape) < 16:
        return []
    threshold, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, highlights = cv2.threshold(gray, min(215, threshold+25), 255, cv2.THRESH_BINARY)
    contrast = cv2.createCLAHE(2.0, (6, 6)).apply(gray)
    adaptive = cv2.adaptiveThreshold(contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 21, -5)
    edges = cv2.Canny(contrast, 55, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    masks = (bright, cv2.morphologyEx(highlights, cv2.MORPH_CLOSE, kernel),
             cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel),
             cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel),
             cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel))
    if debug is not None:
        debug.update(grayscale=gray, plate_mask=bright, edges=edges)
    candidates = []
    seen = set()
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if not config.min_plate_area * gray.size <= hull_area <= .97 * gray.size:
                continue
            perimeter = cv2.arcLength(hull, True)
            quads = []
            for epsilon in (.018, .029, .048):
                quad = cv2.approxPolyDP(hull, perimeter * epsilon, True)
                if len(quad) == 4:
                    quads.append((quad, 'perspective'))
                    break
            quads.append((cv2.boxPoints(cv2.minAreaRect(hull)), 'rotated_rectangle'))
            for quad, method in quads:
                pts = ordered(quad)
                if pts is None:
                    continue
                identity = tuple(np.rint(pts).astype(int).flat)
                if identity in seen:
                    continue
                seen.add(identity)
                w, h = dimensions(pts)
                coverage = cv2.contourArea(pts)/gray.size
                if h < 15 or not 1.25 <= w/h <= 7 or not .96 >= coverage >= config.min_plate_area:
                    continue
                if np.any(pts < -2) or np.any(pts >= np.array(gray.shape[::-1]) + 2):
                    continue
                footprint = np.zeros_like(gray)
                cv2.fillConvexPoly(footprint, np.rint(pts).astype(np.int32), 255)
                inside = gray[footprint != 0]
                if inside.size == 0:
                    continue
                histogram = np.cumsum(np.bincount(inside, minlength=256))
                p20, p75 = np.searchsorted(histogram, [.20*inside.size, .75*inside.size])
                ring = cv2.dilate(footprint, kernel) > footprint
                contrast_out = p75 - np.median(gray[ring]) if ring.any() else 0
                if p75 < 75 or p75-p20 < 24:
                    continue
                rim = cv2.morphologyEx(footprint, cv2.MORPH_GRADIENT, kernel)
                border_support = np.count_nonzero(edges & rim) / max(1, np.count_nonzero(rim))
                rectangularity = min(cv2.contourArea(pts), hull_area)/max(cv2.contourArea(pts), hull_area)
                border_cut = (np.min(pts[:, 0]) < 2 or np.min(pts[:, 1]) < 2 or
                              np.max(pts[:, 0]) >= gray.shape[1]-2 or np.max(pts[:, 1]) >= gray.shape[0]-2)
                score = (.25*rectangularity + .22*np.clip(contrast_out/80, 0, 1)
                         + .18*np.clip((p75-p20)/100, 0, 1) + .16*np.clip(border_support/.23, 0, 1)
                         + .12*np.clip(coverage/.30, 0, 1) + .07*(method == 'perspective') - .20*border_cut)
                candidates.append(Boundary((pts / scale).astype(np.float32), float(score), method))
    filtered = []
    for candidate in sorted(candidates, key=lambda item: -item.score):
        if any(cv2.intersectConvexConvex(candidate.corners, other.corners)[0] /
               max(cv2.contourArea(candidate.corners), cv2.contourArea(other.corners)) > .84
               for other in filtered):
            continue
        filtered.append(candidate)
        if len(filtered) == config.max_boundaries:
            break
    return filtered
