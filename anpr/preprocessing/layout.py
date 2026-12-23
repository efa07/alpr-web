"""Find the dominant serial row without using recognized text or positions."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Component:
    x: int
    y: int
    w: int
    h: int
    density: float
    stroke: float
    circular: bool = False

    @property
    def bottom(self):
        return self.y + self.h

    @property
    def right(self):
        return self.x + self.w

    @property
    def center(self):
        return self.x + self.w/2


@dataclass
class Row:
    components: list[Component]
    bounds: tuple[int, int, int, int]
    score: float
    skew: float


def _components(mask, trim_x, trim_y, plate_height):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    components = []
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (h < max(2, plate_height*.085) or h > .94*plate_height or w < 2 or
                w > 3*h or area < max(4, .10*w*h) or area > .95*w*h
                or (w > .8*h and (x == 0 or x+w == mask.shape[1]))):
            continue
        patch = np.uint8(labels[y:y+h, x:x+w] == idx) * 255
        peak = float(distance[y:y+h, x:x+w][patch != 0].max())
        contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circle = False
        if .75 <= w/h <= 1.25 and len(contours) == 1:
            perimeter = cv2.arcLength(contours[0], True)
            circle = perimeter > 0 and 4*np.pi*cv2.contourArea(contours[0])/perimeter**2 > .80
        components.append(Component(int(x+trim_x), int(y+trim_y), int(w), int(h), area/(w*h), peak, circle))
    return components


def _rows(components, width, height, config):
    plausible = [c for c in components if c.h >= max(7, config.min_relative_height*height)]
    rows = {}
    seen = set()
    for anchor in plausible:
        for slope in (0., -.12, .12, -.24, .24):
            compatible = [c for c in plausible if .68 <= c.h / anchor.h <= 1.43
                          and abs(c.bottom-anchor.bottom - slope*(c.center-anchor.center)) < .24*anchor.h
                          and .42 <= c.stroke / max(anchor.stroke, .01) <= 2.4
                          and (not c.circular or c.h >= .85*anchor.h)]
            compatible.sort(key=lambda c: c.x)
            runs = [[]]
            for comp in compatible:
                if runs[-1] and comp.x-runs[-1][-1].right > config.max_gap_heights*anchor.h:
                    runs.append([])
                runs[-1].append(comp)
            for run in runs:
                if len(run) < config.min_row_components:
                    continue
                key = tuple((c.x, c.y, c.w, c.h) for c in run)
                if key in seen:
                    continue
                seen.add(key)
                x0 = min(c.x for c in run)
                x1 = max(c.right for c in run)
                if x1-x0 < .24*width:
                    continue
                y0 = min(c.y for c in run)
                y1 = max(c.bottom for c in run)
                centers = np.array([c.center for c in run])
                baselines = np.array([c.bottom for c in run])
                med_height = float(np.median([c.h for c in run]))
                cx = centers-centers.mean()
                by = baselines-baselines.mean()
                fit = float(np.dot(cx, by)/max(1, np.dot(cx, cx)))
                residual = float(np.mean(np.abs(by-fit*cx))/med_height)
                if abs(fit) > .29 or residual > .16:
                    continue
                coverage = sum(c.w for c in run) / max(x1-x0, 1)
                height_consistency = 1 - min(1, float(np.std([c.h for c in run])/med_height)*3)
                stroke_consistency = 1 - min(1, float(np.std([c.stroke for c in run])/max(1, np.mean([c.stroke for c in run]))))
                score = (.25*min(1, med_height/height*1.7) + .25*min(1, len(run)/6)
                         + .18*min(1, (x1-x0)/width*1.65) + .11*min(1, coverage)
                         + .07*height_consistency + .06*stroke_consistency + .08*(1-min(1, residual*4)))
                bounds = x0,y0,x1,y1
                rows[bounds] = Row(run, bounds, float(score), float(np.degrees(np.arctan(fit))))
    return sorted(rows.values(), key=lambda row: -row.score)


def select_rows(gray, config):
    height, width = gray.shape
    if height < 14 or width < 32:
        return [], []
    candidates = []
    for margin in (.055, .105):
        trim_y, trim_x = max(1, round(height*margin)), max(1, round(width*.018))
        patch = gray[trim_y:-trim_y, trim_x:-trim_x]
        _, binary = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        masks = [binary]
        if min(patch.shape) >= 17:
            masks.append(cv2.adaptiveThreshold(patch, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY_INV, 17, 8))
        for mask in masks:
            components = _components(mask, trim_x, trim_y, height)
            for row in _rows(components, width, height, config)[:2]:
                candidates.append((row, components))
    if not candidates:
        return [], []
    candidates.sort(key=lambda item: -item[0].score)
    best, components = candidates[0]
    # A near-tied wider row may recover an edge glyph isolated by one mask.
    reference = best
    for row, detected in candidates[1:]:
        if (row.score < reference.score-.04 or len(row.components) <= len(best.components)
                or row.bounds[0] > reference.bounds[0]+2 or row.bounds[2] < reference.bounds[2]-2
                or abs(row.bounds[1]-reference.bounds[1]) > 3
                or abs(row.bounds[3]-reference.bounds[3]) > 3):
            continue
        typical_height = float(np.median([c.h for c in reference.components]))
        typical_width = float(np.median([c.w for c in reference.components]))
        additions = [c for c in row.components if c.right <= reference.bounds[0]+2 or c.x >= reference.bounds[2]-2]
        if any(c.h < .85*typical_height or
               (c.w < .30*typical_width and (c.x < .04*width or c.right > .96*width)) or
               max(reference.bounds[0]-c.right, c.x-reference.bounds[2]) > .45*typical_height
               for c in additions):
            continue
        best, components = row, detected
    # Admit one distinctly different crop when two geometries compete.
    distinct = [row for row, _ in candidates[1:] if row.score >= best.score - .10
                and abs(row.bounds[0]-best.bounds[0])+abs(row.bounds[2]-best.bounds[2]) > .30*np.median([c.h for c in best.components])]
    return [best, *distinct[:1]], components


def layout_name(row, components, height):
    x0, y0, x1, y1 = row.bounds
    med = np.median([c.h for c in row.components])
    above = [c for c in components if c.bottom <= y0 + .12*med and c.h < .85*med
             and c.right >= x0 and c.x <= x1]
    if len(above) >= 2 and (y0+y1)/2 > .55*height:
        return 'compact_two_row'
    return 'long_horizontal' if (x1-x0)/height >= 1.6 else 'dominant_row'
