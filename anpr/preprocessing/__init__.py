"""Classical plate preprocessing with optional in-memory debug overlays."""
from dataclasses import dataclass, field, replace
from time import perf_counter

import cv2
import numpy as np

from .geometry import detect, warp
from .layout import layout_name, select_rows


@dataclass(frozen=True)
class PreprocessingConfig:
    detection_width: int = 384
    max_boundaries: int = 3
    min_plate_area: float = .065
    min_relative_height: float = .24
    min_row_components: int = 3
    max_gap_heights: float = .90
    min_boundary_score: float = .46
    min_row_score: float = .61
    target_glyph_height: int = 34
    max_alternatives: int = 2
    enhancement_enabled: bool = True
    illumination_normalization: bool = False
    upscale_interpolation: str = 'cubic'
    denoise_method: str = 'bilateral'
    morphology: str = 'none'

    def __post_init__(self):
        for name, low, high in (
            ('detection_width', 128, 768), ('max_boundaries', 1, 5), ('min_row_components', 2, 10),
            ('target_glyph_height', 16, 72), ('max_alternatives', 0, 4)
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{name} must be an integer between {low} and {high}')
        if not .01 <= self.min_plate_area <= .5 or not .1 <= self.min_relative_height <= .7:
            raise ValueError('Invalid plate area or relative glyph height')
        if not .2 <= self.max_gap_heights <= 2 or not 0 <= self.min_boundary_score <= 1 or not 0 <= self.min_row_score <= 1:
            raise ValueError('Invalid serial spacing or score threshold')
        if type(self.enhancement_enabled) is not bool or type(self.illumination_normalization) is not bool:
            raise ValueError('Enhancement and illumination flags must be boolean')
        if self.upscale_interpolation not in ('cubic', 'lanczos') or self.denoise_method not in ('none', 'bilateral', 'gaussian'):
            raise ValueError('Unknown upscale interpolation or denoise method')
        if self.morphology not in ('none', 'open', 'close'):
            raise ValueError('Unknown threshold morphology')


@dataclass
class PreprocessingResult:
    original_image: np.ndarray
    rectified_plate: np.ndarray | None = None
    serial_crop: np.ndarray | None = None
    ocr_ready_image: np.ndarray | None = None
    detected_layout: str = 'unknown'
    plate_corners: list | None = None
    rotation_angle: float = 0.
    plate_detection_confidence: float = 0.
    segmentation_confidence: float = 0.
    quality_score: float = 0.
    fallback_used: str = 'original'
    processing_time_ms: float = 0.
    warnings: list[str] = field(default_factory=list)
    debug_images: dict = field(default_factory=dict, repr=False)
    glyph_count: int = 0
    glyph_height: float = 0.
    touching_possible: bool = False
    alternative_crop: np.ndarray | None = field(default=None, repr=False)
    region_excluded_crop: np.ndarray | None = field(default=None, repr=False)
    combined_crop: np.ndarray | None = field(default=None, repr=False)

    def metadata(self):
        keys = ('detected_layout', 'plate_corners', 'rotation_angle', 'plate_detection_confidence',
                'segmentation_confidence', 'quality_score', 'fallback_used', 'processing_time_ms',
                'warnings', 'glyph_count')
        return {key: getattr(self, key) for key in keys}


def _crop(gray, row):
    x0, y0, x1, y1 = row.bounds
    height = float(np.median([c.h for c in row.components]))
    # Small safety margin around measured glyphs. Pixel values come from the plate.
    pad_x, pad_y = max(2, round(height*.065)), max(2, round(height*.12))
    x0, y0 = max(0, x0-pad_x), max(0, y0-pad_y)
    x1, y1 = min(gray.shape[1], x1+pad_x), min(gray.shape[0], y1+pad_y)
    crop = gray[y0:y1, x0:x1]
    if 1.4 <= abs(row.skew) <= 15:
        h, w = crop.shape
        matrix = cv2.getRotationMatrix2D((w/2, h/2), row.skew, 1)
        out_w = int(np.ceil(w*abs(matrix[0, 0]) + h*abs(matrix[0, 1])))
        out_h = int(np.ceil(h*abs(matrix[0, 0]) + w*abs(matrix[0, 1])))
        matrix[:, 2] += ((out_w-w)/2, (out_h-h)/2)
        crop = cv2.warpAffine(crop, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=int(np.percentile(crop, 80)))
    return crop, height


def _without_region(gray, row, components, height):
    """Try a second boundary when a stacked marking overlaps the serial or a border."""
    x0, y0, x1, y1 = row.bounds
    marks = [c for c in components if c not in row.components
             and .30*height <= c.h <= .70*height and .15*height <= c.w <= .60*height
             and c.x >= .73*gray.shape[1] and c.x < x1 - .25*height
             and y0 <= c.y + c.h/2 <= y1]
    if not marks:
        return None
    # Preserve the last full-height glyph. Never apply a fixed percentage trim.
    cut = max(c.x for c in marks)
    if sum(c.center < cut for c in row.components) < 3:
        return None
    return _crop(gray, replace(row, bounds=(x0, y0, cut, y1)))[0]


class PlatePreprocessor:
    def __init__(self, config=None):
        self.config = config or PreprocessingConfig()

    def process(self, image, *, debug=False):
        start = perf_counter()
        result = PreprocessingResult(image)
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or min(image.shape[:2]) < 8 or image.shape[0]*image.shape[1] > 2_000_000):
            result.warnings.append('Invalid BGR image or image exceeds the preprocessing limit')
            result.processing_time_ms = (perf_counter()-start)*1000
            return result
        overlay = result.debug_images if debug else None
        if debug:
            overlay['original'] = image
        boundaries = detect(image, self.config, overlay)
        ranked = []
        for boundary in boundaries:
            if boundary.score < self.config.min_boundary_score:
                continue
            plate = warp(image, boundary.corners)
            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
            rows, components = select_rows(gray, self.config)
            text_score = rows[0].score if rows else 0.
            ranked.append((.62*boundary.score + .38*text_score, boundary, plate, gray, rows, components))
            if boundary.score > .84 and text_score > .82:
                break
        if ranked:
            _, boundary, plate, gray, rows, components = max(ranked, key=lambda item: item[0])
            result.rectified_plate = plate
            result.plate_corners = boundary.corners.tolist()
            result.plate_detection_confidence = boundary.score
            result.fallback_used = boundary.method
            if debug:
                preview = image.copy()
                cv2.polylines(preview, [boundary.corners.round().astype(np.int32)], True, (255, 90, 0), 2)
                overlay.update(plate_boundary=preview, rectified_plate=plate)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            rows, components = select_rows(gray, self.config)
            result.warnings.append('No reliable outer plate boundary')
        if rows and rows[0].score >= self.config.min_row_score:
            row = rows[0]
            result.serial_crop, result.glyph_height = _crop(gray, row)
            result.rotation_angle = row.skew if 1.4 <= abs(row.skew) <= 15 else 0.
            result.segmentation_confidence = row.score
            result.detected_layout = layout_name(row, components, gray.shape[0])
            if result.detected_layout == 'long_horizontal':
                result.region_excluded_crop = _without_region(gray, row, components, result.glyph_height)
            result.glyph_count = len(row.components)
            result.touching_possible = any(c.w > .9*result.glyph_height for c in row.components)
            if len(rows)>1:
                result.alternative_crop = _crop(gray, rows[1])[0]
                # Two masks may each miss a different end of the same row.
                left, right = sorted(rows[:2], key=lambda r: r.bounds[0])
                x0, y0, x1, y1 = left.bounds
                a, b, c, d = right.bounds
                h = result.glyph_height
                if (result.detected_layout == 'long_horizontal'
                        and len(left.components) == len(right.components)
                        and .30*h < a-x0 < 1.25*h and .30*h < c-x1 < 1.25*h
                        and max(abs(y0-b), abs(y1-d)) < .20*h):
                    combined = replace(row, bounds=(x0, min(y0,b), c, max(y1,d)))
                    result.combined_crop = _crop(gray, combined)[0]
                result.warnings.append('More than one plausible serial crop')
            result.ocr_ready_image = self._enhance(result)
            result.fallback_used = 'none' if result.rectified_plate is not None else 'serial_without_boundary'
            if debug:
                visual = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                for component in components:
                    if component in row.components:
                        color = (40, 215, 40)
                    elif row.bounds[0] <= component.center <= row.bounds[2] and component.bottom >= row.bounds[1]:
                        color = (0, 215, 255)
                    else:
                        color = (30, 30, 235)
                    cv2.rectangle(visual, (component.x, component.y), (component.right, component.bottom), color, 1)
                overlay.update(groups=visual, serial_original=result.serial_crop, ocr_ready=result.ocr_ready_image)
        else:
            result.warnings.append('No reliable serial row; use the complete plate or original image')
        result.processing_time_ms = (perf_counter()-start)*1000
        return result

    def _enhance(self, result):
        crop = result.serial_crop
        dark, light = np.percentile(crop, [15, 85])
        sharpness = cv2.Laplacian(crop, cv2.CV_32F).var()
        local = float(np.std(crop.astype(np.float32) - cv2.GaussianBlur(crop, (0, 0), 2)))
        noise = float(np.median(cv2.absdiff(crop, cv2.medianBlur(crop, 3))))
        result.quality_score = float(np.clip(.32*(light-dark)/95 + .20*min(1, sharpness/180)
                       + .22*min(1, result.glyph_height/32) + .14*min(1, local/26)
                       + .12*(1-min(1, noise/12)), 0, 1))
        if not self.config.enhancement_enabled:
            return crop
        enhanced = crop
        if self.config.illumination_normalization:
            background = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            enhanced = cv2.divide(enhanced, np.maximum(background, 1), scale=235)
        if light < 105:
            gamma = .75
            lut = np.uint8(255*(np.arange(256)/255.)**gamma)
            enhanced = cv2.LUT(enhanced, lut)
        if light < 130 or light-dark < 55:
            enhanced = cv2.createCLAHE(1.8, (4, 3)).apply(enhanced)
        if noise > 6:
            if self.config.denoise_method == 'bilateral':
                enhanced = cv2.bilateralFilter(enhanced, 3, 20, 15)
            elif self.config.denoise_method == 'gaussian':
                enhanced = cv2.GaussianBlur(enhanced, (3, 3), .55)
        if result.glyph_height < self.config.target_glyph_height*.75:
            scale = min(3, max(2, self.config.target_glyph_height/result.glyph_height))
            interpolation = cv2.INTER_LANCZOS4 if self.config.upscale_interpolation == 'lanczos' else cv2.INTER_CUBIC
            enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=interpolation)
            if sharpness < 130:
                enhanced = cv2.addWeighted(enhanced, 1.2, cv2.GaussianBlur(enhanced, (3, 3), .8), -.2, 0)
        return enhanced

    def alternative_candidates(self, result):
        """Yield only when OCR requests a retry."""
        if result.serial_crop is None:
            return
        options = []
        if result.region_excluded_crop is not None:
            options.append(('without_region', lambda: result.region_excluded_crop))
        if result.combined_crop is not None:
            options.append(('combined_bounds', lambda: result.combined_crop))
        if result.detected_layout == 'compact_two_row':
            # Edge letters on the lower row can touch the frame. Pad with background
            # instead of borrowing pixels from the category row.
            def padded():
                image = result.ocr_ready_image
                margin = max(2, round(.30 * image.shape[0]))
                return cv2.copyMakeBorder(image, 0, 0, margin, margin, cv2.BORDER_CONSTANT,
                                          value=int(np.percentile(image, 80)))
            options.append(('padded_serial', padded))
        if result.alternative_crop is not None:
            options.append(('alternate_bounds', lambda: result.alternative_crop))
        if result.ocr_ready_image is not result.serial_crop:
            options.append(('original_serial', lambda: result.serial_crop))
        if self.config.enhancement_enabled:
            options.extend([
                ('clahe', lambda: cv2.createCLAHE(1.8, (4, 3)).apply(result.serial_crop)),
                ('adaptive', lambda: self._threshold(result.ocr_ready_image, adaptive=True)),
                ('otsu', lambda: self._threshold(result.ocr_ready_image, adaptive=False)),
            ])
        if result.quality_score > .75 and len(options) >= 2 and options[-1][0] == 'otsu':
            options[-2], options[-1] = options[-1], options[-2]
        for name, factory in options[:self.config.max_alternatives]:
            yield name, factory()

    def _threshold(self, image, *, adaptive):
        if adaptive:
            binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 15, 6)
        else:
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        operation = {'open': cv2.MORPH_OPEN, 'close': cv2.MORPH_CLOSE}.get(self.config.morphology)
        if operation is not None:
            ink = cv2.morphologyEx(255-binary, operation, np.ones((2, 2), np.uint8))
            return 255-ink
        return binary
