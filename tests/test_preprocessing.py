import unittest
from dataclasses import replace

import cv2
import numpy as np

from anpr.preprocessing import PlatePreprocessor, PreprocessingConfig


def fixture(serial='A50650', compact=False, border=True, category=True):
    width, height = (230, 108) if compact else (295, 66)
    plate = np.full((height, width, 3), 221, np.uint8)
    if border:
        cv2.rectangle(plate, (1, 1), (width-2, height-2), (90,)*3, 1)
    if category:
        cy = 24 if compact else 33
        cv2.circle(plate, (18, cy), 10, (40,)*3, 1)
        cv2.putText(plate, '2', (13, cy+4), 0, .38, (35,)*3, 1)
        # Two small glyph-like side markings, each containing joined strokes.
        cv2.line(plate, (36, cy-13), (36, cy+3), (32,)*3, 2)
        cv2.line(plate, (36, cy-10), (48, cy-10), (32,)*3, 2)
        cv2.line(plate, (47, cy-10), (47, cy+2), (32,)*3, 2)
        if compact:
            cv2.putText(plate, 'AA', (140, 31), 0, .65, (32,)*3, 2)
        else:
            for y in (25, 50):
                cv2.putText(plate, 'A', (266, y), 0, .66, (32,)*3, 2)
    start = 26 if compact else 64
    baseline = 88 if compact else 51
    cv2.putText(plate, serial, (start, baseline), 0, 1.35, (24,)*3, 3)
    return plate


def scene(plate, direction=1, reflection=False):
    height, width = plate.shape[:2]
    destination = np.float32([[31, 35], [width+24, 50], [width+14, height+45], [25, height+36]])
    if direction < 0:
        destination[:, 1] = [60, 35, height+27, height+54]
    source = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(source, destination)
    image = cv2.warpPerspective(plate, transform, (width+65, height+100), borderValue=(18,)*3)
    if reflection:
        cv2.ellipse(image, (image.shape[1]//2, 17), (image.shape[1]//3, 6), 0, 0, 360, (248,)*3, -1)
    return image


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.preprocessor = PlatePreprocessor()

    def assert_serial(self, image, expected_count):
        result = self.preprocessor.process(image, debug=True)
        self.assertIs(result.original_image, image)
        self.assertIsNotNone(result.ocr_ready_image, result.metadata())
        self.assertEqual(result.glyph_count, expected_count, result.metadata())
        self.assertEqual(result.ocr_ready_image.ndim, 2)
        self.assertLess(result.serial_crop.shape[1], result.rectified_plate.shape[1] if result.rectified_plate is not None else image.shape[1])
        return result

    def test_long_plates_with_perspective_and_rotation_both_directions(self):
        for serial, direction in [('A50650', 1), ('C61748', -1), ('001191', 1)]:
            with self.subTest(serial=serial):
                result = self.assert_serial(scene(fixture(serial), direction, True), len(serial))
                self.assertIsNotNone(result.rectified_plate)
                self.assertEqual(result.detected_layout, 'long_horizontal')
                self.assertLess(abs(result.rotation_angle), 6)
                self.assertEqual(len(result.plate_corners), 4)
                self.assertGreater(float(np.median(result.rectified_plate)), 140)

    def test_compact_top_row_removed(self):
        result = self.assert_serial(scene(fixture('C80791', compact=True), -1), 6)
        self.assertEqual(result.detected_layout, 'compact_two_row')
        self.assertLess(result.serial_crop.shape[0], result.rectified_plate.shape[0]*.65)

    def test_borderless_with_uneven_lighting_blur_and_small_dimensions(self):
        original = scene(fixture('001191', border=False, category=False), 1)
        light = np.linspace(.67, 1.0, original.shape[1])[None, :, None]
        blurry = cv2.GaussianBlur(np.uint8(original*light), (3, 3), .65)
        resized = cv2.resize(blurry, None, fx=.68, fy=.68, interpolation=cv2.INTER_AREA)
        result = self.assert_serial(resized, 6)
        self.assertGreaterEqual(result.ocr_ready_image.shape[0], result.serial_crop.shape[0])

    def test_debug_disabled_and_fallback_on_nonplates(self):
        for image in (None, np.empty((0, 0, 3), np.uint8), np.full((70, 220, 3), 50, np.uint8)):
            result = self.preprocessor.process(image)
            self.assertIs(result.original_image, image)
            self.assertIsNone(result.ocr_ready_image)
            self.assertEqual(result.fallback_used, 'original')
            self.assertEqual(result.debug_images, {})
        reflection = np.full((110, 220, 3), 20, np.uint8)
        cv2.ellipse(reflection, (110, 55), (90, 24), 9, 0, 360, (220,)*3, -1)
        self.assertIsNone(self.preprocessor.process(reflection).serial_crop)

    def test_config_can_limit_lazy_alternatives(self):
        config = replace(PreprocessingConfig(), max_alternatives=0)
        processor = PlatePreprocessor(config)
        result = processor.process(scene(fixture()))
        self.assertIsNotNone(result.serial_crop)
        self.assertEqual(list(processor.alternative_candidates(result)), [])
