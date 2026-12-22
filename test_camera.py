import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import camera


class CaptureTests(unittest.TestCase):
    def test_crossing_reads_clear_crop_without_prior_votes(self):
        alpr = Mock()
        alpr.ocr.predict.return_value = SimpleNamespace(text='B12301A', confidence=[.97, .99])
        crop = np.zeros((50, 100, 3), dtype=np.uint8)
        with patch.multiple(camera, MIN_CONF=.75, PLATE_DIGITS=0):
            text, conf, method = camera.read_crossing(alpr, crop, None)
        self.assertEqual((text, method), ('12301', 'single_image'))
        self.assertAlmostEqual(conf, .98)
        alpr.ocr.predict.assert_called_once_with(crop)

    def test_crossing_prefers_consensus(self):
        alpr = Mock()
        result = camera.read_crossing(alpr, None, (self.sample(), .9))
        self.assertEqual(result, ('49997', .9, 'multiple_frames'))
        alpr.ocr.predict.assert_not_called()

    def test_crossing_rejects_uncertain_or_invalid_reads(self):
        alpr = Mock()
        with patch.multiple(camera, MIN_CONF=.75, PLATE_DIGITS=5):
            for text, confidence in [('B12301A', .7), ('B1230A', .99), ('ABC', .99), ('12301', [])]:
                alpr.ocr.predict.return_value = SimpleNamespace(text=text, confidence=confidence)
                self.assertEqual(camera.read_crossing(alpr, None, None), ('', 0, 'unreadable'))
            alpr.ocr.predict.side_effect = RuntimeError('test OCR failure')
            with patch('builtins.print'):
                self.assertEqual(camera.read_crossing(alpr, None, None), ('', 0, 'unreadable'))

    def sample(self, text='49997', quality=100, area=1000):
        return (text, .9, area, None, None, quality, 0)

    def test_consensus_and_wait(self):
        with patch.multiple(camera, CAPTURE_WAIT=2, READS_NEEDED=5, MIN_AGREEMENT=.7):
            good = [self.sample()] * 5
            self.assertIsNone(camera.choose_capture(good, 1))
            self.assertIsNone(camera.choose_capture(good[:4], 3))
            self.assertIsNone(camera.choose_capture(good + [self.sample('12345')] * 3, 3))
            self.assertIsNotNone(camera.choose_capture(good + [self.sample('12345')] * 2, 3))

    def test_saves_sharp_matching_image(self):
        with patch.multiple(camera, CAPTURE_WAIT=2, READS_NEEDED=5, MIN_AGREEMENT=.7):
            sharp = self.sample(quality=200, area=500)
            samples = [self.sample()] * 4 + [sharp, self.sample('12345', quality=999)]
            chosen, confidence = camera.choose_capture(samples, 3)
            self.assertIs(chosen, sharp)
            self.assertAlmostEqual(confidence, .9)

    def test_separate_plate_positions(self):
        def box(x):
            return SimpleNamespace(x1=x, y1=0, x2=x+120, y2=50)
        self.assertTrue(camera.overlaps(box(0), box(10)))
        self.assertFalse(camera.overlaps(box(0), box(200)))

    def test_blurred_crop_has_less_detail(self):
        grid = ((np.indices((60, 120)).sum(axis=0) // 4 % 2) * 255).astype(np.uint8)
        crop = cv2.cvtColor(grid, cv2.COLOR_GRAY2BGR)
        self.assertGreater(camera.sharpness(crop), camera.sharpness(cv2.GaussianBlur(crop, (15, 15), 4)))


if __name__ == '__main__':
    unittest.main()
