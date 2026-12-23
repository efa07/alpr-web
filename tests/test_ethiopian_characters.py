import unittest

import numpy as np

from anpr.recognition.ethiopian_characters import HEIGHT, STRIDE, WIDTH, decode, registration


class EthiopianCharacterTests(unittest.TestCase):
    def test_registration_skips_category_and_orders_rotated_glyphs(self):
        detections = [('code-2', .9, (.5, .9, .2, .08)),
                      ('1', .8, (.5, .7, .2, .08)),
                      ('2', .8, (.5, .5, .2, .08)),
                      ('3', .8, (.5, .3, .2, .08))]
        self.assertEqual(registration(detections, .6), ('123', [.8, .8, .8]))
        self.assertEqual(registration(detections[1:], .6), ('', []))

    def test_background_does_not_create_characters(self):
        height, width = HEIGHT // STRIDE, WIDTH // STRIDE
        logits = np.full((2, height, width), -10, dtype=np.float32)
        geometry = np.zeros((4, height, width), dtype=np.float32)
        self.assertEqual(decode((logits, geometry), ['1', '2']), [])


if __name__ == '__main__':
    unittest.main()
