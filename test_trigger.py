import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import trigger


class TriggerTests(unittest.TestCase):
    line = ((.1, .5), (.9, .5))

    def test_crossing_both_directions_once(self):
        for ys in [(.4, .6), (.6, .4)]:
            tracker = trigger.Crossing()
            self.assertFalse(tracker.update((.5, ys[0]), self.line))
            self.assertTrue(tracker.update((.5, ys[1]), self.line))
            self.assertFalse(tracker.update((.5, ys[0]), self.line))

    def test_jitter_and_segment_endpoints(self):
        tracker = trigger.Crossing()
        for point in [(.5, .4), (.5, .499), (.5, .501), (.5, .4)]:
            self.assertFalse(tracker.update(point, self.line))
        outside = trigger.Crossing()
        self.assertFalse(outside.update((.95, .4), self.line))
        self.assertFalse(outside.update((.95, .6), self.line))

    def test_diagonal_and_vertical(self):
        for line, points in [(((.5, .1), (.5, .9)), ((.4, .5), (.6, .5))),
                             (((.1, .1), (.9, .9)), ((.4, .6), (.6, .4)))]:
            tracker = trigger.Crossing()
            self.assertFalse(tracker.update(points[0], line))
            self.assertTrue(tracker.update(points[1], line))

    def test_validation_and_persistence(self):
        for line in [[], [[0, 0], [0, 0]], [[-1, 0], [1, 1]], [[0, 0], [float('nan'), 1]], [[True, 0], [1, 1]]]:
            with self.assertRaises(ValueError):
                trigger.validate(line)
        with tempfile.TemporaryDirectory() as tmp, patch.object(trigger, 'PATH', Path(tmp)/'line.json'), patch.object(trigger, '_line', None):
            trigger.set_line([[.1, .5], [.9, .5]])
            self.assertEqual(trigger.get_line(), self.line)
            self.assertEqual(trigger.validate(json.loads(trigger.PATH.read_text())), self.line)
            trigger.set_line(None)
            self.assertIsNone(trigger.get_line())
            self.assertIsNone(json.loads(trigger.PATH.read_text()))


if __name__ == '__main__':
    unittest.main()
