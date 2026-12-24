import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import camera
from anpr.rtsp import RTSPRecognition


class CameraTests(unittest.TestCase):
    def test_rtsp_delivers_frame_to_recognition_and_releases_capture(self):
        received = threading.Event()
        frame = np.zeros((48, 120, 3), np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.side_effect = [(True, frame), (False, None)]
        recognition = Mock()
        recognition.process.side_effect = lambda *_: received.set()
        with patch.object(camera, 'camera_url', return_value='sample.mp4'), \
                patch.object(camera.cv2, 'VideoCapture', return_value=capture):
            shutdown = camera.start(recognition)
            try:
                self.assertTrue(received.wait(1))
                recognition.process.assert_called_once_with(frame, camera.DIR)
            finally:
                shutdown()
        capture.release.assert_called_once()

    def test_rtsp_track_contact_requires_significant_overlap(self):
        def box(x):
            return SimpleNamespace(x1=x, y1=0, x2=x+120, y2=50)
        self.assertTrue(RTSPRecognition.associated(box(0), box(10)))
        self.assertFalse(RTSPRecognition.associated(box(0), box(200)))

    def test_existing_rtsp_records_are_still_readable(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            capture_log = folder / 'captures.jsonl'
            capture_log.write_text('{"id":"old-1","plate":"00123"}\n')
            with patch.multiple(camera, DIR=folder, LOG=capture_log):
                self.assertEqual(camera.recent()[0]['plate'], '')
