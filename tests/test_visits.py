import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import dahua_events
from test_dahua_events import config
from visits import VisitStore


class VisitTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(dahua_events, 'EVENT_DIR', Path(temp) / 'captures' / 'events'))
        self.entry = dahua_events.CaptureStore(config('entry'))
        self.exit = dahua_events.CaptureStore(config('exit'))
        self.store = dahua_events.visit_store()

    def capture(self, gate, plate, time, direction):
        return gate.add_plate(plate, '1', f'2026-12-23 {time} GMT+3', direction, 15)[0]

    def test_match_survives_restart_and_records_elapsed_time(self):
        entry = self.capture(self.entry, 'AA49997A', '09:05:00', 'entry')
        exit = self.capture(self.exit, 'aa 49997a', '10:06:07', 'exit')
        overview = VisitStore(self.store.path).overview()
        self.assertEqual(overview['matched_exits'], 1)
        self.assertEqual(overview['open'], 0)
        visit, = overview['visits']
        self.assertEqual(visit['stay_seconds'], 3667)
        self.assertEqual((visit['entry_capture_id'], visit['exit_capture_id']), (entry['id'], exit['id']))

    def test_wrong_letter_and_early_exit_leave_visit_open(self):
        self.capture(self.entry, 'AA49997A', '09:05:00', 'entry')
        self.capture(self.exit, 'AA49997B', '10:00:00', 'exit')
        self.capture(self.exit, 'AA49997A', '09:04:00', 'exit')
        overview = self.store.overview()
        self.assertEqual((overview['open'], overview['matched_exits'], overview['unmatched_exits']), (1, 0, 2))

    def test_duplicate_entry_keeps_original_time_and_replayed_capture_is_idempotent(self):
        self.capture(self.entry, 'AA49997A', '09:05:00', 'entry')
        self.capture(dahua_events.CaptureStore(config('entry2')), 'AA49997A', '09:10:00', 'entry')
        exit = self.capture(self.exit, 'AA49997A', '09:20:00', 'exit')
        self.store.record(exit)
        overview = self.store.overview()
        visit, = overview['visits']
        self.assertEqual(visit['stay_seconds'], 900)
        self.assertEqual((overview['matched_exits'], overview['unmatched_exits']), (1, 0))

    def test_same_camera_can_record_opposite_direction_in_dedupe_window(self):
        entry = self.capture(self.entry, 'AA49997A', '09:05:00', 'entry')
        exit = self.capture(self.entry, 'AA49997A', '09:05:02', 'exit')
        self.assertNotEqual(entry['id'], exit['id'])
        visit, = self.store.overview()['visits']
        self.assertEqual(visit['stay_seconds'], 2)

    def test_concurrent_exits_close_visit_once(self):
        capture = self.capture(self.entry, 'AA49997A', '09:05:00', 'entry')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.store.record, [
                {**capture, 'id': str(i), 'direction': 'exit', 'time': '2026-12-23 10:00:00 GMT+3'}
                for i in range(2)
            ]))
        overview = self.store.overview()
        self.assertEqual((overview['matched_exits'], overview['unmatched_exits']), (1, 1))

    def test_visit_endpoint_exposes_only_saved_crop_links(self):
        from app import vehicle_visits

        entry = self.capture(self.entry, 'AA49997A', '09:05:00', 'entry')
        self.capture(self.exit, 'AA49997A', '09:06:00', 'exit')
        filename = entry['id'] + '-plate.jpg'
        (dahua_events.EVENT_DIR.parent / filename).touch()
        visit, = vehicle_visits()['visits']
        self.assertEqual(visit['entry_photo'], filename)
        self.assertIsNone(visit['exit_photo'])
