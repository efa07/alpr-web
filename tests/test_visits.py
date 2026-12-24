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
        row = gate.new_row('1', f'2026-12-23 {time} GMT+3', direction)
        row.update(plate_identity=plate, recognition='local_serial')
        self.store.record(row)
        return row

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

    def test_same_camera_can_record_opposite_direction(self):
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

    def test_review_repairs_history_and_displays_verified_serial(self):
        from app import captures, recognition_review

        entry = self.capture(self.entry, 'BB0829', '09:05:00', 'entry')
        exit = self.capture(self.exit, 'B80829', '09:20:00', 'exit')
        self.assertEqual(self.store.overview()['unmatched_exits'], 1)
        for row in (entry, exit):
            filename = row['id'] + '-plate.jpg'
            (dahua_events.EVENT_DIR.parent / filename).touch()
            self.entry.persist({**row, 'image_file': filename})
        with patch.dict('os.environ', {'ANPR_REVIEW_TOKEN': 'test-token'}), \
                patch('app.camera.DIR', dahua_events.EVENT_DIR.parent), \
                patch('app.camera.recent', return_value=[]):
            for _ in range(2):
                response = recognition_review({'capture_id': entry['id'], 'text': 'b 80829'}, 'Bearer test-token')
                self.assertTrue(response['visit_updated'])
            self.store.record(entry)
            departure, arrival = captures()['items']
        self.assertEqual((arrival['plate'], arrival['recognition']), ('B80829', 'operator_verified'))
        self.assertEqual(departure['stay_seconds'], 900)
        overview = self.store.overview()
        self.assertEqual((overview['open'], overview['matched_exits'], overview['unmatched_exits']), (0, 1, 0))

    def test_entry_ocr_finishing_after_exit_uses_capture_time(self):
        self.capture(self.exit, 'B80829', '09:20:00', 'exit')
        self.capture(self.entry, 'B80829', '09:05:00', 'entry')
        overview = self.store.overview()
        self.assertEqual(overview['unmatched_exits'], 0)
        self.assertEqual(overview['visits'][0]['stay_seconds'], 900)

    def test_late_entrance_rechecks_ambiguous_digit_match(self):
        self.capture(self.entry, 'C2121', '09:00:00', 'entry')
        self.capture(self.exit, '2121', '09:12:00', 'exit')
        self.assertEqual(self.store.activity()[0]['matched_plate'], 'C2121')
        self.capture(self.entry, 'B2121', '09:01:00', 'entry')
        overview = self.store.overview()
        self.assertEqual((overview['open'], overview['unmatched_exits']), (2, 1))

    def test_extra_digit_exit_matches_once_and_survives_restart(self):
        self.capture(self.entry, 'C2121', '09:00:00', 'entry')
        self.capture(self.exit, 'C21211', '09:12:00', 'exit')
        departure, arrival = VisitStore(self.store.path).activity()
        self.assertEqual((departure['plate'], departure['matched_plate'], departure['stay_seconds']),
                         ('C21211', 'C2121', 720))
        self.assertEqual(arrival['plate'], 'C2121')

    def test_exact_exit_wins_over_partial_and_database_supplies_dashboard(self):
        self.capture(self.entry, 'C2121', '09:00:00', 'entry')
        self.capture(self.entry, 'C21211', '09:01:00', 'entry')
        self.capture(self.exit, 'C21211', '09:12:00', 'exit')
        from app import captures
        departure, _, _ = captures()['items']
        self.assertEqual((departure['matched_plate'], departure['stay_seconds']), ('C21211', 660))

    def test_repeat_departure_cannot_claim_similar_parked_car(self):
        self.capture(self.entry, 'C2121', '09:00:00', 'entry')
        self.capture(self.entry, 'B2121', '09:01:00', 'entry')
        self.capture(self.exit, 'C2121', '09:12:00', 'exit')
        self.capture(self.exit, 'C2121', '09:13:00', 'exit')
        result = self.store.overview()
        self.assertEqual((result['open'], result['matched_exits'], result['unmatched_exits']), (1, 1, 1))

    def test_migrates_previous_database_once(self):
        import sqlite3
        from contextlib import closing
        from visits import SCHEMA
        self.store.path.parent.mkdir(exist_ok=True)
        with closing(sqlite3.connect(self.store.path)) as db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO visit_reads VALUES ('first','C2121',1000,'entrance','entry')")
            db.execute("INSERT INTO visit_reads VALUES ('last','C2121',1010,'exit','matched_exit')")
            db.commit()
        for _ in range(2):
            self.assertEqual(self.store.activity()[0]['stay_seconds'], 10)
            with closing(self.store.connect()) as db:
                self.assertEqual(db.execute('SELECT capture_id FROM entrance').fetchone()[0], 'first')
                self.assertEqual(db.execute('SELECT capture_id FROM exit').fetchone()[0], 'last')

    def test_quick_return_after_exit_is_a_separate_passage(self):
        from unittest.mock import Mock

        save = Mock()
        for gate, direction, time in [
            (self.entry, 'entry', '09:05:00'),
            (self.exit, 'exit', '09:05:05'),
            (self.entry, 'entry', '09:05:10'),
            (self.exit, 'exit', '09:05:15'),
        ]:
            row = gate.new_row('1', f'2026-12-23 {time} GMT+3', direction)
            self.store.record_gate_capture({**row, 'plate_identity': 'C88380'}, .85, save)
        self.assertEqual(save.call_count, 4)
        self.assertEqual(self.store.overview()['matched_exits'], 2)
