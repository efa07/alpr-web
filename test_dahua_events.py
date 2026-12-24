import json
import struct
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import closing
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageColor
import dahua_events as events


def jpeg(w, h, color='white'):
    output = BytesIO()
    Image.new('RGB', (w, h), color).save(output, 'JPEG')
    return output.getvalue()


def plate_jpeg(text='A17313', color='white'):
    image = np.empty((60, 200, 3), dtype=np.uint8)
    image[:] = ImageColor.getrgb(color)[::-1]
    cv2.putText(image, text, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2)
    return cv2.imencode('.jpg', image)[1].tobytes()


def snapshot(plate='AA49997A', color='white'):
    scene, crop = jpeg(640, 480), plate_jpeg(color=color)
    comment = bytearray(2044)
    comment[:4] = b'\x01\x10\x00\xee'
    comment[20:20+len(plate)] = plate.encode('ascii')
    struct.pack_into('<II', comment, 368, len(scene)+len(comment)+4, len(crop))
    return scene[:2] + b'\xff\xfe\x07\xfe' + comment + scene[2:] + crop


def config(cid='one', **extra):
    return dict(id=cid, name='Camera '+cid, url='http://camera/events', user='admin', password='test', **extra)


def publish_test_capture(row, crop, root, **kwargs):
    kwargs['on_selected'](crop, {
        'registration_crop_read': {'text': 'A17313', 'confidence': .99},
        'preprocessing': {'segmentation_confidence': .90},
    }, 'A17313', .8)


class EventTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(events, 'EVENT_DIR', Path(temp) / 'events'))
        self.store = events.CaptureStore(config())

    def test_camera_plate_is_ignored_even_when_it_disagrees(self):
        future = Future()
        worker = Mock()
        def submit(*args, callback, **kwargs):
            future.add_done_callback(callback)
        worker.submit.side_effect = submit
        listener = events.AnprListener(config(direction='entry', snapshot_on_event=False))
        with patch('anpr.integration.get_service', return_value=worker):
            listener._handle_vehicle_event({'Code': 'TrafficJunction', 'PlateNumber': 'WRONG777', 'Lane': 1})
            self.assertEqual(events.recent(), [])
            listener._store_snapshot(snapshot('DIFFERENT99'))
            listener.store.passages.flush()
            self.assertEqual(events.recent(), [])
            self.assertEqual(events.visit_store().overview()['open'], 0)
            future.set_result({
                'normalized_text': 'FULLOCR1',
                'registration_crop_read': {'text': 'A50650', 'confidence': .98},
                'preprocessing': {'segmentation_confidence': .87},
            })
        saved, = events.recent()
        self.assertEqual(saved['plate'], 'A50650')
        self.assertTrue(saved['image_file'])
        stored = (events.EVENT_DIR / (saved['id'] + '.json')).read_text()
        self.assertNotIn('WRONG777', stored)
        self.assertNotIn('DIFFERENT99', stored)
        self.assertEqual(events.visit_store().overview()['visits'][0]['plate'], 'A50650')

    def test_local_entry_and_exit_match_and_weak_exit_is_not_saved(self):
        result = {'registration_crop_read': {'text': 'C61748', 'confidence': .99},
                  'preprocessing': {'segmentation_confidence': .90}}
        weak = {**result, 'registration_crop_read': {'text': 'C61748', 'confidence': .70}}
        entry = events.CaptureStore(config('entry', direction='entry'))
        exit = events.CaptureStore(config('exit', direction='exit'))
        workspace = [result, weak, result]

        def submit(*args, callback, **kwargs):
            future = Future()
            future.set_result(workspace.pop(0))
            callback(future)

        with patch('anpr.integration.get_service', return_value=Mock(submit=submit)):
            entry.add_event('1', '2026-12-23 09:05:00 GMT+3', 'entry', 'first')
            entry.attach_snapshot(snapshot('CAMERA123', 'white'), 'first')
            entry.passages.flush()
            exit.add_event('2', '2026-12-23 09:10:00 GMT+3', 'exit', 'weak')
            exit.attach_snapshot(snapshot('WRONG777', 'gray'), 'weak')
            exit.passages.flush()
            self.assertEqual(events.visit_store().overview()['open'], 1)
            exit.add_event('2', '2026-12-23 09:20:00 GMT+3', 'exit', 'last')
            exit.attach_snapshot(snapshot('ANOTHER99', 'red'), 'last')
            exit.passages.flush()
        visit, = events.visit_store().overview()['visits']
        self.assertEqual((visit['plate'], visit['stay_seconds']), ('C61748', 900))
        self.assertEqual(len(list(events.EVENT_DIR.parent.glob('*-plate.jpg'))), 2)
        self.assertEqual(len(list((events.EVENT_DIR.parent / 'recognition').glob('*.json'))), 2)

        from app import captures

        with patch('app.camera.recent', return_value=[]):
            matched, arrival = captures()['items']
        self.assertEqual(matched['id'], visit['exit_capture_id'])
        self.assertEqual(matched['stay_seconds'], 900)
        self.assertNotIn('stay_seconds', arrival)

    def test_jpeg_and_event_id_pair_without_ocr_text(self):
        with patch('anpr.integration.enrich_capture') as enrich:
            self.store.add_event('1', events.now_iso(), 'entry', 'one')
            second = self.store.add_event('2', events.now_iso(), 'exit', 'two')
            self.assertEqual(self.store.attach_snapshot(snapshot(plate=''), 'two'), second['id']+'-plate.jpg')
            self.store.passages.flush()
        self.assertEqual(enrich.call_args.args[0]['direction'], 'exit')

    def test_ambiguous_events_do_not_associate_image_on_shared_camera(self):
        with patch('anpr.integration.enrich_capture') as enrich:
            self.store.add_event('1', events.now_iso(), 'entry', 'a')
            self.store.add_event('2', events.now_iso(), 'exit', 'b')
            self.assertIsNone(self.store.attach_snapshot(snapshot()))
        enrich.assert_not_called()

    def test_image_first_and_exact_duplicate_suppression(self):
        with patch('anpr.integration.enrich_capture') as enrich:
            self.assertIsNone(self.store.attach_snapshot(snapshot(), 'id'))
            row = self.store.add_event('1', events.now_iso(), 'entry', 'id')
            self.assertTrue(row['image_file'])
            self.assertIsNone(self.store.attach_snapshot(snapshot('NEWCAMERA'), 'id'))
            self.assertIsNone(self.store.add_event('1', events.now_iso(), 'entry', 'id'))
            self.store.passages.flush()
        enrich.assert_called_once()

    def test_expired_pair_and_invalid_images(self):
        with patch('dahua_events.time.monotonic', return_value=0):
            self.store.attach_snapshot(snapshot(), 'previous')
        with patch('dahua_events.time.monotonic', return_value=15):
            row = self.store.add_event('1', events.now_iso(), 'entry', 'previous')
        self.assertFalse(row['image_file'])
        self.assertIsNone(self.store.attach_snapshot(jpeg(640, 480)))
        self.assertIsNone(self.store.attach_snapshot(snapshot()[:-10]))

    def test_dedicated_camera_live_snapshot_uses_own_direction(self):
        listener = events.AnprListener(config(direction='exit'))
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [snapshot(plate='')]
        with patch('dahua_events.requests.get', return_value=response), patch('anpr.integration.enrich_capture') as enrich:
            listener._handle_vehicle_event({'Code': 'TrafficJunction', 'Lane': 1, 'PlateNumber': 'UNKNOWN'})
            listener.store.passages.flush()
        row = enrich.call_args.args[0]
        self.assertEqual((row['direction'], row['lane'], row['capture_source']), ('exit', '', 'gate_snapshot'))

    def test_live_plain_jpeg_uses_local_detector_and_queues_plate_crop(self):
        store = events.CaptureStore(config(direction='entry'))
        row = store.add_event('1', events.now_iso(), 'entry', 'unique')
        scene = jpeg(640, 480)
        plate = plate_jpeg()
        with patch('anpr.detector.crop_single_plate_jpeg', return_value=plate) as detector, \
                patch('anpr.integration.enrich_capture', side_effect=publish_test_capture) as enrich:
            filename = store.attach_live_snapshot(row, scene)
            self.assertTrue(filename)
            self.assertIsNone(store.attach_live_snapshot(row, scene))
            store.passages.flush()
        detector.assert_called_once_with(scene)
        self.assertEqual(enrich.call_args.args[1], plate)
        self.assertEqual((events.EVENT_DIR.parent / filename).read_bytes(), plate)

    def test_live_plain_jpeg_without_plate_stays_out_of_capture_history(self):
        store = events.CaptureStore(config(direction='exit'))
        row = store.add_event('1', events.now_iso(), 'exit', 'unique')
        with patch('anpr.detector.crop_single_plate_jpeg', return_value=None), \
                patch('anpr.integration.enrich_capture') as enrich:
            self.assertIsNone(store.attach_live_snapshot(row, jpeg(640, 480)))
        enrich.assert_not_called()
        self.assertEqual(events.recent(), [])

    def test_live_burst_batches_one_track_and_stops_at_a_different_plate(self):
        listener = events.AnprListener(config(direction='entry'))
        row = listener.store.add_event('1', events.now_iso(), 'entry', 'first')
        scenes = [jpeg(640, 480, color) for color in ('white', 'gray', 'red')]
        crops = [plate_jpeg(color=color) for color in ('white', 'gray', 'red')]
        boxes = [SimpleNamespace(x1=x, y1=20, x2=x+150, y2=80) for x in (10, 20, 300)]

        def publish(row, crop, root, **kwargs):
            if kwargs['on_early_ready']:
                self.assertTrue(kwargs['on_early_ready']())
            publish_test_capture(row, crop, root, **kwargs)

        with patch.object(listener, '_read_gate_snapshot', side_effect=scenes), \
                patch.object(listener._stopping, 'wait', return_value=False), \
                patch('anpr.detector.locate_single_plate_jpeg', side_effect=list(zip(crops, boxes))), \
                patch('anpr.integration.enrich_capture', side_effect=publish) as enrich:
            listener._grab_gate_snapshot(row)
            listener.store.passages.flush()
        enrich.assert_called_once()
        self.assertEqual(len(enrich.call_args.kwargs['ranked_crops']), 2)
        saved, = events.recent()
        self.assertEqual(saved['id'], row['id'])

    def test_repeated_gate_snapshots_save_only_the_winning_frame_and_read(self):
        import cv2
        import numpy as np

        from app import captures

        def crop(text, background):
            image = np.full((60, 200, 3), background, dtype=np.uint8)
            cv2.putText(image, text, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (35, 35, 35), 2)
            return cv2.imencode('.jpg', image)[1].tobytes()

        first, winner, late = [crop('B80829', shade) for shade in (220, 190, 175)]
        store = events.CaptureStore(config(direction='entry'))
        box = SimpleNamespace(x1=10, y1=20, x2=210, y2=80)

        def submit(frames, camera_id, capture_id, *, callback):
            import hashlib

            self.assertEqual(len(frames), 2)
            result = Future()
            result.set_result({
                'registration_crop_read': {'text': 'B80829', 'confidence': .99, 'frame_agreement': True},
                'preprocessing': {'segmentation_confidence': .90},
                'selected_frame_id': hashlib.sha256(winner).hexdigest(),
                'candidates': [{'text': 'B80822'}],
            })
            callback(result)

        with patch('anpr.integration.get_service', return_value=Mock(submit=submit)), \
                patch('anpr.gate_passages.Timer') as timer:
            with patch('dahua_events.time.monotonic', return_value=100):
                entry = store.add_event('1', '2026-12-23 09:05:00 GMT+3', 'entry', 'first')
                store.save_live_crops(entry, [first], entry['time'], box=box)
            with patch('dahua_events.time.monotonic', return_value=119):
                duplicate = store.add_event('1', '2026-12-23 09:05:19 GMT+3', 'entry', 'second')
                store.save_live_crops(duplicate, [winner], duplicate['time'], box=box)
            self.assertEqual(events.recent(), [])
            timer.assert_called_once_with(20, store.passages.finish, (entry['id'],))
            with patch('dahua_events.time.monotonic', return_value=120):
                _, finish, args = timer.call_args.args
                finish(*args)
            with patch('dahua_events.time.monotonic', return_value=124):
                duplicate = store.add_event('1', '2026-12-23 09:05:24 GMT+3', 'entry', 'third')
                store.save_live_crops(duplicate, [late], duplicate['time'], box=box)
            store.passages.flush()

        with patch('app.camera.recent', return_value=[]):
            saved, = captures()['items']
        self.assertEqual((saved['id'], saved['plate'], saved['time']), (entry['id'], 'B80829', entry['time']))
        self.assertEqual(saved['local_recognition']['candidates'], [])
        image, = events.EVENT_DIR.parent.glob('*-plate.jpg')
        self.assertEqual(image.read_bytes(), winner)
        visit, = events.visit_store().overview()['visits']
        self.assertEqual(visit['entry_capture_id'], entry['id'])
        with closing(events.visit_store().connect()) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM visit_reads').fetchone()[0], 1)

    def test_clear_agreement_publishes_early_and_late_frames_do_not_duplicate_it(self):
        first, second, late = [plate_jpeg(color=color) for color in ('white', 'silver', 'gray')]
        result = {
            'registration_crop_read': {
                'text': 'A17313', 'confidence': .99, 'frame_agreement': True, 'early_agreement': True,
            },
            'preprocessing': {'segmentation_confidence': .91},
        }

        def submit(frames, camera_id, capture_id, *, callback):
            future = Future()
            future.set_result({**result, 'selected_frame_id': frames[0].frame_id})
            callback(future)

        worker = Mock(submit=Mock(side_effect=submit))
        with (
            patch('anpr.integration.get_service', return_value=worker),
            patch('anpr.gate_passages.Timer') as timer,
        ):
            with patch('dahua_events.time.monotonic', return_value=100):
                row = self.store.add_event('1', '2026-12-23 09:05:00 GMT+3', 'entry', 'first')
                self.store.collect_images(row, [first])
            self.assertEqual(events.recent(), [])
            with patch('dahua_events.time.monotonic', return_value=102):
                self.store.collect_images(row, [second])
            capture, = events.recent()
            self.assertEqual((capture['id'], capture['plate'], capture['time']), (row['id'], 'A17313', row['time']))
            timer.return_value.cancel.assert_called_once()
            with patch('dahua_events.time.monotonic', return_value=118):
                repeated = self.store.add_event('1', '2026-12-23 09:05:18 GMT+3', 'entry', 'late')
                self.assertEqual(self.store.collect_images(repeated, [late]), capture['image_file'])
        worker.submit.assert_called_once()
        self.assertEqual(len(events.recent()), 1)
        with closing(events.visit_store().connect()) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM visit_reads').fetchone()[0], 1)

    def test_deadline_waits_for_in_flight_early_read_before_fallback(self):
        first, second = [plate_jpeg(color=color) for color in ('white', 'silver')]
        early, final = Future(), Future()

        def submit(frames, camera_id, capture_id, *, callback):
            pending = early if not early.done() else final
            pending.add_done_callback(callback)

        worker = Mock(submit=Mock(side_effect=submit))
        with (
            patch('anpr.integration.get_service', return_value=worker),
            patch('anpr.gate_passages.Timer') as timer,
        ):
            with patch('dahua_events.time.monotonic', return_value=100):
                row = self.store.add_event('1', '2026-12-23 09:05:00 GMT+3', 'entry', 'first')
                self.store.collect_images(row, [first, second])
            with patch('dahua_events.time.monotonic', return_value=120):
                _, finish, args = timer.call_args.args
                finish(*args)
            worker.submit.assert_called_once()
            self.assertEqual(events.recent(), [])
            early.set_result({'normalized_text': 'A17313'})
            self.assertEqual(worker.submit.call_count, 2)
            final.set_result({
                'selected_frame_id': worker.submit.call_args.args[0][0].frame_id,
                'registration_crop_read': {'text': 'A17313', 'confidence': .99, 'frame_agreement': True},
                'preprocessing': {'segmentation_confidence': .90},
            })
        capture, = events.recent()
        self.assertEqual(capture['plate'], 'A17313')

    def test_separate_capture_groups_of_same_plate_keep_only_sharpest_photo(self):
        from app import captures

        photos = [plate_jpeg(color=color) for color in ('white', 'silver', 'gray')]
        scores = [.71, .91, .80]
        result = {
            'registration_crop_read': {'text': 'A17313', 'confidence': .99},
            'preprocessing': {'segmentation_confidence': .90},
        }

        def recognize(row, photo, root, **kwargs):
            kwargs['on_selected'](photo, result, 'A17313', scores[photos.index(photo)])

        with patch('anpr.integration.enrich_capture', side_effect=recognize), patch('app.camera.recent', return_value=[]):
            for seconds, photo in zip((10, 13, 29), photos):
                row = self.store.new_row('1', f'2026-12-23 09:05:{seconds} GMT+3', 'entry')
                self.store.save_image(row, [photo], on_rejected=self.fail)
            capture, = captures()['items']
        self.assertEqual((capture['plate'], capture['time']), ('A17313', '2026-12-23 09:05:10 GMT+3'))
        self.assertEqual(capture['photo_revision'], .91)
        photo, = events.EVENT_DIR.parent.glob('*-plate.jpg')
        self.assertEqual(photo.read_bytes(), photos[1])
        with closing(events.visit_store().connect()) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM visit_reads').fetchone()[0], 1)

    def test_later_sharper_frame_replaces_photo_only_when_plate_matches(self):
        first, conflicting, agreeing = [plate_jpeg(color=color) for color in ('red', 'white', 'silver')]
        results = iter(('A17313', 'A17318', 'A17313'))

        def submit(image, camera_id, capture_id, *, callback):
            response = Future()
            response.set_result({
                'registration_crop_read': {'text': next(results), 'confidence': .99},
                'preprocessing': {'segmentation_confidence': .90},
            })
            callback(response)

        worker = Mock(submit=Mock(side_effect=submit))
        with (
            patch('anpr.integration.get_service', return_value=worker),
            patch('anpr.gate_passages.Timer'),
        ):
            row = self.store.new_row('1', '2026-12-23 09:05:00 GMT+3', 'entry')
            self.store.collect_images(row, [first])
            self.store.passages.flush()
            photo, = events.EVENT_DIR.parent.glob('*-plate.jpg')
            self.store.collect_images(row, [conflicting])
            self.assertEqual(photo.read_bytes(), first)
            self.store.collect_images(row, [agreeing])
            self.assertEqual(photo.read_bytes(), agreeing)
        capture, = events.recent()
        self.assertEqual((capture['id'], capture['plate']), (row['id'], 'A17313'))
        self.assertEqual(worker.submit.call_count, 3)
        with closing(events.visit_store().connect()) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM visit_reads').fetchone()[0], 1)

    def test_isolated_capture_publishes_after_the_collection_window(self):
        published = Event()

        def save(row, crop, root, **kwargs):
            publish_test_capture(row, crop, root, **kwargs)
            published.set()

        with patch.object(self.store.passages, 'window_seconds', .02), \
                patch('anpr.integration.enrich_capture', side_effect=save):
            row = self.store.add_event('1', events.now_iso(), 'entry', 'isolated')
            self.store.attach_snapshot(snapshot(), 'isolated')
            self.assertTrue(published.wait(2))
        saved, = events.recent()
        self.assertEqual(saved['id'], row['id'])

    def test_blank_plate_crop_is_not_sent_to_ocr_or_saved(self):
        row = self.store.add_event('1', events.now_iso(), 'entry', 'blank')
        with patch('anpr.integration.enrich_capture') as enrich:
            self.store.save_live_crops(row, [jpeg(200, 60)], row['time'])
            self.store.passages.flush()
        enrich.assert_not_called()
        self.assertEqual(events.recent(), [])

    def test_two_vehicles_open_separate_twenty_second_windows(self):
        first = self.store.new_row('1', events.now_iso(), 'entry')
        second = self.store.new_row('1', events.now_iso(), 'entry')
        first_crop = plate_jpeg('A17313')
        second_crop = plate_jpeg('B80829')
        with patch('anpr.gate_passages.Timer') as timer, \
                patch.object(self.store.passages, 'publish') as publish:
            with patch('dahua_events.time.monotonic', return_value=100):
                self.store.collect_images(first, [first_crop])
            with patch('dahua_events.time.monotonic', return_value=102):
                self.store.collect_images(second, [second_crop])
            self.assertEqual(timer.call_count, 2)
            self.assertEqual([call.args[0] for call in timer.call_args_list], [20, 20])
            publish.assert_not_called()
            self.store.passages.flush()
        self.assertEqual([call.args[0]['id'] for call in publish.call_args_list], [first['id'], second['id']])

    def test_shared_camera_collects_distinct_frames_for_the_same_event_id(self):
        def reject_early(row, crop, root, **kwargs):
            if kwargs['on_early_ready']:
                kwargs['on_rejected']()

        with patch('anpr.integration.enrich_capture', side_effect=reject_early) as enrich:
            self.store.attach_snapshot(snapshot(color='white'), 'passage')
            self.store.attach_snapshot(snapshot(color='gray'), 'passage')
            row = self.store.add_event('1', events.now_iso(), 'entry', 'passage')
            self.store.attach_snapshot(snapshot(color='red'), 'passage')
            self.assertEqual(events.recent(), [])
            self.store.passages.flush()
        self.assertEqual(enrich.call_args.args[0]['id'], row['id'])
        self.assertEqual(len(enrich.call_args.kwargs['ranked_crops']), 3)
        self.assertIsNone(enrich.call_args.kwargs['on_early_ready'])

    def test_similar_plates_in_the_same_position_remain_separate(self):
        import cv2
        import numpy as np

        from anpr.gate_passages import matches_sample, plate_sample

        def sample(text):
            image = np.full((60, 200, 3), 210, dtype=np.uint8)
            cv2.putText(image, text, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (35, 35, 35), 2)
            return plate_sample(cv2.imencode('.jpg', image)[1].tobytes())

        first = sample('B80829')
        for other in ('B80822', 'BB0829', 'C80829', 'B80820'):
            with self.subTest(other=other):
                self.assertFalse(matches_sample(first, sample(other), tracked=True))

    def test_multipart_transport_ignores_text_but_submits_image(self):
        listener = events.AnprListener(config(direction='entry', snapshot_on_event=False))
        data = b'Code=TrafficJunction;action=Pulse;data={"TrafficCar":{"PlateNumber":"WRONG"},"Lane":1}'
        wire = (b'--boundary\r\nContent-Type: text/plain\r\n\r\n'+data+
                b'\r\n--boundary\r\nContent-Type: image/jpeg\r\n\r\n'+snapshot()+b'\r\n--boundary--\r\n')
        response = Mock()
        response.status_code = 200
        response.headers = {'Content-Type': 'multipart/x-mixed-replace; boundary=boundary'}
        response.raw.read1.side_effect = [wire[:30], wire[30:80], wire[80:], b'']
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with patch('dahua_events.requests.get', return_value=response) as get, \
                patch('anpr.integration.enrich_capture', side_effect=publish_test_capture) as enrich:
            listener._listen_once()
            listener.store.passages.flush()
        self.assertEqual(get.call_count, 1)
        enrich.assert_called_once()
        self.assertTrue(events.recent()[0]['image_file'])

    def test_configuration_requires_unique_ids(self):
        path = events.EVENT_DIR.parent / 'cameras.json'
        entry = dict(id='one', name='Entry', url='http://camera/events', password_env='TEST_CAMERA_PASS')
        with patch.dict('os.environ', {'CAMERAS_FILE': str(path), 'TEST_CAMERA_PASS': 'secret'}):
            path.write_text(json.dumps([entry]))
            self.assertEqual(events.configurations()[0]['password'], 'secret')
            path.write_text(json.dumps([entry, entry]))
            with self.assertRaises(ValueError):
                events.configurations()

    def test_old_camera_reads_are_hidden_and_old_visit_database_is_not_used(self):
        self.store.persist({'id': 'old', 'time': events.now_iso(), 'plate': '12345',
                            'plate_identity': 'AA12345', 'raw_camera_text': 'AA12345',
                            'image_file': 'old-plate.jpg'})
        row, = events.recent()
        self.assertEqual(row['plate'], '')
        self.assertNotIn('raw_camera_text', row)
        self.assertNotIn('plate_identity', row)
        self.assertEqual(events.visit_store().path.name, 'local-visits.sqlite3')
