import json
import struct
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
import dahua_events as events


def jpeg(w, h):
    output = BytesIO()
    Image.new('RGB', (w, h), 'white').save(output, 'JPEG')
    return output.getvalue()


def snapshot(plate='AA49997A'):
    scene, crop = jpeg(640, 480), jpeg(150, 60)
    comment = bytearray(2044)
    comment[:4] = b'\x01\x10\x00\xee'
    comment[20:20+len(plate)] = plate.encode('ascii')
    struct.pack_into('<II', comment, 368, len(scene)+len(comment)+4, len(crop))
    return scene[:2] + b'\xff\xfe\x07\xfe' + comment + scene[2:] + crop


def config(cid='one'):
    return dict(id=cid, name='Camera '+cid, url='http://camera/cgi-bin/eventManager.cgi?action=attach&codes=[All]', user='admin', password='test')


class EventTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch.object(events, 'EVENT_DIR', Path(temp.name)/'events'))
        self.store = events.CaptureStore(config())

    def add(self, store=None, plate='AA49997A', lane=None):
        return (store or self.store).add_plate(plate, lane, events.now_iso(), '', 15)

    def test_event_then_image_and_restart_read(self):
        row, merged = self.add()
        self.assertFalse(merged)
        self.assertEqual(row['plate'], '49997')
        self.assertFalse(row['image_file'])
        self.store.attach_snapshot(snapshot())
        saved = events.recent()[0]
        self.assertTrue((events.EVENT_DIR.parent/saved['image_file']).exists())
        self.assertEqual(saved['camera_id'], 'one')
        self.assertIsNone(saved['confidence'])

    def test_image_before_event_and_deduplication(self):
        self.store.attach_snapshot(snapshot())
        first, _ = self.add()
        self.assertTrue(first['image_file'])
        second, merged = self.add(lane='2')
        self.assertTrue(merged)
        self.assertEqual(second['id'], first['id'])
        self.assertEqual(events.recent()[0]['lane'], '2')

    def test_camera_and_full_plate_isolation(self):
        second = events.CaptureStore(config('two'))
        self.store.attach_snapshot(snapshot())
        row, _ = self.add(second)
        self.assertFalse(row['image_file'])
        other, _ = self.add(plate='BB49997B')
        self.assertFalse(other['image_file'])
        own, _ = self.add()
        self.assertTrue(own['image_file'])
        self.assertEqual(len(events.recent()), 3)

    def test_expired_and_invalid_images(self):
        with patch('dahua_events.time.monotonic', return_value=0):
            self.store.attach_snapshot(snapshot())
        with patch('dahua_events.time.monotonic', return_value=11):
            row, _ = self.add()
        self.assertFalse(row['image_file'])
        self.assertIsNone(self.store.attach_snapshot(jpeg(640,480)))
        self.assertIsNone(self.store.attach_snapshot(snapshot()[:-10]))
        self.assertFalse(events.recent()[0]['image_file'])

    def test_multipart_connection_and_snapshot_fallback(self):
        listener = events.AnprListener(config())
        data = b'Code=TrafficJunction;action=Pulse;data={"TrafficCar":{"PlateNumber":"AA49997A"},"Lane":1}'
        wire = b'--boundary\r\nContent-Type: text/plain\r\n\r\n'+data+b'\r\n--boundary--\r\n'
        response = Mock()
        response.status_code = 200
        response.headers = {'Content-Type': 'multipart/x-mixed-replace; boundary=boundary'}
        response.raw.read1.side_effect = [wire[:30], wire[30:80], wire[80:], b'']
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        photo = Mock(status_code=200, content=snapshot())
        with patch('dahua_events.requests.get', side_effect=[response, photo]) as get:
            listener._listen_once()
        self.assertEqual(get.call_count, 2)
        self.assertTrue(events.recent()[0]['image_file'])
        listener.stop()
        self.assertTrue(listener._stopping.is_set())

    def test_configuration_requires_unique_ids(self):
        path = events.EVENT_DIR.parent/'cameras.json'
        entry = dict(id='one', name='Entry', url='http://camera/events', password_env='TEST_CAMERA_PASS')
        with patch.dict('os.environ', {'CAMERAS_FILE':str(path), 'TEST_CAMERA_PASS':'secret'}):
            path.write_text(json.dumps([entry]))
            self.assertEqual(events.configurations()[0]['password'], 'secret')
            path.write_text(json.dumps([entry, entry]))
            with self.assertRaises(ValueError):
                events.configurations()

    def test_configured_direction_overrides_lane_and_status_has_no_secrets(self):
        camera = {**config(), 'direction': 'exit'}
        listener = events.AnprListener(camera)
        with patch.object(listener, '_grab_camera_snapshot'):
            listener._handle_plate_event({'PlateNumber': 'AA49997A', 'Lane': 1})
        self.assertEqual(events.recent()[0]['direction'], 'exit')
        listener.set_status('listening', 'Connected', True)
        self.assertEqual(listener.status['host'], 'camera')
        self.assertEqual(listener.status['direction'], 'exit')
        self.assertNotIn('password', listener.status)
        self.assertNotIn('url', listener.status)


if __name__ == '__main__':
    unittest.main()
