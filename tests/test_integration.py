import io,json,os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import Mock, patch
from concurrent.futures import Future
import cv2
from fastapi import HTTPException,UploadFile
from anpr.config import Config
from anpr.service import RecognitionService
from anpr.feedback import save_feedback
from anpr.recognition.calibration import isotonic_fit
from tests.test_recognition import plate
import app

class IntegrationTests(unittest.TestCase):
    def test_bad_upload(self):
        with self.assertRaises(HTTPException) as ctx: app.recognize(UploadFile(io.BytesIO(b'bad'),filename='bad'))
        self.assertEqual(ctx.exception.status_code,400)
    def test_upload_uses_worker_and_preserves_null_confidence(self):
        future=Future();future.set_result({'normalized_text':'A12345','overall_confidence':None,'status':'NEEDS_REVIEW'})
        service=Mock(config=Config());service.status.return_value={'ready':True};service.submit.return_value=future
        ok, encoded = cv2.imencode('.png', plate())
        self.assertTrue(ok)
        with patch('app.get_service', return_value=service):
            result = app.recognize(UploadFile(io.BytesIO(encoded.tobytes()), filename='plate.png'))
        service.submit.assert_called_once()
        self.assertIsNone(result['plates'][0]['confidence']);self.assertEqual(result['plates'][0]['text'],'A12345')
    def test_scene_crop_requires_one_plate(self):
        from types import SimpleNamespace
        from anpr.detector import crop_single_plate_jpeg
        jpeg = cv2.imencode('.jpg', plate())[1].tobytes()
        detection = SimpleNamespace(bounding_box=SimpleNamespace(x1=10, y1=6, x2=130, y2=44))
        with patch('anpr.detector.detect_plates', return_value=[detection, detection]):
            self.assertIsNone(crop_single_plate_jpeg(jpeg))
        with patch('anpr.detector.detect_plates', return_value=[detection]):
            cropped = crop_single_plate_jpeg(jpeg)
        self.assertIsNotNone(cropped)
        import numpy as np
        self.assertLess(cv2.imdecode(np.frombuffer(cropped, np.uint8), 1).shape[1], plate().shape[1])

    def test_feedback_authorization(self):
        with patch.dict(os.environ,{'ANPR_REVIEW_TOKEN':'secret-token'}):
            with self.assertRaises(HTTPException) as ctx: app.recognition_review({},authorization='Bearer wrong')
            self.assertEqual(ctx.exception.status_code,401)
    def test_feedback_keeps_original_and_rejects_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cv2.imwrite(str(root/'event-a-plate.jpg'),plate())
            row=save_feedback(root,'event-a','አ A123','other','test')
            self.assertEqual(row['corrected_text'],'አA123');self.assertTrue(row['verified'])
            with self.assertRaises(ValueError): save_feedback(root,'../secret','A','other','test')
    def test_bounded_queue_backpressure(self):
        service=RecognitionService(Config(max_queue_size=1))
        with patch.object(service,'start',return_value=service):
            service.submit(plate())
            with self.assertRaises(RuntimeError): service.submit(plate())
        self.assertEqual(service.status()['queue_backlog'],1)
        service.close()
    def test_isotonic_pooling(self):
        table=isotonic_fit([.1,.2,.3,.4],[0,1,0,1])
        self.assertEqual(table['y'],[0,.5,1])
    def test_original_crop_bytes_retained(self):
        from test_dahua_events import snapshot
        from plate_image import extract_plate_image
        raw=snapshot(); crop=extract_plate_image(raw)
        self.assertTrue(raw.endswith(crop))

if __name__=='__main__':unittest.main()


def stalled_worker(pipe, config):
    pipe.send({'ready':True})
    try:
        pipe.recv()
        time.sleep(10)
    except EOFError: pass


class SupervisorTests(unittest.TestCase):
    def test_broken_worker_connection_retries_the_same_job(self):
        service = RecognitionService()
        result = {'normalized_text': 'C88380'}

        def launch():
            service.state['ready'] = True
            return True

        with (
            patch.object(service, '_launch', side_effect=launch) as restart,
            patch.object(service, '_request', side_effect=[BrokenPipeError(), result]) as request,
        ):
            try:
                response = service.submit(plate(), frame_id='gate-test').result(timeout=3)
            finally:
                service.close()
        self.assertEqual(response['normalized_text'], 'C88380')
        self.assertEqual(restart.call_count, 2)
        self.assertIs(request.call_args_list[0].args[0], request.call_args_list[1].args[0])

    def test_hard_timeout_terminates_worker_and_cleanup(self):
        service=RecognitionService(Config(max_processing_time_ms=50),worker_target=stalled_worker).start()
        try:
            end=time.monotonic()+5
            while not service.status()['ready'] and time.monotonic()<end: time.sleep(.01)
            self.assertTrue(service.status()['ready'])
            old=service.process.pid
            result=service.submit(plate()).result(timeout=3)
            self.assertTrue(result['budget_exceeded'])
            self.assertEqual(result['status'],'UNREADABLE')
            self.assertEqual(service.status()['timeouts'],1)
        finally: service.close()
        self.assertFalse(service.thread.is_alive())
        self.assertIsNone(service.process)


class HTTPTests(unittest.TestCase):
    def test_http_contracts_and_no_camera_network(self):
        from fastapi.testclient import TestClient
        future = Future()
        future.set_result({'normalized_text': 'A123', 'overall_confidence': None})
        service = Mock(config=Config())
        service.status.return_value = {'enabled': True, 'ready': True}
        service.submit.return_value = future
        with patch('app.get_service', return_value=service), patch('dahua_events.configurations', return_value=[]):
            with TestClient(app.app) as client:
                self.assertEqual(client.get('/').status_code,200)
                self.assertEqual(client.get('/api/recognition-status').json(),{'enabled': True, 'ready': True})
                payload=client.get('/api/captures').json()
                self.assertTrue({'mode','online','cameras','items'}<=payload.keys())
                _,data=cv2.imencode('.png',plate())
                response=client.post('/api/recognize',files={'file':('plate.png',data.tobytes(),'image/png')})
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json()['plates'][0]['text'],'A123')
                self.assertEqual(client.post('/api/recognize',files={'file':('bad',b'bad','text/plain')}).status_code,400)
        service.start.assert_called_once()
        service.close.assert_called_once()
