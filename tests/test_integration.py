import io,json,os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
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
    def test_legacy_api_contract(self):
        from types import SimpleNamespace
        fake=SimpleNamespace(predict=lambda im:[SimpleNamespace(ocr=SimpleNamespace(text='A12345',confidence=.9))])
        ok,data=cv2.imencode('.png',plate())
        with patch('app.upgraded_enabled',return_value=False),patch('app.get_alpr',return_value=fake):
            result=app.recognize(UploadFile(io.BytesIO(data.tobytes()),filename='plate.png'))
        self.assertEqual(result,{'plates':[{'text':'A12345','confidence':.9}],'full_image':False})
    def test_bad_upload(self):
        with self.assertRaises(HTTPException) as ctx: app.recognize(UploadFile(io.BytesIO(b'bad'),filename='bad'))
        self.assertEqual(ctx.exception.status_code,400)
    def test_upgraded_contract_and_null_confidence(self):
        future=Future();future.set_result({'normalized_text':'A12345','overall_confidence':None,'status':'NEEDS_REVIEW'})
        from unittest.mock import Mock
        service=Mock(config=Config());service.status.return_value={'ready':True};service.submit.return_value=future
        with patch('app.get_service',return_value=service): result=app.recognize_upgraded(plate())
        self.assertIsNone(result['plates'][0]['confidence']);self.assertEqual(result['plates'][0]['text'],'A12345')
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
        raw=snapshot(); _,crop=extract_plate_image(raw)
        self.assertTrue(raw.endswith(crop))

if __name__=='__main__':unittest.main()


def stalled_worker(pipe, config):
    pipe.send({'ready':True})
    try:
        pipe.recv()
        time.sleep(10)
    except EOFError: pass


class SupervisorTests(unittest.TestCase):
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
        from types import SimpleNamespace
        fake=SimpleNamespace(predict=lambda im:[SimpleNamespace(ocr=SimpleNamespace(text='A123',confidence=.9))])
        with patch('app.upgraded_enabled',return_value=False),patch('dahua_events.configurations',return_value=[]),patch('app.get_alpr',return_value=fake):
            with TestClient(app.app) as client:
                self.assertEqual(client.get('/').status_code,200)
                self.assertEqual(client.get('/api/recognition-status').json(),{'enabled':False})
                payload=client.get('/api/captures').json()
                self.assertTrue({'mode','online','cameras','items'}<=payload.keys())
                _,data=cv2.imencode('.png',plate())
                response=client.post('/api/recognize',files={'file':('plate.png',data.tobytes(),'image/png')})
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json()['plates'][0]['text'],'A123')
                self.assertEqual(client.post('/api/recognize',files={'file':('bad',b'bad','text/plain')}).status_code,400)
