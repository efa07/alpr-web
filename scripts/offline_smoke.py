"""Prove installed inference can operate with outbound socket connections prohibited."""
import json,socket,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def forbidden(*args,**kwargs): raise AssertionError('Offline inference attempted a network connection')
socket.socket.connect=forbidden
socket.create_connection=forbidden
import cv2
import numpy as np
from anpr.config import Config
from anpr.recognition.pipeline import RecognitionPipeline
from anpr.recognition.engines import AmharicEngine
from anpr.detector import local_detector

if __name__=='__main__':
    cv2.setNumThreads(1)
    image=cv2.imread(str(next(Path('captures').glob('*-plate.jpg'))))
    pipeline=RecognitionPipeline(Config())
    primary=pipeline.primary.recognize(image)
    secondary=pipeline.secondary.recognize(image)
    amharic=AmharicEngine().recognize(image,timeout=3)
    import paddle
    assert not paddle.is_compiled_with_cuda(), 'GPU Paddle build is not permitted'
    detection=local_detector().predict(image)
    blank=pipeline.recognize(np.zeros((64,128,3),np.uint8))
    assert blank.status=='UNREADABLE'
    assert pipeline.manager._models['fastplate'].model.get_providers()==['CPUExecutionProvider']
    print(json.dumps({'offline':True,'fastplate_ms':primary.processing_time_ms,'paddle_ms':secondary.processing_time_ms,
        'amharic_ms':amharic.processing_time_ms,'detector_operational':True,'blank_status':blank.status,
        'models':pipeline.manager.status()},indent=2))
