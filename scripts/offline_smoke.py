"""Prove installed inference can operate with outbound socket connections prohibited."""
import argparse,json,socket,sys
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, nargs='?', help='Optional plate photo')
    args = parser.parse_args()
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            parser.error(f'Could not load {args.image}')
    else:
        image = np.full((64, 180, 3), 220, np.uint8)
        cv2.putText(image, 'A01234', (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (25,)*3, 3)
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
