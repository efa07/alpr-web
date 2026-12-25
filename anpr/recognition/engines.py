import csv
import io
import os
import subprocess
import time
import cv2
import numpy as np
from .schemas import OCRResult


def onnx_providers(device):
    if device == 'cpu':
        return ['CPUExecutionProvider']
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('CUDA requested but ONNX Runtime has no CUDA provider. Install the GPU dependencies.')
    return ['CUDAExecutionProvider', 'CPUExecutionProvider']


def check_session(session, providers):
    # ORT can silently recreate an entirely CPU session when CUDA fails to load.
    if session.get_providers()[:1] != providers[:1]:
        raise RuntimeError(f'Failed to initialize {providers[0]}. Check the driver and runtime libraries.')
    if providers[0] == 'CUDAExecutionProvider':
        session.disable_fallback()


class FastPlateEngine:
    def __init__(self,manager): self.manager=manager

    def _load(self,entry):
        import onnxruntime as ort
        from fast_plate_ocr import LicensePlateRecognizer
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=self.manager.config.inference_threads
        opts.inter_op_num_threads=1
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        device = self.manager.config.device
        providers = onnx_providers(device)
        model=LicensePlateRecognizer(onnx_model_path=self.manager.config.path(entry['model']),
            plate_config_path=self.manager.config.path(entry['config']), device=device,
            providers=providers, sess_options=opts)
        check_session(model.model, providers)
        inputs=model.model.get_inputs()
        expected=[model.config.img_height,model.config.img_width,1 if model.config.image_color_mode=='grayscale' else 3]
        if len(inputs)!=1 or inputs[0].name!='input' or inputs[0].type!='tensor(uint8)' or inputs[0].shape[1:]!=expected:
            raise ValueError('OCR model must have matching uint8 NHWC input named input')
        output=next((o for o in model.model.get_outputs() if o.name==model.plate_output_name),None)
        if output is None or output.shape[-2:]!=[model.config.max_plate_slots,len(model.config.alphabet)]:
            raise ValueError('Model output slots/vocabulary do not match the plate config')
        # Letterbox explicitly before model resize, preserving the original crop ratio.
        return model

    def recognize(self,image):
        start=time.perf_counter()
        model=self.manager.get(self.manager.config.primary_model,self._load)
        h,w=model.config.img_height,model.config.img_width
        scale=min(w/image.shape[1],h/image.shape[0])
        nw,nh=max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale))
        resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
        background=tuple(int(v) for v in np.median(image.reshape(-1,3),axis=0))
        padded=cv2.copyMakeBorder(resized,(h-nh)//2,h-nh-(h-nh)//2,(w-nw)//2,w-nw-(w-nw)//2,
                                 cv2.BORDER_CONSTANT,value=background)
        code=cv2.COLOR_BGR2GRAY if model.config.image_color_mode=='grayscale' else cv2.COLOR_BGR2RGB
        prediction=model.run(cv2.cvtColor(padded,code),return_confidence=True)[0]
        probs=[] if prediction.char_probs is None else np.asarray(prediction.char_probs).reshape(-1).tolist()[:len(prediction.plate)]
        return OCRResult('fastplateocr',prediction.plate,float(np.mean(probs)) if probs else None,
                         probs,(time.perf_counter()-start)*1000)


class PaddleEngine:
    def __init__(self,manager): self.manager=manager
    def _load(self,entry):
        # Local model_dir is mandatory; prevent automatic model source probing.
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
        device = 'cpu'
        if self.manager.config.device == 'cuda':
            import paddle
            if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
                raise RuntimeError('CUDA requested but Paddle cannot see a GPU. Check paddlepaddle-gpu and the driver.')
            device = 'gpu:0'
        from paddleocr import TextRecognition
        return TextRecognition(model_name='en_PP-OCRv5_mobile_rec',
            model_dir=str(self.manager.config.path(entry['directory'])),device=device,
            enable_hpi=False,enable_mkldnn=False,cpu_threads=self.manager.config.inference_threads)
    def recognize(self,image):
        return self.recognize_batch([image])[0]

    def recognize_batch(self, images):
        start=time.perf_counter()
        model=self.manager.get('paddle',self._load)
        results = list(model.predict(input=images, batch_size=len(images)))
        if len(results) != len(images):
            raise RuntimeError('Paddle returned an incomplete batch')
        elapsed = (time.perf_counter() - start) * 1000
        return [self._decode(result, elapsed / len(images)) for result in results]

    @staticmethod
    def _decode(result, elapsed):
        data=result.json
        if isinstance(data,str):
            import json
            data=json.loads(data)
        data=data.get('res',data)
        confidence=data.get('rec_score')
        return OCRResult('paddleocr',data.get('rec_text',''),
                         float(confidence) if confidence is not None else None,
                         processing_time_ms=elapsed)


class AmharicEngine:
    """Optional subprocess baseline, PNG over pipes, no temporary camera images."""
    def recognize(self,image,timeout=.5):
        start=time.perf_counter()
        ok,encoded=cv2.imencode('.png',image)
        if not ok: raise ValueError('PNG encoding failed')
        result=subprocess.run(['tesseract','stdin','stdout','-l','amh','--psm','6','tsv'],
            input=encoded.tobytes(),capture_output=True,timeout=timeout,check=True,
            env={**os.environ,'OMP_THREAD_LIMIT':'1'})
        words=[]; scores=[]
        for row in csv.DictReader(io.StringIO(result.stdout.decode('utf-8')),delimiter='\t'):
            word=row.get('text','').strip()
            if word:
                words.append(word)
                score=float(row['conf'])
                if score>=0: scores.append(score/100)
        return OCRResult('tesseract-amh',' '.join(words),float(np.mean(scores)) if scores else None,
                         processing_time_ms=(time.perf_counter()-start)*1000)


class SuperResolution:
    def __init__(self,manager): self.manager=manager
    def _load(self,entry):
        if entry.get('scale') != self.manager.config.super_resolution_scale:
            raise ValueError('FSRCNN model scale does not match configuration')
        sr=cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(self.manager.config.path(entry['model'])))
        sr.setModel('fsrcnn',self.manager.config.super_resolution_scale)
        sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return sr
    def upscale(self,image):
        return self.manager.get('fsrcnn',self._load).upsample(image)
