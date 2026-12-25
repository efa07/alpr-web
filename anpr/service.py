"""One persistent OCR process, bounded queue, hard inference deadline, no camera blocking."""
from concurrent.futures import Future
from dataclasses import replace
import logging
import multiprocessing as mp
import queue
import threading
import time
import cv2
from .config import load_config,camera_config
from .recognition.schemas import RecognitionResult

log=logging.getLogger(__name__)


def _worker(pipe,config):
    import os
    os.environ['OMP_NUM_THREADS']=str(config.inference_threads)
    os.environ['OMP_THREAD_LIMIT']=str(config.inference_threads)
    cv2.setNumThreads(1)
    from .recognition.pipeline import RecognitionPipeline
    from .recognition.model_manager import ModelManager
    import psutil
    psutil.cpu_percent(interval=None)
    manager=ModelManager(config)
    base=RecognitionPipeline(config,manager=manager)
    import numpy as np
    warm=np.full((64,128,3),127,np.uint8)
    for engine,enabled in ((base.primary, True), (base.secondary, config.secondary_enabled),
                            (base.ethiopian, base.ethiopian is not None)):
        if enabled:
            try: engine.recognize(warm)
            except Exception:
                log.warning('OCR engine unavailable during warm-up',exc_info=True)
                if config.device == 'cuda' and engine in (base.primary, base.secondary):
                    pipe.send({'ready': False, 'models': manager.status()})
                    return
    pipe.send({'ready':True,'models':manager.status()})
    try:
        while True:
            job=pipe.recv()
            if job is None: break
            image,camera_id,frame_id,complete=job
            try:
                per_camera=camera_config(config,camera_id)
                # All cameras share model sessions and thread counts, not duplicated models.
                per_camera=replace(per_camera,primary_model=config.primary_model,
                                   model_manifest=config.model_manifest,inference_threads=config.inference_threads)
                pressure=(config.device == 'cpu' and psutil.cpu_percent(interval=None)>85
                          or psutil.virtual_memory().available<1024**3)
                if pressure:
                    # Preserve serial extraction. Gate matching cannot use full-plate OCR alone.
                    per_camera=replace(per_camera,mode='fast' if per_camera.mode == 'fast' else 'balanced',
                                       preprocessing_options={**per_camera.preprocessing_options, 'max_alternatives': 0},
                                       max_variants=1, super_resolution_enabled=False)
                pipeline=RecognitionPipeline(per_camera,manager=manager)
                if isinstance(image,list):
                    from .recognition.consensus import MultiFrameConsensus
                    result=MultiFrameConsensus(pipeline).recognize(image).to_dict()
                else:
                    result=pipeline.recognize(image,frame_id,complete).to_dict()
                result['workload_reduced']=pressure
                pipe.send(result)
            except Exception as exc:
                log.exception('Recognition job failed')
                pipe.send(RecognitionResult(errors=[f'{type(exc).__name__}: {exc}']).to_dict())
    except (EOFError,BrokenPipeError): pass
    finally:
        manager.close(); pipe.close()


class RecognitionService:
    def __init__(self,config=None,worker_target=None):
        self.config=config or load_config()
        self.worker_target=worker_target or _worker
        self.jobs=queue.Queue(maxsize=self.config.max_queue_size)
        self.stop_event=threading.Event()
        self.thread=None; self.process=None; self.pipe=None
        self.state={'ready':False,'device': self.config.device,'processed':0,'dropped':0,'timeouts':0,'models':{}}
        self.lock=threading.Lock()

    def start(self):
        with self.lock:
            if self.thread is None:
                self.thread=threading.Thread(target=self._run,name='anpr-supervisor',daemon=True)
                self.thread.start()
        return self

    def submit(self,image,camera_id=None,frame_id='still',complete=None,callback=None):
        from .recognition.imaging import valid_image
        if isinstance(image,list):
            if not image or len(image)>camera_config(self.config, camera_id).best_frames:
                raise ValueError('Invalid frame batch size')
            for observation in image: valid_image(observation.crop,self.config.max_crop_pixels)
            image=[replace(o,crop=o.crop.copy()) for o in image]
        else:
            valid_image(image,self.config.max_crop_pixels)
            image=image.copy()
        if self.stop_event.is_set(): raise RuntimeError('OCR service stopped')
        future=Future()
        if callback: future.add_done_callback(callback)
        try: self.jobs.put_nowait((time.monotonic(),future,image,camera_id,frame_id,complete))
        except queue.Full:
            self.state['dropped']+=1
            raise RuntimeError('OCR queue full; retry with a newer frame')
        self.start()
        return future

    def _launch(self):
        self._kill()
        context=mp.get_context('spawn')
        parent,child=context.Pipe()
        self.pipe=parent
        self.process=context.Process(target=self.worker_target,args=(child,self.config),daemon=True)
        self.process.start(); child.close()
        end=time.monotonic()+45
        while not self.stop_event.is_set() and time.monotonic()<end:
            if parent.poll(.1):
                try:
                    self.state.update(parent.recv())
                    return self.state['ready']
                except (EOFError, OSError):
                    break
            if not self.process.is_alive(): break
        self.state['ready']=False
        self._kill()
        return False

    def _kill(self):
        self.state['ready']=False
        if self.process:
            if self.process.is_alive(): self.process.terminate()
            self.process.join(timeout=1)
            if self.process.is_alive(): self.process.kill(); self.process.join(timeout=1)
            self.process.close(); self.process=None
        if self.pipe: self.pipe.close(); self.pipe=None

    def _request(self, job, budget):
        self.pipe.send(job)
        end = time.monotonic() + budget
        while not self.stop_event.is_set() and time.monotonic() < end:
            if self.pipe.poll(min(.05, max(0, end - time.monotonic()))):
                return self.pipe.recv()
        return None

    def _run(self):
        try:
            while not self.stop_event.is_set():
                if not self.state['ready']:
                    if not self._launch():
                        self.stop_event.wait(1); continue
                try: created,future,image,camera_id,frame_id,complete=self.jobs.get(timeout=.1)
                except queue.Empty: continue
                try:
                    if future.cancelled(): continue
                    if time.monotonic()-created>self.config.queue_max_age_seconds:
                        self.state['dropped']+=1
                        future.set_result(RecognitionResult(errors=['Stale queued frame dropped']).to_dict()); continue
                    frame_count = len(image) if isinstance(image, list) else 1
                    budget = camera_config(self.config, camera_id).max_processing_time_ms * frame_count / 1000
                    job = (image, camera_id, frame_id, complete)
                    try:
                        response = self._request(job, budget)
                    except (OSError, EOFError):
                        log.warning('OCR worker connection closed; retrying capture %s once', frame_id)
                        if self.stop_event.is_set() or not self._launch():
                            raise
                        response = self._request(job, budget)
                    if response is None:
                        self.state['timeouts']+=1
                        self._kill()
                        response=RecognitionResult(errors=['OCR hard deadline exceeded'],budget_exceeded=True).to_dict()
                    response['queue_wait_ms']=(time.monotonic()-created)*1000-response.get('processing_time_ms',0)
                    if not future.done(): future.set_result(response)
                    self.state['processed']+=1
                except Exception as exc:
                    log.exception('OCR worker failure')
                    if not future.done(): future.set_result(RecognitionResult(errors=[f'Worker failure: {type(exc).__name__}']).to_dict())
                    self._kill()
                finally: self.jobs.task_done()
        finally:
            self._kill()
            while True:
                try:
                    _,future,*_=self.jobs.get_nowait()
                    if not future.done(): future.set_result(RecognitionResult(errors=['Service stopped']).to_dict())
                    self.jobs.task_done()
                except queue.Empty: break

    def status(self):
        status={**self.state,'queue_backlog':self.jobs.qsize(),'enabled':True}
        try:
            import psutil
            if self.process and self.process.pid:
                process=psutil.Process(self.process.pid)
                status['worker_rss_mb']=process.memory_info().rss/1024**2
                status['worker_threads']=process.num_threads()
        except Exception:
            log.debug('Worker metrics unavailable during process transition', exc_info=True)
        return status

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=4)
        else:
            while True:
                try:
                    _, future, *_ = self.jobs.get_nowait()
                    future.cancel(); self.jobs.task_done()
                except queue.Empty: break

_service=None
_service_lock=threading.Lock()
def get_service():
    global _service
    with _service_lock:
        if _service is None or _service.stop_event.is_set(): _service=RecognitionService()
        return _service
