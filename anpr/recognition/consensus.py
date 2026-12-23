"""Bounded per-vehicle observations. Identity must come from a tracker, not OCR text."""
from collections import OrderedDict
from dataclasses import dataclass
import time
from .schemas import OCRResult

@dataclass
class FrameObservation:
    frame_id: str
    timestamp: float
    crop: object
    quality: dict


class FrameSelector:
    def __init__(self,config):
        self.config=config
        self.tracks=OrderedDict()

    def expire(self,now=None):
        now=time.monotonic() if now is None else now
        ttl=self.config.observation_window_ms/1000
        for key,items in list(self.tracks.items()):
            items[:]=[o for o in items if 0<=now-o.timestamp<=ttl]
            if not items: del self.tracks[key]

    def add(self,camera_id,track_id,observation):
        if not camera_id or not track_id: raise ValueError('Camera and vehicle track identities required')
        self.expire(observation.timestamp)
        key=(camera_id,track_id)
        if key not in self.tracks and len(self.tracks)>=self.config.max_tracks:
            self.tracks.popitem(last=False)
        items=self.tracks.setdefault(key,[])
        if any(o.frame_id==observation.frame_id for o in items): return
        items.append(observation)
        items.sort(key=lambda o:o.quality['quality_score'],reverse=True)
        del items[self.config.max_buffer_size:]
        self.tracks.move_to_end(key)

    def take(self,camera_id,track_id,now=None):
        self.expire(now)
        return self.tracks.pop((camera_id,track_id),[])[:self.config.best_frames]


class MultiFrameConsensus:
    def __init__(self,pipeline): self.pipeline=pipeline
    def recognize(self,frames):
        start=time.perf_counter(); observations=[]; results=[]
        seen=set()
        for frame in frames[:self.pipeline.config.best_frames]:
            if frame.frame_id in seen: continue
            if (time.perf_counter()-start)*1000>=self.pipeline.config.max_processing_time_ms: break
            seen.add(frame.frame_id)
            result=self.pipeline.recognize(frame.crop,frame_id=frame.frame_id,
                                           complete=frame.quality.get('plate_complete'))
            results.append(result)
            for candidate in result.candidates:
                for raw in candidate['observations']: observations.append(OCRResult(**raw))
        if not results:
            from .schemas import RecognitionResult
            return RecognitionResult()
        best=max(results,key=lambda r:r.quality.get('quality_score',0))
        fused=self.pipeline.fusion.fuse(observations,best.quality)
        fused.processing_time_ms=(time.perf_counter()-start)*1000
        registration = [r for r in results if r.registration_crop_read]
        if registration and len({r.registration_crop_read['text'] for r in registration}) == 1:
            best_registration = max(registration, key=lambda r: r.preprocessing['segmentation_confidence'])
            fused.registration_crop_read = best_registration.registration_crop_read
            fused.preprocessing = best_registration.preprocessing
            if not fused.normalized_text:
                fused.status = 'NEEDS_REVIEW'
        elif best.preprocessing:
            fused.preprocessing = best.preprocessing
        fused.errors=list(dict.fromkeys(e for r in results for e in r.errors))
        fused.budget_exceeded=fused.processing_time_ms>self.pipeline.config.max_processing_time_ms
        return fused
