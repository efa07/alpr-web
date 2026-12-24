"""Upgrade the existing RTSP loop without OCR on full frames or unbounded frame retention."""
import json
import time
from pathlib import Path
import cv2
from .config import load_config
from .detector import local_detector
from .service import get_service
from .recognition.consensus import FrameObservation, FrameSelector, same_plate_track
from .recognition.imaging import ImageQualityAnalyzer,crop_plate
import trigger
from visits import VisitStore
from .integration import read_metadata


class RTSPRecognition:
    def __init__(self):
        self.detector=local_detector()
        self.config=load_config('rtsp')
        self.quality=ImageQualityAnalyzer(self.config)
        self.frames=FrameSelector(self.config)
        self.box=None;self.seen=0.;self.started=0.;self.track=0
        self.crossing=trigger.Crossing();self.line=trigger.get_line()
        self.saved_track=False

    def reset(self):
        self.track+=1;self.box=None;self.started=time.monotonic()
        self.crossing=trigger.Crossing();self.saved_track=False
        self.frames.tracks.clear()

    associated = staticmethod(same_plate_track)

    def process(self,frame,root):
        now=time.monotonic();line=trigger.get_line()
        if now-self.seen>.4 or line!=self.line:
            self.reset();self.line=line
        detections=self.detector.predict(frame)
        # Do not associate competing vehicles with a single-track crossing state.
        if len(detections)!=1:
            self.reset();return
        d=detections[0];b=d.bounding_box
        if self.box is not None and not self.associated(self.box,b): self.reset()
        self.box=b;self.seen=now
        if self.saved_track: return
        crop,complete=crop_plate(frame,(b.x1,b.y1,b.x2,b.y2),self.config.padding)
        try: quality=self.quality.analyze(crop,complete,d.confidence)
        except ValueError: return
        fid=str(time.time_ns())
        self.frames.add('rtsp',str(self.track),FrameObservation(fid,now,crop,quality))
        point=((b.x1+b.x2)/2/frame.shape[1],(b.y1+b.y2)/2/frame.shape[0])
        fire=self.crossing.update(point,line) if line else now-self.started>=self.config.observation_window_ms/1000*.8
        if not fire: return
        selected=self.frames.take('rtsp',str(self.track),now)
        if not selected: return
        self.saved_track=True
        stamp=f"{time.strftime('%Y%m%d-%H%M%S')}-{fid}-review"
        root=Path(root)
        best=selected[0].crop
        if not cv2.imwrite(str(root/(stamp+'-plate.jpg')),best): raise OSError('Plate write failed')
        if not cv2.imwrite(str(root/(stamp+'-full.jpg')),frame): raise OSError('Scene write failed')
        row={'plate':'','id':stamp,'confidence':None,'trigger':'line' if line else 'automatic',
             'recognition':'local_pending','time':time.strftime('%Y-%m-%d %H:%M:%S')}
        with (root/'captures.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        store = VisitStore.for_captures(root)
        store.save_other(row)
        metadata=root/'recognition';metadata.mkdir(exist_ok=True)
        dest=metadata/(stamp+'.json')
        def finish(future):
            temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(future.result(),ensure_ascii=False));temp.replace(dest)
            store.save_other(read_metadata(row.copy(), root))
        try: get_service().submit(selected,'rtsp',fid,complete,finish)
        except (RuntimeError,ValueError) as exc:
            from .recognition.schemas import RecognitionResult
            dest.write_text(json.dumps(RecognitionResult(errors=[str(exc)]).to_dict()))
            store.save_other(read_metadata(row.copy(), root))
