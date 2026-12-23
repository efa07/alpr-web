"""Evaluate true independent frames grouped by verified camera/event IDs."""
import argparse,csv,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import defaultdict
import cv2
from anpr.config import load_config
from anpr.recognition.pipeline import RecognitionPipeline
from anpr.recognition.consensus import MultiFrameConsensus,FrameObservation
from anpr.recognition.validation import normalize

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('labels',type=Path);p.add_argument('--output',type=Path,default=Path('reports/consensus'))
    a=p.parse_args();groups=defaultdict(list)
    with a.labels.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('verified')!='true' or not row.get('camera_id') or not row.get('event_id') or not row.get('text'):
                raise ValueError('Verified transcription, camera_id and event_id required for every frame')
            groups[(row['camera_id'],row['event_id'])].append(row)
    pipeline=RecognitionPipeline(load_config());consensus=MultiFrameConsensus(pipeline);rows=[]
    for (camera,event),items in groups.items():
        target={normalize(i['text']) for i in items}
        if len(target)!=1: raise ValueError('Conflicting ground truth within an event')
        frames=[];seen=set()
        from anpr.recognition.model_manager import sha256
        for item in items:
            digest=sha256(item['image'])
            if digest in seen: continue
            seen.add(digest);image=cv2.imread(item['image'])
            q=pipeline.quality.analyze(image)
            frames.append(FrameObservation(digest,time.monotonic(),image,q))
        if len(frames)<2: continue
        frames.sort(key=lambda f:f.quality['quality_score'],reverse=True)
        single=pipeline.recognize(frames[0].crop);multi=consensus.recognize(frames)
        expected=next(iter(target))
        rows.append(dict(camera=camera,event=event,independent_frames=len(frames),target=expected,
            single=single.normalized_text,multi=multi.normalized_text,single_correct=single.normalized_text==expected,
            multi_correct=multi.normalized_text==expected,single_ms=single.processing_time_ms,multi_ms=multi.processing_time_ms))
    if not rows: raise ValueError('No verified multi-frame events; do not duplicate stills to simulate independent evidence')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.with_suffix('.json').write_text(json.dumps({'events':len(rows),
        'single_accuracy':sum(r['single_correct'] for r in rows)/len(rows),
        'multi_accuracy':sum(r['multi_correct'] for r in rows)/len(rows),'rows':rows},indent=2))
    with a.output.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
