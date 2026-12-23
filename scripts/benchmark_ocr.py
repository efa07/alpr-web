"""Same-image latency/accuracy comparison. Only verified labels count as ground truth."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import resource
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from anpr.config import load_config,ROOT
from anpr.recognition.pipeline import RecognitionPipeline
from anpr.recognition.engines import FastPlateEngine,PaddleEngine
from anpr.recognition.model_manager import ModelManager
from anpr.recognition.validation import normalize


def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        out=[i]
        for j,y in enumerate(b,1): out.append(min(out[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=out
    return row[-1]


def evaluate(args):
    cv2.setNumThreads(1)
    if args.labels:
        with args.labels.open(newline='') as stream:
            records=list(csv.DictReader(stream))
        records=[r for r in records if r.get('verified','').lower()=='true' and r.get('text')]
        if not records: raise ValueError('No verified OCR transcriptions; review/import labels first')
    else:
        paths=[args.input] if args.input.is_file() else sorted(args.input.glob(args.glob))
        records=[{'image':str(p),'text':'','category':'unlabeled'} for p in paths]
    if args.limit: records=records[:args.limit]
    if not records: raise ValueError('No images')
    config=replace(load_config(),mode=args.mode,secondary_enabled=args.engine=='combined',
                   super_resolution_enabled=args.super_resolution,max_processing_time_ms=args.budget)
    manager=ModelManager(config)
    load_start=time.perf_counter()
    pipeline=RecognitionPipeline(config,manager=manager)
    engine=None
    if args.engine=='paddle-adaptive': pipeline.primary=PaddleEngine(manager)
    if args.engine=='legacy':
        from fast_alpr.default_ocr import DefaultOCR
        import onnxruntime as ort
        entry=manager.entry('legacy'); opts=ort.SessionOptions(); opts.intra_op_num_threads=1; opts.inter_op_num_threads=1
        engine=DefaultOCR(model_path=ROOT/entry['model'],config_path=ROOT/entry['config'],device='cpu',
                          providers=['CPUExecutionProvider'],sess_options=opts)
    elif args.engine=='fastplate': engine=FastPlateEngine(manager)
    elif args.engine=='paddle': engine=PaddleEngine(manager)
    warm=np.full((64,128,3),127,np.uint8)
    # Warm actual engines, independently from per-image measurements.
    if engine:
        engine.predict(warm) if args.engine=='legacy' else engine.recognize(warm)
    else:
        for e in [pipeline.primary]+([pipeline.secondary] if config.secondary_enabled else []):
            try: e.recognize(warm)
            except Exception: pass
    loading=(time.perf_counter()-load_start)*1000
    results=[]; cpu_start=time.process_time(); wall_start=time.perf_counter()
    initial_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    for repeat in range(args.repeat):
        for record in records:
            frame=cv2.imread(record['image']); start=time.perf_counter()
            try:
                if frame is None: raise ValueError('Cannot decode image')
                if engine:
                    pred=engine.predict(frame) if args.engine=='legacy' else engine.recognize(frame)
                    text=pred.text; metadata={'status':'NEEDS_REVIEW','errors':[],'registration_number':None}
                else:
                    res=pipeline.recognize(frame); text=res.normalized_text; metadata=res.to_dict()
                latency=(time.perf_counter()-start)*1000
                target=normalize(record.get('text',''))
                result={'image':record['image'],'repeat':repeat,'category':record.get('category','unclassified'),
                    'text':text,'target':target,'latency_ms':latency,'status':metadata['status'],
                    'errors':metadata['errors'],'exact_complete':normalize(text)==target if target else None,
                    'edit_distance':distance(target,normalize(text)) if target else None,
                    'target_characters':len(target),'registration_exact':None,'region_exact':None,'category_exact':None}
                for label,field,metric in [('registration_number','registration_number','registration_exact'),
                        ('region_code','region_code','region_exact'),('category_code','category_code','category_exact')]:
                    if record.get(label): result[metric]=metadata.get(field)==record[label]
                results.append(result)
            except Exception as exc:
                results.append(dict(image=record['image'],repeat=repeat,category=record.get('category','unclassified'),text='',
                    target=record.get('text',''),latency_ms=(time.perf_counter()-start)*1000,status='UNREADABLE',
                    errors=[str(exc)],exact_complete=False if record.get('text') else None,
                    edit_distance=len(record.get('text','')) if record.get('text') else None,target_characters=len(record.get('text','')),
                    registration_exact=None,region_exact=None,category_exact=None))
    wall=time.perf_counter()-wall_start; cpu=time.process_time()-cpu_start
    def summarize(rows):
        latency=[r['latency_ms'] for r in rows]; labeled=[r for r in rows if r['exact_complete'] is not None]
        accepted=[r for r in labeled if r['status']=='ACCEPTED']
        summary={'samples':len(rows),'labeled_samples':len(labeled),'mean_ms':float(np.mean(latency)),
            'p50_ms':float(np.percentile(latency,50)),'p95_ms':float(np.percentile(latency,95)),
            'p99_ms':float(np.percentile(latency,99)),
            'exact_complete_accuracy':sum(r['exact_complete'] for r in labeled)/len(labeled) if labeled else None,
            'character_error_rate':sum(r['edit_distance'] for r in labeled)/sum(r['target_characters'] for r in labeled) if labeled else None,
            'incorrect_acceptance_rate':sum(not r['exact_complete'] for r in accepted)/len(accepted) if accepted else None,
            'review_rate':sum(r['status']=='NEEDS_REVIEW' for r in rows)/len(rows),
            'unreadable_rate':sum(r['status']=='UNREADABLE' for r in rows)/len(rows),
            'coverage':sum(bool(r['text']) for r in rows)/len(rows)}
        for metric in ('registration_exact','region_exact','category_exact'):
            values=[r[metric] for r in rows if r[metric] is not None]
            summary[metric+'_accuracy']=sum(values)/len(values) if values else None
        return summary
    categories=sorted(set(r['category'] for r in results))
    summary={'engine':args.engine,'mode':args.mode,'unique_images':len(records),'repeat':args.repeat,
        'evaluation_scope':'OCR on supplied crops; not end-to-end detection', 'overall':summarize(results),
        'categories':{c:summarize([r for r in results if r['category']==c]) for c in categories},
        'model_load_and_warmup_ms':loading,'cpu_seconds':cpu,'wall_seconds':wall,
        'cpu_percent_one_core':100*cpu/wall,'throughput_per_second':len(results)/wall,
        'peak_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'peak_rss_growth_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024-initial_rss,
        'model_status':manager.status()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps({'summary':summary,'results':results},indent=2,ensure_ascii=False))
    with args.output.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('captures'))
    p.add_argument('--glob',default='*-plate.jpg');p.add_argument('--labels',type=Path);p.add_argument('--output',type=Path,default=Path('reports/benchmark'))
    p.add_argument('--engine',choices=['legacy','fastplate','paddle','adaptive','paddle-adaptive','combined'],default='combined')
    p.add_argument('--mode',choices=['fast','balanced','accuracy'],default='balanced')
    p.add_argument('--super-resolution',action='store_true');p.add_argument('--budget',type=int,default=1000)
    p.add_argument('--repeat',type=int,default=1);p.add_argument('--limit',type=int)
    evaluate(p.parse_args())
