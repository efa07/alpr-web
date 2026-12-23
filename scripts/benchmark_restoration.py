import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from anpr.config import Config
from anpr.recognition.model_manager import ModelManager
from anpr.recognition.engines import SuperResolution,FastPlateEngine

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,default=Path('reports/restoration.json'))
    a=p.parse_args();cv2.setNumThreads(1);manager=ModelManager(Config());sr=SuperResolution(manager);ocr=FastPlateEngine(manager)
    rows=[]
    for path in sorted(a.folder.glob('*.jpg')):
        im=cv2.imread(str(path))
        if im is None or min(im.shape[:2])>=48: continue
        original=ocr.recognize(im).text
        for name,resize in [('bicubic',lambda x:cv2.resize(x,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)),
                            ('lanczos',lambda x:cv2.resize(x,None,fx=2,fy=2,interpolation=cv2.INTER_LANCZOS4)),('fsrcnn',sr.upscale)]:
            start=time.perf_counter()
            try:
                enhanced=resize(im);ms=(time.perf_counter()-start)*1000
                text=ocr.recognize(enhanced).text
                rows.append(dict(image=str(path),method=name,resize_ms=ms,original=original,text=text,changed=text!=original))
            except Exception as exc: rows.append(dict(image=str(path),method=name,error=str(exc)))
    summary={}
    for method in ('bicubic','lanczos','fsrcnn'):
        data=[r for r in rows if r['method']==method and 'error' not in r]
        summary[method]={'samples':len(data),'mean_resize_ms':float(np.mean([r['resize_ms'] for r in data])) if data else None,
                         'changed_predictions':sum(r['changed'] for r in data),'accuracy_change':None}
    a.output.write_text(json.dumps({'summary':summary,'note':'Changed OCR is not evidence of improved accuracy. No verified labels supplied. FSRCNN remains disabled.','rows':rows},indent=2))
    print(json.dumps(summary,indent=2))
