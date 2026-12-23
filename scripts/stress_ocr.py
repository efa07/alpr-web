"""Six simulated camera producers with actual persistent CPU inference and memory sampling."""
import argparse,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,psutil,numpy as np
from anpr.config import Config
from anpr.service import RecognitionService

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--events',type=int,default=60);p.add_argument('--output',type=Path,default=Path('reports/stress.json'))
    a=p.parse_args();service=RecognitionService(Config()).start();start=time.monotonic()
    while not service.status()['ready'] and time.monotonic()-start<45: time.sleep(.05)
    if not service.status()['ready']: service.close();raise RuntimeError('Worker did not start')
    process=psutil.Process(service.process.pid)
    cpu0=sum(process.cpu_times()[:2]);memory=[process.memory_info().rss];begin=time.monotonic()
    image=cv2.imread(str(next(Path('captures').glob('*-plate.jpg'))))
    def task(i):
        started=time.perf_counter()
        try:
            result=service.submit(image,'simulated-'+str(i%6),str(i)).result(timeout=6)
            return {'ms':(time.perf_counter()-started)*1000,'status':result['status'],'errors':result['errors']}
        except Exception as exc:return {'ms':(time.perf_counter()-started)*1000,'status':'ERROR','errors':[str(exc)]}
    results=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(task,range(a.events)):
            results.append(result)
            if process.is_running(): memory.append(process.memory_info().rss)
    wall=time.monotonic()-begin;cpu=sum(process.cpu_times()[:2])-cpu0
    summary={'events':len(results),'simulated_cameras':6,'elapsed_seconds':wall,'throughput_per_second':len(results)/wall,
        'p50_total_ms':float(np.percentile([r['ms'] for r in results],50)),
        'p95_total_ms':float(np.percentile([r['ms'] for r in results],95)),
        'peak_worker_rss_mb':max(memory)/1024**2,'rss_growth_mb':(memory[-1]-memory[0])/1024**2,
        'worker_cpu_percent_one_core':100*cpu/wall,'service':service.status(),
        'errors':sum(bool(r['errors']) for r in results),
        'note':'Finite soak, not proof of indefinite leak freedom. Total latency includes queue wait; no camera networking.'}
    service.close();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
