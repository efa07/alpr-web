"""Optional isotonic calibration, bound to exact model/config assets and release review."""
import hashlib,json
import numpy as np
from dataclasses import asdict


def fingerprint(config):
    digest=hashlib.sha256()
    values=asdict(config)
    for key in ('enabled','calibration_file','queue_max_age_seconds','max_queue_size'):
        values.pop(key,None)
    digest.update(json.dumps(values,sort_keys=True).encode())
    for path in (config.path(config.model_manifest),config.path(config.formats_file)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def isotonic_fit(scores,correct):
    """Pool-adjacent-violators on grouped equal scores; no sklearn dependency."""
    if len(scores)!=len(correct) or len(scores)<2: raise ValueError('At least two labeled observations required')
    groups={}
    for x,y in zip(scores,correct):
        if not np.isfinite(x) or not 0<=x<=1 or y not in (0,1,False,True): raise ValueError('Invalid calibration evidence')
        group=groups.setdefault(float(x),[0.,0]);group[0]+=int(y);group[1]+=1
    blocks=[]
    for x,(total,n) in sorted(groups.items()):
        blocks.append([x,x,total,n])
        while len(blocks)>1 and blocks[-2][2]/blocks[-2][3]>blocks[-1][2]/blocks[-1][3]:
            last=blocks.pop();first=blocks.pop()
            blocks.append([first[0],last[1],first[2]+last[2],first[3]+last[3]])
    return {'x':[b[1] for b in blocks],'y':[b[2]/b[3] for b in blocks]}


class ConfidenceCalibrator:
    def __init__(self,config):
        self.artifact=None
        if not config.calibration_file: return
        data=json.loads(config.path(config.calibration_file).read_text())
        if not data.get('release_validated') or data.get('fingerprint')!=fingerprint(config): return
        if data.get('held_out_samples',0)<200 or not data.get('validation_report'): return
        x,y=data['x'],data['y']
        if not x or len(x)!=len(y) or any(not 0<=v<=1 for v in x+y): raise ValueError('Invalid calibration table')
        if x!=sorted(x) or y!=sorted(y): raise ValueError('Calibration must be monotonic')
        self.artifact=data

    def predict(self,score):
        if self.artifact is None: return None
        x,y=self.artifact['x'],self.artifact['y']
        # No extrapolation beyond held-out support.
        if score<x[0] or score>x[-1]: return None
        return float(y[min(int(np.searchsorted(x,score,side='left')),len(y)-1)])
