"""Fit a candidate calibration artifact; never approve it for deployment automatically."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from anpr.config import load_config
from anpr.recognition.calibration import isotonic_fit,fingerprint

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('--output',type=Path,default=Path('reports/calibration-candidate.json'))
    a=p.parse_args();rows=list(csv.DictReader(a.evidence.open()))
    if any(r.get('split')!='calibration' or r.get('verified')!='true' for r in rows):
        raise ValueError('Use independently held-out, verified calibration rows')
    if len({r['event_id'] for r in rows})!=len(rows): raise ValueError('Use one observation per independent event')
    data=isotonic_fit([float(r['ranking_score']) for r in rows],[int(r['exact_complete']) for r in rows])
    data.update(fingerprint=fingerprint(load_config()),held_out_samples=len(rows),release_validated=False,validation_report=None,
                instructions='Evaluate false acceptance on a separate test split, attach report, and approve release before activation.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(data,indent=2))
