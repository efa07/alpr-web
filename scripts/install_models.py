"""Explicitly provision trusted local cache files; runtime never downloads models."""
import argparse
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from anpr.config import ROOT
from anpr.recognition.model_manager import sha256


def provision(cache):
    from fast_plate_ocr.inference.hub import AVAILABLE_ONNX_MODELS
    models={}
    target=ROOT/'models'; target.mkdir(exist_ok=True)
    manifest=target/'manifest.json'
    if manifest.exists(): models=json.loads(manifest.read_text())['models']
    for key,name in [('fastplate','cct-s-v2-global-model'),('legacy','cct-xs-v2-global-model')]:
        urls=AVAILABLE_ONNX_MODELS[name]
        paths=[]
        for url in urls:
            source=cache/name/url.rsplit('/',1)[1]
            if not source.is_file(): raise FileNotFoundError(f'Missing {source}; use download_models.py with a trusted manifest')
            dest=target/name/source.name; dest.parent.mkdir(exist_ok=True)
            if not dest.exists(): shutil.copyfile(source,dest)
            if sha256(dest)!=sha256(source): raise ValueError('Existing model differs from cache; refusing replacement')
            paths.append(str(dest.relative_to(ROOT)))
        import yaml
        config=yaml.safe_load((ROOT/paths[1]).read_text())
        models[key]={'name':name,'version':'v2','source':list(urls),'license':'MIT (upstream repository; verify weight provenance)',
            'integrity_provenance':'SHA256 pinned from pre-existing local cache; not an upstream signed checksum',
            'model':paths[0],'config':paths[1],'provider':'CPUExecutionProvider',
            'supported_characters':config['alphabet'],'max_length':config['max_plate_slots'],
            'input_dimensions':[None,config['img_height'],config['img_width'],3],
            'output_format':'per-slot character probabilities plus non-Ethiopian region head',
            'files':[{'path':p,'sha256':sha256(ROOT/p),'source':u} for p,u in zip(paths,urls)]}
    manifest.write_text(json.dumps({'models':models},indent=2)+'\n')
    print('Provisioned local FastPlateOCR files; run scripts/verify_models.py')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path.home()/'.cache/fast-plate-ocr')
    provision(parser.parse_args().cache)
