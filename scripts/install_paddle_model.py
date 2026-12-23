"""Provision a locally downloaded official Paddle recognition archive, with integrity pin."""
import argparse,json,sys,tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from anpr.config import ROOT
from anpr.recognition.model_manager import sha256
SOURCE='https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/en_PP-OCRv5_mobile_rec_infer.tar'

def install(archive,expected):
    if sha256(archive)!=expected: raise ValueError('Archive checksum mismatch')
    dest=ROOT/'models/paddle';dest.mkdir(exist_ok=True)
    allowed={'inference.json','inference.pdiparams','inference.yml'}
    with tarfile.open(archive) as tar:
        files=[m for m in tar.getmembers() if m.isfile()]
        if {Path(m.name).name for m in files}!=allowed or len(files)!=3:
            raise ValueError('Unexpected model archive contents')
        for m in files:
            if m.size>32*1024*1024: raise ValueError('Model member too large')
            (dest/Path(m.name).name).write_bytes(tar.extractfile(m).read())
    import yaml
    config=yaml.safe_load((dest/'inference.yml').read_text())
    p=ROOT/'models/manifest.json';manifest=json.loads(p.read_text())
    manifest['models']['paddle']={'name':'en_PP-OCRv5_mobile_rec','version':'PP-OCRv5/paddle3.0.0',
        'source':SOURCE,'archive_sha256':expected,'license':'Apache-2.0 (PaddleOCR repository)',
        'integrity_provenance':'Explicit setup from official HTTPS source; local checksum pin, not upstream signature',
        'directory':'models/paddle','input_dimensions':[None,3,48,320],
        'supported_characters':config.get('PostProcess',{}).get('character_dict',[]),
        'output_format':'CTC decoded text and recognition score','provider':'Paddle CPU',
        'files':[{'path':str(p.relative_to(ROOT)),'sha256':sha256(p)} for p in sorted(dest.iterdir()) if p.is_file()]}
    p.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('Installed Paddle model; perform offline smoke test before enabling fallback')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True)
    a=p.parse_args();install(a.archive,a.sha256)
