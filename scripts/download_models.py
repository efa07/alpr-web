"""Explicit setup-only download using reviewed HTTPS sources and pinned SHA256."""
import argparse
import json
import sys
import urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from anpr.config import ROOT
from anpr.recognition.model_manager import sha256


def download(manifest):
    for entry in json.loads(manifest.read_text())['models'].values():
        if all((ROOT/f['path']).is_file() and sha256(ROOT/f['path'])==f['sha256'] for f in entry['files']):
            continue
        if entry.get('distribution') == 'local-training':
            print(f"Skipping locally trained model: {entry['name']}. Restore it from the training output.")
            continue
        if entry.get('name') == 'en_PP-OCRv5_mobile_rec':
            import tempfile
            from scripts.install_paddle_model import install
            with tempfile.TemporaryDirectory() as directory:
                archive=Path(directory)/'paddle.tar'
                with urllib.request.urlopen(entry['source'],timeout=60) as source, archive.open('wb') as out:
                    total=0
                    while block:=source.read(1024*1024):
                        total+=len(block)
                        if total>32*1024*1024: raise ValueError('Paddle archive too large')
                        out.write(block)
                install(archive,entry['archive_sha256'])
            continue
        for item in entry['files']:
            dest=(ROOT/item['path']).resolve()
            if not dest.is_relative_to(ROOT/'models'): raise ValueError('Destination must be inside models/')
            if dest.exists() and sha256(dest)==item['sha256']: continue
            url=item.get('source','')
            if not url.startswith('https://'): raise ValueError('HTTPS source required')
            if len(item['sha256'])!=64: raise ValueError('Reviewed SHA256 required')
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(dest.suffix+'.download')
            try:
                with urllib.request.urlopen(url,timeout=60) as source,temp.open('wb') as output:
                    count=0
                    while block:=source.read(1024*1024):
                        count+=len(block)
                        if count>256*1024*1024: raise ValueError('Model download exceeds 256MB')
                        output.write(block)
                if sha256(temp)!=item['sha256']: raise ValueError(f'Checksum mismatch: {dest.name}')
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,default=ROOT/'models/manifest.json')
    download(p.parse_args().manifest)
