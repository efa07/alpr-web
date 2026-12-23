"""Explicit opt-in wrapper around inspected FastPlateOCR 1.1.0 training CLI."""
import argparse,csv,os,shlex,subprocess,sys
from pathlib import Path
import yaml


def command(args):
    for file in (args.train,args.validation,args.model_config,args.plate_config,args.weights):
        if not file.is_file(): raise ValueError(f'Missing training input: {file}')
    cfg=yaml.safe_load(args.plate_config.read_text())
    for path in (args.train,args.validation):
        with path.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        if not rows: raise ValueError(f'Empty dataset: {path}')
        for row in rows:
            text=row['plate_text']
            if len(text)>cfg['max_plate_slots'] or any(c not in cfg['alphabet'] for c in text):
                raise ValueError('Label outside configured vocabulary/length; architecture and weights must match')
    return [sys.executable,'-c','from fast_plate_ocr.cli.cli import main_cli; main_cli()','train','--model-config-file',str(args.model_config),'--plate-config-file',str(args.plate_config),
        '--annotations',str(args.train),'--val-annotations',str(args.validation),'--weights-path',str(args.weights),
        '--batch-size','16','--workers','1','--max-queue-size','2','--epochs',str(args.epochs),
        '--validate-dataset','error','--seed','42','--output-dir',str(args.output)]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--model-config',type=Path,required=True);p.add_argument('--plate-config',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--output',type=Path,default=Path('training-output'));p.add_argument('--execute',action='store_true')
    a=p.parse_args();cmd=command(a);print(shlex.join(cmd))
    if a.execute: subprocess.run(cmd,check=True,env={**os.environ,'KERAS_BACKEND':os.getenv('KERAS_BACKEND','tensorflow')})
