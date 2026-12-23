"""Export in the separate training environment using the upstream verified CLI."""
import argparse,subprocess,sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('--plate-config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not a.model.is_file() or not a.plate_config.is_file(): raise ValueError('Model and plate config required')
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/(a.model.stem+'.onnx')).exists(): raise ValueError('Refusing to overwrite an existing export')
    subprocess.run([sys.executable,'-c','from fast_plate_ocr.cli.cli import main_cli; main_cli()','export','--model',str(a.model),
        '--plate-config-file',str(a.plate_config),'--format','onnx','--save-dir',str(a.output),
        '--onnx-input-dtype','uint8','--onnx-data-format','channels_last','--no-skip-validation'],check=True)
