import argparse,json,sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from anpr.config import load_config
from anpr.recognition.pipeline import RecognitionPipeline

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--mode',choices=['fast','balanced','accuracy'],default='balanced')
    p.add_argument('--amharic',action='store_true');a=p.parse_args()
    cv2.setNumThreads(1)
    pipeline=RecognitionPipeline(replace(load_config(),mode=a.mode,amharic_enabled=a.amharic))
    paths=[a.input] if a.input.is_file() else sorted(p for p in a.input.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    for path in paths:
        print(json.dumps({'image':str(path),'recognition':pipeline.recognize(cv2.imread(str(path))).to_dict()},ensure_ascii=False))
