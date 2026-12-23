"""Create an OCR vocabulary from verified labels, without pretending ONNX weights are trainable."""
import argparse,csv,json
from pathlib import Path
import yaml

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('labels',type=Path);p.add_argument('--output',type=Path,default=Path('training/plate_config.yaml'))
    a=p.parse_args();rows=list(csv.DictReader(a.labels.open()))
    text=[r['text'] for r in rows if r.get('verified')=='true' and r.get('text')]
    if not text: raise ValueError('Verified transcriptions required')
    alphabet=''.join(sorted(set(''.join(text))))
    if '_' in alphabet: raise ValueError('Choose a padding character absent from labels')
    config={'max_plate_slots':max(map(len,text)),'alphabet':alphabet+'_','pad_char':'_',
            'img_height':64,'img_width':128,'keep_aspect_ratio':True,'interpolation':'cubic','image_color_mode':'rgb'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
    print('Generated vocabulary; changed alphabet or slots requires compatible training heads, not direct ONNX relabeling')
