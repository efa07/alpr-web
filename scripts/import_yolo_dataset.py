"""Inspect/import this archive's actual character boxes without inventing transcriptions."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import yaml


def import_dataset(archive,output):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; classes=Counter(); split_groups=defaultdict(set); hashes=defaultdict(set)
    with ZipFile(archive) as z:
        config=yaml.safe_load(z.read('data.yaml'))
        names=config['names']; members=set(z.namelist())
        for name in sorted(members):
            if not name.endswith('.jpg'): continue
            parts=Path(name).parts
            if len(parts)!=3 or parts[1]!='images' or parts[0] not in ('train','valid','test'):
                continue
            split,_,filename=parts
            label=f'{split}/labels/{Path(filename).stem}.txt'
            if label not in members: raise ValueError(f'Missing labels: {name}')
            boxes=[]
            for line in z.read(label).decode().splitlines():
                fields=line.split()
                if len(fields)!=5: raise ValueError(f'Expected YOLO class cx cy w h: {label}')
                idx=int(fields[0]); coords=list(map(float,fields[1:]))
                if idx<0 or idx>=len(names) or not all(0<=v<=1 for v in coords) or min(coords[2:])<=0:
                    raise ValueError(f'Invalid annotation in {label}')
                classes[names[idx]]+=1
                boxes.append({'class':names[idx],'cx':coords[0],'cy':coords[1],'w':coords[2],'h':coords[3]})
            content=z.read(name)
            digest=hashlib.sha256(content).hexdigest()
            group=filename.split('.rf.')[0]
            split_groups[group].add(split); hashes[digest].add(split)
            dest=output/'images'/filename; dest.parent.mkdir(exist_ok=True)
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
                raise ValueError('Conflicting image filename')
            dest.write_bytes(content)
            # Reading order and registration boundaries need review, especially vertical plates.
            latin=sorted((b for b in boxes if len(b['class'])==1 and b['class'].isalnum()),key=lambda b:b['cx'])
            proposal=''.join(b['class'] for b in latin)
            rows.append(dict(image=str(dest.resolve()),text='',registration_number='',region_code='',category_code='',
                ethiopic_text='',layout='',camera_id='',date='',event_id=group,vehicle_id='',
                verified='false',split=split,category='unclassified',proposal=proposal,
                annotation_boxes=json.dumps(boxes,ensure_ascii=False),image_sha256=digest))
    with (output/'review.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['image','text','verified'])
        writer.writeheader(); writer.writerows(rows)
    report={'images':len(rows),'classes':dict(classes),'source':config.get('roboflow',{}),
        'original_split_counts':dict(Counter(r['split'] for r in rows)),
        'filename_groups_crossing_splits':{k:sorted(v) for k,v in split_groups.items() if len(v)>1},
        'identical_image_hashes_crossing_splits':{k:sorted(v) for k,v in hashes.items() if len(v)>1},
        'verified_ocr_transcriptions':0,
        'notes':'Character-box labels retained. Proposal is unverified x-order, NOT OCR ground truth. Review rotations, region/category boundaries and mixed script.'}
    (output/'statistics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if 'crossing' not in k},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('archive',type=Path); p.add_argument('--output',type=Path,default=Path('dataset'))
    args=p.parse_args(); import_dataset(args.archive,args.output)
