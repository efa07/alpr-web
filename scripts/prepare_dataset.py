"""Validate verified OCR labels and create deterministic, group-isolated CSV splits."""
import argparse,csv,hashlib,json,os
from pathlib import Path
from collections import Counter
import cv2


def prepare(source,output):
    with source.open(newline='') as stream:
        all_rows=list(csv.DictReader(stream))
    rows=[r for r in all_rows if r.get('verified','').lower()=='true']
    if not rows: raise ValueError('No verified labels. Review text and set verified=true only after operator verification.')
    # Union across event, vehicle, original augmentation source and byte-identical images.
    parents={}
    def find(x):
        parents.setdefault(x,x)
        if parents[x]!=x: parents[x]=find(parents[x])
        return parents[x]
    def union(a,b): parents[find(a)]=find(b)
    seen_images=set()
    for row in rows:
        image=Path(row['image']).resolve()
        if image in seen_images: raise ValueError(f'Duplicate image row: {image.name}')
        seen_images.add(image)
        decoded=cv2.imread(str(image))
        if decoded is None: raise ValueError(f'Unreadable image: {image}')
        if not row.get('text','').strip(): raise ValueError('Verified rows require a complete transcription')
        if not row.get('event_id'): raise ValueError('Verified rows require event_id to prevent frame leakage')
        row['image']=str(image)
        digest=hashlib.sha256(image.read_bytes()).hexdigest()
        keys=['image:'+digest,'event:'+row['event_id']]
        if row.get('vehicle_id'): keys.append('vehicle:'+row['vehicle_id'])
        original=image.stem.split('.rf.')[0]
        keys.append('source:'+original)
        for key in keys: union(keys[0],key)
        row['_key']=keys[0]
    clusters={}
    for row in rows: clusters.setdefault(find(row['_key']),[]).append(row)
    # Stable split by sorted group membership, including all augmentations.
    for items in clusters.values():
        identity='|'.join(sorted(r['image'] for r in items))
        value=int(hashlib.sha256(identity.encode()).hexdigest()[:8],16)%100
        split='train' if value<70 else 'validation' if value<85 else 'test'
        for row in items: row['split']=split;row.pop('_key')
    output.mkdir(parents=True,exist_ok=True)
    for split in ('train','validation','test'):
        members=[r for r in rows if r['split']==split]
        with (output/(split+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(members)
        # FastPlateOCR's actual CSV schema is image_path,plate_text.
        with (output/(split+'-fastplate.csv')).open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['image_path','plate_text'])
            writer.writerows((os.path.relpath(r['image'],output.resolve()),r['text']) for r in members)
    stats={'verified_images':len(rows),'excluded_unverified':len(all_rows)-len(rows),'groups':len(clusters),
           'splits':dict(Counter(r['split'] for r in rows)),
           'vocabulary':''.join(sorted(set(''.join(r['text'] for r in rows)))),
           'max_length':max(len(r['text']) for r in rows),
           'cameras':dict(Counter(r.get('camera_id','unknown') for r in rows)),
           'warning':'Filename grouping cannot discover unrecorded same-vehicle captures. Supply event_id and vehicle_id.'}
    (output/'statistics.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    print(json.dumps(stats,indent=2,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('labels',type=Path);p.add_argument('--output',type=Path,default=Path('dataset/annotations'))
    args=p.parse_args();prepare(args.labels,args.output)
