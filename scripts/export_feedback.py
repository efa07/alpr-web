import argparse,csv,json
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--captures',type=Path,default=Path('captures'))
    p.add_argument('--output',type=Path,default=Path('dataset/corrections.csv'));a=p.parse_args()
    latest={}
    for file in sorted((a.captures/'feedback').glob('*.json')):
        row=json.loads(file.read_text())
        if row.get('verified') and (a.captures/row['image_file']).is_file(): latest[row['capture_id']]=row
    rows=[dict(image=str((a.captures/r['image_file']).resolve()),text=r['corrected_text'],verified='true',
               event_id=r['event_id'],vehicle_id='',camera_id=r['camera_id'],category=r['error_category'],
               date=r.get('capture_time') or '',registration_number='',region_code='',category_code='') for r in latest.values()]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['image','text','verified','event_id','vehicle_id','camera_id','category'])
        writer.writeheader();writer.writerows(rows)
    print(f'Exported {len(rows)} operator-verified corrections; expired images excluded')
