"""Offline modest degradations of verified training images; retain event/split identities."""
import argparse,csv
from pathlib import Path
import cv2
import numpy as np


def augment(image,kind,rng):
    if kind=='motion':
        kernel=np.zeros((5,5),np.float32);kernel[2,:]=.2
        return cv2.filter2D(image,-1,kernel)
    if kind=='defocus': return cv2.GaussianBlur(image,(5,5),1.2)
    if kind=='jpeg': return cv2.imdecode(cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,45])[1],cv2.IMREAD_COLOR)
    if kind=='low_resolution':
        h,w=image.shape[:2]
        return cv2.resize(cv2.resize(image,(max(8,w//2),max(8,h//2)),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_CUBIC)
    if kind=='noise': return np.clip(image.astype(float)+rng.normal(0,6,image.shape),0,255).astype(np.uint8)
    if kind=='night': return np.clip(image.astype(float)*.4,0,255).astype(np.uint8)
    if kind=='exposure': return np.clip(image.astype(float)*1.2+15,0,255).astype(np.uint8)
    if kind=='rotation':
        h,w=image.shape[:2];m=cv2.getRotationMatrix2D((w/2,h/2),float(rng.uniform(-3,3)),.95)
        return cv2.warpAffine(image,m,(w,h),borderMode=cv2.BORDER_REPLICATE)
    if kind=='shadow':
        h,w=image.shape[:2];gradient=np.linspace(.5,1,w)[None,:,None]
        return np.clip(image*gradient,0,255).astype(np.uint8)
    raise ValueError(kind)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('train_csv',type=Path);p.add_argument('--output',type=Path,default=Path('dataset/augmented'))
    a=p.parse_args();rows=list(csv.DictReader(a.train_csv.open()));a.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42);results=[]
    for row in rows:
        if row.get('verified')!='true' or row.get('split')!='train': raise ValueError('Only verified training split may be augmented')
        image=cv2.imread(row['image'])
        if image is None: raise ValueError('Unreadable training image')
        for kind in ('motion','defocus','jpeg','low_resolution','noise','night','exposure','rotation','shadow'):
            dest=a.output/(Path(row['image']).stem+'-'+kind+'.png')
            if not cv2.imwrite(str(dest),augment(image,kind,rng)): raise OSError('Augmentation write failed')
            results.append({**row,'image':str(dest.resolve())})
    with (a.output/'train.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(results)
    print(f'Wrote {len(results)} degradations; inspect legibility before training')
