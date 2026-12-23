import csv,json,tempfile,unittest
from pathlib import Path
import cv2
from scripts.prepare_dataset import prepare
from scripts.augment_dataset import augment
from tests.test_recognition import plate
import numpy as np

class DatasetTests(unittest.TestCase):
    def test_shared_vehicle_and_event_never_cross_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[]
            for i in range(4):
                im=plate();im[0,0]=i
                path=root/f'{i}.png';cv2.imwrite(str(path),im)
                rows.append(dict(image=str(path),text='A123',verified='true',event_id='e'+str(i//2),vehicle_id='v'))
            source=root/'input.csv'
            with source.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            prepare(source,root/'out')
            stats=json.loads((root/'out/statistics.json').read_text())
            self.assertEqual(stats['groups'],1);self.assertEqual(len(stats['splits']),1)
    def test_unverified_labels_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'labels.csv';p.write_text('image,text,verified,event_id\nmissing.jpg,A123,false,e\n')
            with self.assertRaises(ValueError): prepare(p,Path(tmp)/'out')
    def test_augmentations_preserve_shape(self):
        rng=np.random.default_rng(42)
        for kind in ('motion','defocus','jpeg','low_resolution','noise','night','exposure','rotation','shadow'):
            im=augment(plate(),kind,rng)
            self.assertEqual(im.shape,plate().shape);self.assertEqual(im.dtype,np.uint8)
