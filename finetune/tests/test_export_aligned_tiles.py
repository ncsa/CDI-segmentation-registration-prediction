import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import tifffile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from export_aligned_tiles import export,inspect_manifests,write_pair


class ExportTest(unittest.TestCase):
    def test_tiff_preserves_numerical_dtypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for dtype in [np.uint16,np.int16,np.float32,np.float64]:
                q=np.arange(64).reshape(8,8).astype(dtype)
                if np.issubdtype(dtype,np.floating):q=q/7-3.5
                he=np.zeros((8,8,3),np.uint8)
                qp=root/(np.dtype(dtype).name+'.tif');hp=root/(np.dtype(dtype).name+'_he.tif')
                write_pair(q,he,qp,hp)
                loaded=tifffile.imread(qp)
                self.assertEqual(loaded.dtype,q.dtype)
                np.testing.assert_array_equal(loaded,q)

    def test_storage_resume_and_split_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'manifests';source.mkdir()
            for i,split in enumerate(['train','validation','test']):
                row=dict(tile_id=f'p{i}_x0_y0',sample_id=f's{i}',pair_id=f'p{i}',split=split,qpi_file='/unused/q.tif',
                    he_file='/unused/h.tif',qpi_transform='identity',x=0,y=0,tile_size=8,
                    HE_to_oriented_QPI=json.dumps([[1,0,0],[0,1,0],[0,0,1]]),alignment_json='/unused/result.json')
                with (source/f'{split}.tsv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(row),delimiter='\t');writer.writeheader();writer.writerow(row)
            q=np.arange(64,dtype=np.float64).reshape(8,8)/7-3.5
            h=np.arange(192,dtype=np.uint8).reshape(8,8,3)
            class Reader:
                calls=0
                def __enter__(self):return self
                def __exit__(self,*exc):pass
                def read(self,row):Reader.calls+=1;return q,h
            args=SimpleNamespace(manifest_dir=source,output_dir=root/'out',resume=False,log_every=500)
            export(args,Reader)
            self.assertEqual(Reader.calls,3)
            for split in ['train','validation','test']:
                with (args.output_dir/f'{split}.tsv').open() as f:row=next(csv.DictReader(f,delimiter='\t'))
                saved=tifffile.imread(args.output_dir/row['qpi_path'])
                np.testing.assert_array_equal(saved,q);self.assertEqual(saved.dtype,q.dtype)
                np.testing.assert_array_equal(tifffile.imread(args.output_dir/row['he_path']),h)
            with tifffile.TiffFile(args.output_dir/row['he_path']) as tif:
                self.assertEqual(tif.pages[0].photometric,tifffile.PHOTOMETRIC.RGB)
            self.assertTrue((args.output_dir/'COMPLETE.json').is_file())
            self.assertFalse((args.output_dir/'INCOMPLETE').exists())
            args.resume=True;export(args,Reader);self.assertEqual(Reader.calls,3)
            self.assertEqual(json.loads((args.output_dir/'COMPLETE.json').read_text())['reused_this_run'],3)
            # An incomplete pair is regenerated, not silently skipped.
            next((args.output_dir/'he').rglob('*.tif')).unlink()
            export(args,Reader);self.assertEqual(Reader.calls,4)
            path=source/'test.tsv';path.write_text(path.read_text().replace('s2','s0'))
            with self.assertRaisesRegex(ValueError,'leaks'):inspect_manifests(source)


if __name__=='__main__':unittest.main()
