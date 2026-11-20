import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import tifffile
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from export_aligned_tiles import export
from prepare_model_tile_layouts import prepare, encode_qpi, link_or_copy
from model_tile_paths import spaghetti_paths


class ModelLayoutsTest(unittest.TestCase):
    def test_pipeline_scaling_pairing_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifests=root/'manifests';manifests.mkdir()
            for i,split in enumerate(['train','validation','test']):
                row=dict(tile_id=f'p{i}_x0_y0',sample_id=f's{i}',pair_id=f'p{i}',split=split,
                    qpi_file='/unused/q.tif',he_file='/unused/h.tif',qpi_transform='identity',x=0,y=0,tile_size=8,
                    HE_to_oriented_QPI=json.dumps([[1,0,0],[0,1,0],[0,0,1]]),alignment_json='/unused/result.json')
                with (manifests/f'{split}.tsv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(row),delimiter='\t');writer.writeheader();writer.writerow(row)
            q=np.arange(64,dtype=np.float64).reshape(8,8)-20
            h=np.arange(192,dtype=np.uint8).reshape(8,8,3)
            class Reader:
                def __enter__(self):return self
                def __exit__(self,*exc):pass
                def read(self,row):return q+(10000 if row['split']!='train' else 0),h
            paired=root/'paired'
            export(SimpleNamespace(manifest_dir=manifests,output_dir=paired,resume=False,log_every=500),Reader)
            args=SimpleNamespace(paired_dir=paired,output_dir=root/'models',resume=False,prompt='H&E tissue',
                sample_budget=1000,low_percentile=1,high_percentile=99,log_every=500)
            prepare(args);out=args.output_dir
            limits=json.loads((out/'qpi_encoding.json').read_text())
            np.testing.assert_allclose([limits['low'],limits['high']],np.percentile(q,[1,99]))
            qpng=np.asarray(Image.open(out/'spaghetti/train/QPI/p0_x0_y0.png'))
            np.testing.assert_array_equal(qpng,encode_qpi(q,limits))
            np.testing.assert_array_equal(tifffile.imread(paired/'qpi/train/p0/p0_x0_y0.tif'),q)
            for split,i in [('train',0),('validation',1),('test',2)]:
                name=f'p{i}_x0_y0.png';turbo=out/('turbo_heldout' if split=='test' else 'turbo');prefix='train' if split=='train' else 'test'
                np.testing.assert_array_equal(np.asarray(Image.open(out/f'spaghetti/{split}/HE/{name}')),h)
                self.assertEqual((out/f'spaghetti/{split}/QPI/{name}').read_bytes(),(turbo/f'{prefix}_A/{name}').read_bytes())
                captions=json.loads((turbo/f'{prefix}_prompts.json').read_text());self.assertEqual(captions,{name:'H&E tissue'})
                paths=spaghetti_paths(out/'spaghetti',split)
                self.assertEqual(len(paths['path_1']),1);self.assertTrue(Path(paths['path_1'][0]).is_file())
            self.assertFalse((out/'turbo/test_A/p2_x0_y0.png').exists())
            args.resume=True;prepare(args)
            self.assertFalse((out/'INCOMPLETE').exists())
            args.prompt='changed'
            with self.assertRaisesRegex(ValueError,'Resume config'):prepare(args)

    def test_copy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'a.png';dest=Path(tmp)/'b.png';source.write_bytes(b'data')
            with patch('prepare_model_tile_layouts.os.link',side_effect=OSError('cross-device')):link_or_copy(source,dest)
            self.assertEqual(dest.read_bytes(),b'data')


if __name__=='__main__':unittest.main()
