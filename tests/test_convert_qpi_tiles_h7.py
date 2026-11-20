import argparse
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('h7_tiles', ROOT/'scripts/convert_qpi_tiles_h7.py')
h7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h7)


class H7TilesTests(unittest.TestCase):
    def fixture(self, root, with_paths=True):
        base = np.arange(256, dtype=np.uint16).reshape(16,16)+1000
        for split in h7.SPLITS:
            suffix = '.tiff' if split == 'test' else '.tif'
            pair = f'pair_{split}'
            relative = Path('qpi')/split/pair/('tile'+suffix)
            path = root/relative
            path.parent.mkdir(parents=True)
            a = base.copy()
            if split != 'train':
                a[0,0] = 60000
            tifffile.imwrite(path, a)
            fields = ['pair_id','tile_id','split','sample_id','tile_size']
            row = dict(pair_id=pair,tile_id='tile',split=split,sample_id=split,tile_size='16')
            if with_paths:
                fields += ['qpi_path']
                row['qpi_path'] = relative.as_posix()
            with (root/f'{split}.tsv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t')
                writer.writeheader(); writer.writerow(row)
        (root/'COMPLETE.json').write_text('{}')
        return base

    def args(self, root, **changes):
        values=dict(paired_dir=root,asinh_scale=.1,low_percentile=1.,high_percentile=99.,
                    sample_budget=1024,bit_depth=8,invert=False,resume=False,log_every=500)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_mirrors_tiffs_fits_only_training_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            base=self.fixture(root)
            before={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            h7.convert(self.args(root))
            out=root/'contrast'
            self.assertFalse((out/'INCOMPLETE').exists())
            self.assertTrue((out/'COMPLETE.json').exists())
            config=json.loads((out/'export_config.json').read_text())
            expected=np.percentile(base,[1,50,99])
            fit=config['training_fit']
            np.testing.assert_allclose([fit['low'],fit['median'],fit['high']],expected)
            train=tifffile.imread(out/'train/pair_train/tile.tif')
            self.assertEqual(train.dtype,np.uint8)
            self.assertEqual(train.shape,(16,16,3))
            np.testing.assert_array_equal(train[...,0],train[...,1])
            for split in ['validation','test']:
                suffix='.tiff' if split=='test' else '.tif'
                a=tifffile.imread(out/split/f'pair_{split}'/('tile'+suffix))
                np.testing.assert_array_equal(a[1:],train[1:])
                np.testing.assert_array_equal(a[0,0],[255,255,255])
                with (out/f'{split}.tsv').open() as f:
                    row=next(csv.DictReader(f,delimiter='\t'))
                    self.assertTrue((root/row['contrast_path']).is_file())
            self.assertFalse(list(out.rglob('*.png'))+list(out.rglob('*.jpg')))
            for relative,data in before.items(): self.assertEqual((root/relative).read_bytes(),data)

    def test_uint16_inversion_fallback_paths_and_resume_repair(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            base=self.fixture(root,with_paths=False)
            args=self.args(root,bit_depth=16,invert=True)
            h7.convert(args)
            out=root/'contrast'
            config=json.loads((out/'export_config.json').read_text())
            fit=config['training_fit']
            expected=h7.encode(base,fit,.1,16,True)
            target=out/'train/pair_train/tile.tif'
            np.testing.assert_array_equal(tifffile.imread(target),expected)
            self.assertEqual(expected.dtype,np.uint16)
            target.write_bytes(b'corrupt')
            args.resume=True
            h7.convert(args)
            np.testing.assert_array_equal(tifffile.imread(target),expected)
            stats=json.loads((out/'COMPLETE.json').read_text())['statistics']
            self.assertEqual(stats['train']['written'],1)
            self.assertEqual(stats['test']['reused'],1)
            args.asinh_scale=.2
            with self.assertRaisesRegex(ValueError,'Resume configuration'):
                h7.convert(args)

    def test_rejects_incomplete_export_and_unlisted_tiff(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            base=self.fixture(root)
            (root/'INCOMPLETE').write_text('pending')
            with self.assertRaisesRegex(ValueError,'incomplete'): h7.convert(self.args(root))
            (root/'INCOMPLETE').unlink()
            tifffile.imwrite(root/'qpi/train/pair_train/unlisted.tif',base)
            with self.assertRaisesRegex(ValueError,'disagree'): h7.convert(self.args(root))
            self.assertFalse((root/'contrast').exists())

    def test_asinh_formula_and_monotonicity(self):
        fit=dict(low=10.,median=50.,high=110.)
        a=np.array([[0.,10.,30.,50.,90.,110.,200.]])
        t=np.arcsinh((a-50)/10)
        lower,upper=np.arcsinh(-4),np.arcsinh(6)
        expected=np.rint(np.clip((t-lower)/(upper-lower),0,1)*255).astype(np.uint8)
        actual=h7.encode(a,fit,.1,8,False)
        np.testing.assert_array_equal(actual[...,0],expected)
        self.assertTrue(np.all(np.diff(actual[0,:,0].astype(int))>=0))


if __name__=='__main__': unittest.main()
