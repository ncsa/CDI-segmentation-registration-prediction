"""Coordinate, pairing and output tests independent of OpenCV installation.

Loads actual processing functions with NumPy/Pillow; OpenCV overlay addition is
emulated solely for JPEG layout tests. These do not claim SIFT runtime coverage.
"""
import ast
import csv
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
TREE = ast.parse((ROOT/'scripts/process_corrected_pair.py').read_text())
NS = dict(np=np, Image=Image, ImageDraw=ImageDraw,
          cv2=SimpleNamespace(addWeighted=lambda a, wa, b, wb, c: np.rint(a*wa+b*wb+c).astype('uint8')))
exec(compile(ast.Module(body=[n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))],
                        type_ignores=[]), 'processing', 'exec'), NS)


class CorrectedPairsTests(unittest.TestCase):
    def test_orientations_and_coordinate_matrices(self):
        image = np.arange(5*7).reshape(5, 7)
        expected = {'identity': image, 'transpose': image.T,
                    'rotate_cw90': np.rot90(image, -1), 'flip_lr': image[:, ::-1]}
        for name, target in expected.items():
            actual, matrix = NS['orient'](image, name)
            np.testing.assert_array_equal(actual, target)
            for y in range(5):
                for x in range(7):
                    ox, oy, _ = (matrix @ [x, y, 1]).astype(int)
                    self.assertEqual(actual[oy, ox], image[y, x])

    def test_source_center_preserves_native_pixels_and_padding(self):
        for axes in ['YX', 'CYX', 'YXS']:
            scalar = np.arange(5*7, dtype='uint16').reshape(5, 7)
            raw = {'YX': scalar, 'CYX': scalar[None], 'YXS': scalar[:, :, None]}[axes]
            source = NS['Source']('fixture')
            source.axes, source.shape = axes, raw.shape
            source.dim = dict(zip(axes, raw.shape))
            source.height, source.width, source.channels, source.dtype = 5, 7, 1, raw.dtype
            source.array = raw
            crop, origin = source.center(3, channel=0)
            np.testing.assert_array_equal(crop[:, :, 0], scalar[1:4, 2:5])
            self.assertEqual(origin, [2, 1])
            padded, origin = source.center(9, channel=0)
            self.assertEqual(padded.shape, (9, 9, 1))
            np.testing.assert_array_equal(padded[2:7, 1:8, 0], scalar)
            self.assertEqual(origin, [-1, -2])

    def test_all_pairings_and_operations(self):
        with (ROOT/'manifest/pair_transformations.tsv').open() as handle:
            rows = list(csv.DictReader(handle, delimiter='\t'))
        self.assertEqual(len(rows), 19)
        self.assertEqual(len({r['pair_id'] for r in rows}), 19)
        with (ROOT/'manifest/samples.tsv').open() as handle:
            original = list(csv.DictReader(handle, delimiter='\t'))
        original = {(r['sample_id'], r['roi_id']): r for r in original}
        for row in rows:
            sample, roi = row['sample_id'], row['qpi_roi']
            target = roi
            if sample in ('AA21249-1', 'AA21254-1'):
                target = {'ROI1': 'ROI2', 'ROI2': 'ROI1'}[roi]
            if sample == 'AA21251-1':
                target = {'ROI1': 'ROI1', 'ROI2': 'ROI3', 'ROI3': 'ROI2'}[roi]
            self.assertEqual(row['he_roi'], target)
            self.assertTrue(original[(sample, target)]['he_path'].endswith('/'+row['he_file']))
            self.assertTrue(original[(sample, roi)]['qpi_path'].endswith('/'+row['qpi_file']))
            expected = 'identity'
            if sample in ('AA21219-1', 'AA21251-1', 'AA21254-1'):
                expected = 'transpose'
            if sample == 'AA21249-1':
                expected = 'flip_lr'
            if sample == 'AA21226-1' and roi in ('ROI1', 'ROI6'):
                expected = 'rotate_cw90'
            self.assertEqual(row['transform'], expected)

    def test_original_coordinate_composition(self):
        for operation in ['identity', 'transpose', 'rotate_cw90', 'flip_lr']:
            _, orient = NS['orient'](np.zeros((11, 13)), operation)
            qc = NS['crop_matrix']([20, 30])
            hc = NS['crop_matrix']([40, 50])
            fitted = np.array([[1., 0, 3], [0, 1., -2], [0, 0, 1.]])
            original = np.linalg.inv(orient @ qc) @ fitted @ hc
            point = [43, 55, 1]
            np.testing.assert_allclose(orient @ qc @ original @ point, fitted @ hc @ point)
            original_whole = np.linalg.inv(orient) @ fitted
            np.testing.assert_allclose(orient @ original_whole @ point, fitted @ point)

    def test_linear_conversion_and_native_jpeg_layout(self):
        raw = np.array([[100, 200], [300, 400]], dtype='uint16')
        out, bounds = NS['qpi_uint8'](raw)
        np.testing.assert_array_equal(out, [[0, 85], [170, 255]])
        self.assertEqual(bounds, [100, 400])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            q = np.arange(64, dtype='uint8').reshape(8, 8)
            he = np.repeat(q[:, :, None], 3, axis=2)
            NS['save_two'](q, he, root/'two.jpg')
            NS['save_four'](q, he, root/'four.jpg', 'Native')
            with Image.open(root/'two.jpg') as im:
                self.assertEqual(im.size, (16, 8))
            with Image.open(root/'four.jpg') as im:
                self.assertEqual(im.size, (16, 96))
            # Intentional reruns overwrite rather than refusing to save.
            NS['save_two'](q, he, root/'two.jpg')

    def test_no_resizing_or_extra_filtering(self):
        calls = {n.func.attr for n in ast.walk(TREE)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertTrue(calls.isdisjoint({'resize', 'GaussianBlur', 'createCLAHE', 'filter2D', 'percentile'}))
        bash = (ROOT/'scripts/run_corrected_pairs.sh').read_text()
        self.assertEqual(bash.count('CROP_SIZE='), 1)
        self.assertNotIn('conda activate', '\n'.join(line for line in bash.splitlines() if not line.startswith('#')))


if __name__ == '__main__':
    unittest.main()
