import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from try_palom_size_hypotheses import resize_map, center_tile, search_windows, piece_mapping, estimate, quarter_turn_map
from unittest.mock import patch
import dask.array as da


class SizeHypothesisTests(unittest.TestCase):
    def test_rotation_coordinate_maps(self):
        image = np.arange(5*7).reshape(5, 7)
        for degrees in [0, 90, 180, 270]:
            rotated = np.rot90(image, degrees//90)
            matrix = quarter_turn_map(image.shape, degrees)
            for y in range(5):
                for x in range(7):
                    rx, ry, _ = (matrix @ [x, y, 1]).astype(int)
                    self.assertEqual(rotated[ry, rx], image[y, x])
            # Original H&E to QPI incorporates the explicit pre-rotation.
            qmap = np.array([[1., 0, -100], [0, 1., -200], [0, 0, 1.]])
            hmap = np.array([[1., 0, -500], [0, 1., -600], [0, 0, 1.]])
            working = np.array([[1., 0, 20], [0, 1., -10], [0, 0, 1.]])
            original = np.linalg.inv(qmap) @ working @ matrix @ hmap
            point = [502, 603, 1]
            np.testing.assert_allclose(qmap @ original @ point, working @ matrix @ hmap @ point)

    def test_search_window_coverage(self):
        windows = search_windows([16384, 16384], 4096, 2048)
        self.assertEqual(len(windows), 49)
        self.assertEqual(windows[0], (0, 0))
        self.assertEqual(windows[-1], (12288, 12288))
        self.assertEqual(search_windows([7000, 7200], 4096, 2048)[-1], (2904, 3104))
        with self.assertRaises(ValueError):
            search_windows([3000, 6000], 4096, 2048)

    def test_piece_mapping_both_directions(self):
        working = np.array([[1., 0, 25], [0, 1., 18], [0, 0, 1.]])
        maps = {'qpi': np.array([[1., 0, -100], [0, 1., -200], [0, 0, 1.]]),
                'he': np.array([[1., 0, -500], [0, 1., -600], [0, 0, 1.]])}
        arrays = {name: np.zeros((64, 64, 3)) for name in maps}
        for small, expected in [('qpi', [506.5, 613.5]), ('he', [156.5, 249.5])]:
            result = piece_mapping(working, maps, small, arrays)
            np.testing.assert_allclose(result['mapped_center_xy'], expected)

    def test_no_alignment_acceptance_filter(self):
        matrix = np.array([[30., 0, 2], [0, 30., 3]])
        with patch('try_palom_size_hypotheses.register.ensambled_match',
                   return_value=(matrix, np.array([True, False]))):
            result, _, inliers, _ = estimate(np.zeros((32, 32)), np.zeros((32, 32)), 1, 1, 100)
        np.testing.assert_array_equal(result[:2], matrix)
        self.assertEqual(inliers, 1)

    def test_coordinates_and_native_crop(self):
        a = np.arange(1*80*100).reshape(1, 80, 100)
        raw, matrix, origin = center_tile(da.from_array(a), 40)
        self.assertEqual(origin, [30, 20])
        np.testing.assert_array_equal(raw, a[:, 20:60, 30:70])
        np.testing.assert_array_equal(matrix @ [30, 20, 1], [0, 0, 1])
        np.testing.assert_allclose(resize_map([40, 50], [80, 150]) @ [0, 0, 1], [1, .5, 1])
        with self.assertRaises(ValueError):
            center_tile(da.from_array(a), 4096)

    def test_both_experiments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            q = np.zeros((700, 720), dtype='uint8')
            for _ in range(600):
                x, y = rng.integers(40, 660, 2)
                cv2.circle(q, (int(x), int(y)), int(rng.integers(2, 10)), int(rng.integers(50, 255)), -1)
            # Original H&E -> QPI is translation (-25, -18), despite unequal canvases.
            h = cv2.warpAffine(q, np.array([[1., 0, 25], [0, 1., 18]]), (760, 740))
            tifffile.imwrite(root/'q.tif', q.astype('uint16')*200+1000)
            tifffile.imwrite(root/'h.tif', np.repeat(h[:, :, None], 3, axis=2), photometric='rgb')
            with (root/'samples.tsv').open('w') as f:
                w = csv.writer(f, delimiter='\t')
                w.writerow(['pair_id', 'qpi_path', 'he_path'])
                w.writerow(['demo', root/'q.tif', root/'h.tif'])
            (root/'out').mkdir()
            cmd = [sys.executable, str(Path(__file__).resolve().parents[1]/'scripts/try_palom_size_hypotheses.py'),
                   '--qpi-file', str(root/'q.tif'), '--he-file', str(root/'h.tif'), '--output-dir', str(root/'out'), '--crop-size', '512']
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            for mode in ['scale', 'scale_center']:
                data = json.loads((root/'out'/f'{mode}_result.json').read_text())
                matrix = np.array(data['matrix'])
                np.testing.assert_allclose(matrix[:2, :2], np.eye(2), atol=.025)
                np.testing.assert_allclose(matrix[:2, 2], [-25, -18], atol=3)
                self.assertTrue((root/'out'/f'{mode}_before.jpg').exists())
                self.assertTrue((root/'out'/f'{mode}_he_crop.jpg').exists())
                self.assertFalse((root/'out'/f'{mode}_after.jpg').exists())
            self.assertFalse(list((root/'out').glob('*.tif')))
            self.assertFalse(list((root/'out').glob('*.png')))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
