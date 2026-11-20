"""Run in the palom environment: python -m unittest discover -s tests -p test_register_pairs_palom.py -v"""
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

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'register_pairs_palom.py'


class RegistrationTests(unittest.TestCase):
    def test_known_translation_and_output_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            image = np.zeros((600, 700), dtype=np.uint8)
            for _ in range(400):
                x, y = rng.integers(50, 550, size=2)
                cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 12)), int(rng.integers(40, 255)), -1)
            moving = cv2.warpAffine(image, np.array([[1., 0, 25], [0, 1., 18]]), (740, 640))
            qpi = (image.astype('uint16')*200 + 1000)
            rgb = np.repeat(moving[:, :, None], 3, axis=2)
            tifffile.imwrite(root / 'qpi.tif', qpi)
            tifffile.imwrite(root / 'he.tif', rgb.transpose(2, 0, 1), photometric='rgb',
                             planarconfig='separate', compression='deflate')
            with (root / 'samples.tsv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['sample_id', 'roi_id', 'pair_id', 'qpi_path', 'he_path'], delimiter='\t')
                writer.writeheader()
                writer.writerow(dict(sample_id='sample', roi_id='ROI1', pair_id='sample_ROI1',
                                     qpi_path=root / 'qpi.tif', he_path=root / 'he.tif'))
            (root / 'out').mkdir()
            command = [sys.executable, str(SCRIPT), '--manifest', str(root / 'samples.tsv'),
                       '--output-dir', str(root / 'out'), '--write-images', '--thumbnail-size', '1000', '--tile-size', '128']
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (root / 'out' / 'registration_manifest.tsv').open() as handle:
                row = next(csv.DictReader(handle, delimiter='\t'))
            transform = json.loads(Path(row['transform_path']).read_text())
            matrix = np.array(transform['matrix'])
            np.testing.assert_allclose(matrix[:2, :2], np.eye(2), atol=.02)
            np.testing.assert_allclose(matrix[:2, 2], [-25, -18], atol=2)
            aligned = tifffile.imread(row['registered_he_path'])
            self.assertEqual(aligned.shape, (600, 700, 3))
            self.assertLess(np.abs(aligned[:, :, 0].astype(float)-image).mean(), 5)
            mask = tifffile.imread(row['overlap_mask_path'])
            self.assertEqual(mask.shape, image.shape)
            self.assertEqual(mask[590, 690], 0)
            self.assertGreater(mask.sum(), 0)
            self.assertEqual(row['review_status'], 'unreviewed')
            self.assertTrue(Path(row['details_path']).exists())
            np.testing.assert_array_equal(tifffile.imread(root / 'qpi.tif'), qpi)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn('already exist', result.stderr)


if __name__ == '__main__':
    unittest.main()
