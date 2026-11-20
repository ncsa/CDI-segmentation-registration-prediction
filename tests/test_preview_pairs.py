import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import tifffile

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'preview_pairs.py'


class PreviewTests(unittest.TestCase):
    def test_compressed_planar_and_interleaved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pairs = []
            for layout in ('CYX', 'YXS'):
                qpi, he = root / f'{layout}_qpi.tif', root / f'{layout}_he.tif'
                tifffile.imwrite(qpi, np.arange(300*400, dtype=np.uint16).reshape(300, 400))
                rgb = np.zeros((240, 320, 3), dtype=np.uint8)
                rgb[:, :, 0] = 180
                rgb[:, :, 1] = 70
                rgb[:, :, 2] = 120
                tifffile.imwrite(he, rgb.transpose(2, 0, 1) if layout == 'CYX' else rgb,
                                 photometric='rgb', metadata={'axes': layout},
                                 planarconfig='separate' if layout == 'CYX' else 'contig',
                                 compression='deflate', tile=(32, 32))
                pairs.append(dict(pair_id=layout, qpi_path=str(qpi), he_path=str(he)))
            manifest = root / 'samples.tsv'
            with manifest.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(pairs[0]), delimiter='\t')
                writer.writeheader()
                writer.writerows(pairs)
            (root / 'preview').mkdir()
            result = subprocess.run([sys.executable, str(SCRIPT), '--manifest', str(manifest),
                                     '--output-dir', str(root / 'preview'), '--max-side', '200'],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (root / 'preview' / 'preview_index.tsv').open() as handle:
                index = list(csv.DictReader(handle, delimiter='\t'))
            self.assertEqual(len(index), 2)
            for row in index:
                self.assertEqual(row['status'], 'ok')
                self.assertIn('chunked', row['he_reader'])
                with Image.open(row['qpi_thumbnail']) as image:
                    self.assertEqual(image.size, (200, 150))
                with Image.open(row['he_thumbnail']) as image:
                    self.assertEqual(image.size, (160, 120))
                    self.assertEqual(image.getpixel((50, 50)), (180, 70, 120))
                self.assertTrue(Path(row['sheet_path']).is_file())


if __name__ == '__main__':
    unittest.main()
