import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tifffile

SCRIPT = Path(__file__).resolve().parents[1]/'scripts'/'check_pair_coordinates.py'


class CoordinateTests(unittest.TestCase):
    def test_originals_all_pairs_and_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            qpi = (1000+np.arange(400*480).reshape(400,480)%1000).astype('uint16')
            qpi[:20] = 0
            tifffile.imwrite(root/'q.tif', qpi, compression='deflate')
            tifffile.imwrite(root/'h.tif', np.full((3,420,500), 120, dtype='uint8'),
                             photometric='rgb', planarconfig='separate')
            with (root/'samples.tsv').open('w') as handle:
                writer = csv.writer(handle, delimiter='\t')
                writer.writerow(['pair_id','qpi_path','he_path'])
                writer.writerow(['formerly_rejected',root/'q.tif',root/'h.tif'])
                writer.writerow(['unreadable_pair',root/'missing.tif',root/'h.tif'])
            (root/'out').mkdir()
            command = [sys.executable,str(SCRIPT),'--manifest',str(root/'samples.tsv'),
                       '--output-dir',str(root/'out'),'--thumbnail-size','256','--crop-size','128']
            result = subprocess.run(command,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,1,result.stderr)
            with (root/'out'/'coordinate_check_index.tsv').open() as handle:
                rows = list(csv.DictReader(handle,delimiter='\t'))
            self.assertEqual([r['status'] for r in rows],['previewed','failed'])
            self.assertTrue(Path(rows[0]['identity_crops_path']).exists())
            html = (root/'out'/'original_pairs.html').read_text()
            self.assertIn('formerly_rejected',html)
            self.assertIn('unreadable_pair',html)
            self.assertIn('data:image/jpeg;base64,',html)
            with (root/'landmarks.tsv').open('w') as handle:
                writer = csv.writer(handle,delimiter='\t')
                writer.writerow(['pair_id','landmark_id','qpi_x','qpi_y','he_x','he_y'])
                for i,(x,y) in enumerate([(100,100),(300,100),(100,300),(300,300)]):
                    writer.writerow(['formerly_rejected',f'L{i+1}',x,y,x+10,y+20])
            (root/'landmarks_out').mkdir()
            command[command.index(str(root/'out'))] = str(root/'landmarks_out')
            result = subprocess.run(command+['--pair-id','formerly_rejected','--landmarks',str(root/'landmarks.tsv')],
                                    capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            diagnostic = json.loads(next((root/'landmarks_out').glob('*diagnostic.json')).read_text())
            self.assertEqual(diagnostic['median_translation_xy'],[-10.,-20.])
            self.assertEqual(diagnostic['residuals_after_translation_px'],[0.,0.,0.,0.])
            np.testing.assert_array_equal(tifffile.imread(root/'q.tif'),qpi)


if __name__=='__main__':
    unittest.main()
