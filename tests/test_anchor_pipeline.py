import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
import tifffile

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from anchor_geometry import CoordinateMap, apply, fit_mapping, split_tile
from anchor_and_crop import resized_rotated, sample_he, shape_seeds, filter_support, shape_bootstrap, full_resolution_bootstrap, Matcher
from check_pair_coordinates import open_image


class AnchorTests(unittest.TestCase):
    def test_geometry_with_outliers(self):
        rng=np.random.default_rng(2)
        h=rng.uniform([0,0],[1000,800],(300,2))
        matrix=np.array([[1.02,-.05,50],[.05,1.02,-20],[0,0,1.]])
        q=apply(matrix,h)+rng.normal(0,.15,(300,2))
        q[:40]=rng.uniform([0,0],[1000,800],(40,2))
        cv2.setRNGSeed(0)
        fit=fit_mapping(q,h,(900,1200),2,12)
        np.testing.assert_allclose(fit['matrix'],matrix,atol=.2)
        self.assertGreater(fit['check_inliers'],10)
        self.assertGreater(fit['occupied_cells'],4)
        mapping=CoordinateMap(matrix,[[400,400],[600,400]],[[2,3],[2,3]],radius=500)
        points=np.array([[450,400],[550,400]])
        actual,_=mapping.map(points)
        np.testing.assert_allclose(actual,apply(np.linalg.inv(matrix),points)+[2,3])
        self.assertTrue(mapping.valid_jacobian(points))

    def test_rotation_coordinate_roundtrip(self):
        raw=np.zeros((50,80),'uint8');raw[12,24]=255
        for turns in range(4):
            view,matrix=resized_rotated(raw,1,100,turns)
            # Check exact composition against OpenCV's affine sampling.
            expected=cv2.warpAffine(raw,matrix[:2],(view.shape[1],view.shape[0]))
            self.assertLess(np.abs(view.astype(float)-expected).mean(),2)
            point=np.array([[24.,12.]])
            np.testing.assert_allclose(apply(np.linalg.inv(matrix),apply(matrix,point)),point)

    def test_reflected_coordinate_mapping(self):
        rng=np.random.default_rng(7)
        h=rng.uniform([0,0],[1000,800],(300,2))
        matrix=np.array([[0,1,10],[1,0,20],[0,0,1.]])
        q=apply(matrix,h)+rng.normal(0,.1,h.shape)
        fit=fit_mapping(q,h,(1100,900),2,12,allow_reflection=True)
        self.assertLess(np.linalg.det(fit['matrix'][:2,:2]),0)
        np.testing.assert_allclose(fit['matrix'],matrix,atol=.2)
        mapping=CoordinateMap(fit['matrix'])
        self.assertTrue(mapping.valid_jacobian([[300,400],[500,600]]))

    def test_spatial_split_guard(self):
        self.assertEqual(split_tile(0,10000,512,512),'train')
        self.assertEqual(split_tile(6800,10000,512,512),'guard_gap')
        self.assertEqual(split_tile(7400,10000,512,512),'validation')
        self.assertEqual(split_tile(9000,10000,512,512),'heldout')

    def test_anchor_support_accepts_uint8_outline_masks(self):
        points=np.array([[10.,10.],[20.,20.],[30.,30.]])
        mask=np.zeros((40,40),'uint8');mask[5:25,5:25]=1
        q,h,confidence=filter_support(points,points,np.ones(3),mask,mask,1,1)
        self.assertEqual(len(q),2)

    def test_outline_proposals_recover_known_geometry(self):
        h=np.zeros((300,400),'uint8')
        cv2.rectangle(h,(70,50),(130,240),1,-1)
        cv2.rectangle(h,(70,180),(290,240),1,-1)
        cv2.circle(h,(230,90),35,1,-1)
        matrix=np.vstack([cv2.getRotationMatrix2D((200,150),17,1.05),[0,0,1]])
        matrix[:2,2]+=[12,-5]
        q=cv2.warpAffine(h,matrix[:2],(400,300),flags=cv2.INTER_NEAREST)
        seeds=shape_seeds(q,h)
        self.assertTrue(seeds)
        self.assertGreater(seeds[0][0],.95)
        probes=np.array([[80,70],[100,220],[260,220],[230,90]])
        self.assertLess(np.linalg.norm(apply(seeds[0][1],probes)-apply(matrix,probes),axis=1).mean(),3)

    def test_end_to_end_sift_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'pair_0';out.mkdir()
            rng=np.random.default_rng(3)
            gray=np.full((768,1024),30,dtype='uint8')
            for _ in range(1800):
                x,y=rng.integers([20,20],[1000,740])
                cv2.circle(gray,(int(x),int(y)),int(rng.integers(2,10)),int(rng.integers(50,240)),-1)
            moved=cv2.warpAffine(gray,np.array([[1.,0,24],[0,1.,16]]),(1080,820),borderValue=30)
            qpi=gray.astype('uint16')*200
            he=np.repeat((255-moved)[:,:,None],3,axis=2)
            tifffile.imwrite(root/'q.tif',qpi)
            tifffile.imwrite(root/'h.tif',he,photometric='rgb',compression='deflate')
            with (root/'samples.tsv').open('w') as handle:
                writer=csv.writer(handle,delimiter='\t');writer.writerow(['sample_id','roi_id','pair_id','qpi_path','he_path'])
                writer.writerow(['sample','ROI1','pair',root/'q.tif',root/'h.tif'])
            command=[sys.executable,str(SCRIPTS/'anchor_and_crop.py'),'--manifest',str(root/'samples.tsv'),
                '--task-index','0','--output-dir',str(out),'--matcher','sift','--device','cpu',
                '--global-sizes','640','--rotations','0','--global-error-px','8',
                '--anchor-step','384','--local-spans','512','--local-size','384',
                '--local-error-px','8','--min-inliers','8','--tile-size','128','--split-gap','0']
            result=subprocess.run(command,capture_output=True,text=True,timeout=180)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            summary=json.loads((out/'coverage.json').read_text())
            self.assertGreater(summary['mapped_nonzero_fraction'],.8)
            with (out/'tiles.tsv').open() as handle:
                tiles=list(csv.DictReader(handle,delimiter='\t'))
            self.assertEqual(len(tiles),48)
            self.assertTrue(all(t['qpi_path'] for t in tiles))
            self.assertTrue(any(t['he_path'] for t in tiles))
            shape_out=root/'shape';shape_out.mkdir()
            shape_fit=shape_bootstrap(qpi[None],he.transpose(2,0,1),1,1,Matcher('sift','cpu','outdoor',.5),
                shape_out,qpi.shape,SimpleNamespace(local_size=384,global_error_px=8,min_inliers=8,resume=False,shape_seed_limit=1))
            self.assertIsNotNone(shape_fit)
            np.testing.assert_allclose(shape_fit['matrix'][:2,2],[-24,-16],atol=3)
            native_out=root/'native';native_out.mkdir()
            (native_out/'shape_seed_candidates.json').write_text(json.dumps([{'thumbnail_he_to_qpi':
                [[1,0,-24],[0,1,-16],[0,0,1]],'outline_dice':1.}]))
            with open_image(root/'q.tif') as qa,open_image(root/'h.tif') as ha:
                native_fit=full_resolution_bootstrap(qa,ha,1,1,Matcher('sift','cpu','outdoor',.5),native_out,
                    SimpleNamespace(local_spans=[512],local_size=384,min_inliers=8,global_error_px=8,resume=False))
            self.assertIsNotNone(native_fit)
            np.testing.assert_allclose(native_fit['matrix'][:2,2],[-24,-16],atol=3)
            stamp=(out/'global_640_contrast_r0.npz').stat().st_mtime_ns
            result=subprocess.run(command+['--resume'],capture_output=True,text=True,timeout=180)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((out/'global_640_contrast_r0.npz').stat().st_mtime_ns,stamp)
            result=subprocess.run(command+['--resume','--confidence','.6'],capture_output=True,text=True,timeout=60)
            self.assertNotEqual(result.returncode,0)
            np.testing.assert_array_equal(tifffile.imread(root/'q.tif'),qpi)
            with (root/'samples.tsv').open('a') as handle:
                csv.writer(handle,delimiter='\t').writerow(['sample2','ROI1','pair2',root/'q.tif',root/'h.tif'])
            (root/'combined').mkdir()
            result=subprocess.run([sys.executable,str(SCRIPTS/'collect_anchor_outputs.py'),
                '--manifest',str(root/'samples.tsv'),'--anchor-dir',str(root),
                '--output-dir',str(root/'combined')],capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,1)
            with (root/'combined'/'coverage_by_pair.tsv').open() as handle:
                coverage=list(csv.DictReader(handle,delimiter='\t'))
            self.assertEqual(len(coverage),2)
            self.assertEqual(coverage[1]['status'],'missing')

    def test_unresolved_pair_keeps_qpi_and_rejected_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'out').mkdir()
            tifffile.imwrite(root/'q.tif',np.full((256,256),5000,'uint16'))
            tifffile.imwrite(root/'h.tif',np.full((256,256,3),120,'uint8'),photometric='rgb')
            with (root/'samples.tsv').open('w') as handle:
                writer=csv.writer(handle,delimiter='\t');writer.writerow(['sample_id','roi_id','pair_id','qpi_path','he_path'])
                writer.writerow(['sample','ROI1','pair',root/'q.tif',root/'h.tif'])
            result=subprocess.run([sys.executable,str(SCRIPTS/'anchor_and_crop.py'),'--manifest',str(root/'samples.tsv'),
                '--task-index','0','--output-dir',str(root/'out'),'--matcher','sift','--device','cpu',
                '--global-sizes','256','--rotations','0','--tile-size','128'],capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,1)
            self.assertTrue((root/'out'/'global_256_contrast_r0.npz').exists())
            with (root/'out'/'tiles.tsv').open() as handle:
                rows=list(csv.DictReader(handle,delimiter='\t'))
            self.assertEqual(len(rows),4)
            self.assertTrue(all(r['qpi_path'] and not r['he_path'] and r['mapping_status']=='unresolved' for r in rows))


if __name__=='__main__':unittest.main()
