import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import build_tile_manifests as module


class TileManifestsTest(unittest.TestCase):
    def test_builtin_splits(self):
        rows=module.split_assignments()
        self.assertEqual(len(rows),6)
        self.assertEqual({r["sample_id"]:r["split"] for r in rows},module.DEFAULT_SPLITS)
        self.assertEqual(module.DEFAULT_SPLITS["AA21251-1"],"train")
        self.assertEqual(module.DEFAULT_SPLITS["AA21254-1"],"train")

    def test_lift_and_inverse(self):
        report=dict(HE_crop_to_QPI_crop=[[1,0,3],[0,1,-2],[0,0,1]],qpi_origin_xy=[100,200],he_origin_xy=[40,50])
        m=module.lift_transform(report)
        self.assertEqual(m,[[1,0,63],[0,1,148],[0,0,1]])
        product=module.multiply(m,module.inverse_affine(m))
        self.assertEqual(product,[[1,0,0],[0,1,0],[0,0,1]])

    def test_corner_coverage(self):
        inv=module.inverse_affine([[1,0,8],[0,1,0],[0,0,1]])
        self.assertFalse(module.covered(inv,0,0,32,96,96))
        self.assertTrue(module.covered(inv,32,64,32,96,96))
        self.assertFalse(module.covered(inv,96,64,32,96,96))

    def test_dataset_precedence_splits_and_no_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=root/'inputs';old=root/'old';new=root/'new'
            pairfile=root/'pairs.tsv';splitfile=root/'splits.tsv'
            pairs=[];splits=[]
            for i,split in enumerate(['train','validation','test']):
                sample=f's{i}';pair=f'{sample}_ROI1'
                row=dict(pair_id=pair,sample_id=sample,qpi_file=f'{sample}/QPI/q.tif',he_file=f'{sample}/HE/h.tif',transform='identity')
                pairs.append(row);splits.append(dict(sample_id=sample,split=split))
                for key in ['qpi_file','he_file']:
                    path=inputs/row[key];path.parent.mkdir(parents=True,exist_ok=True);path.touch()
                report=dict(qpi_file=row['qpi_file'],he_file=row['he_file'],transform='identity',qpi_origin_xy=[0,0],he_origin_xy=[0,0],HE_crop_to_QPI_crop=[[1,0,0],[0,1,0],[0,0,1]])
                path=old/pair/'result.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(report))
                if i==0:
                    report['HE_crop_to_QPI_crop'][0][2]=8
                    path=new/pair/'result.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(report))
            for path,rows in [(pairfile,pairs),(splitfile,splits)]:
                with path.open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
            args=SimpleNamespace(pairs=pairfile,splits=splitfile,input_dir=inputs,results_roots=[old,new],output_dir=root/'dataset',tile_size=32,stride=32)
            def dims(path):return dict(width=96,height=96,channels=1 if path.name=='q.tif' else 3,dtype='uint16' if path.name=='q.tif' else 'uint8',axes='YX',shape=[96,96])
            with patch.object(module,'dimensions',side_effect=dims):module.build(args)
            self.assertEqual(module.read_tsv(args.output_dir/'dataset_splits.tsv'),splits)
            train=module.read_tsv(args.output_dir/'train.tsv')
            self.assertEqual(len(train),6)
            self.assertTrue(all(row['sample_id']=='s0' and row['split']=='train' for row in train))
            self.assertTrue(all(str(new) in row['alignment_json'] for row in train))
            self.assertEqual(len(module.read_tsv(args.output_dir/'validation.tsv')),9)
            self.assertEqual(len(module.read_tsv(args.output_dir/'test.tsv')),9)
            self.assertFalse(any(p.suffix.lower() in ['.tif','.tiff','.png','.jpg'] for p in args.output_dir.rglob('*')))
            with self.assertRaises(ValueError):module.build(args)


if __name__=='__main__':unittest.main()
