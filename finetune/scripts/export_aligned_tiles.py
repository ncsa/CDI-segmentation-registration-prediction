#!/usr/bin/env python3
"""Materialize paired QPI (.tif) and aligned real H&E (.tif) from tile TSVs.

QPI retains numerical dtype/values; no contrast, normalization or new registration.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

SPLITS=('train','validation','test')
EXTRA=['qpi_path','he_path']
REQUIRED={'tile_id','sample_id','pair_id','split','qpi_file','he_file','qpi_transform',
          'x','y','tile_size','HE_to_oriented_QPI','alignment_json'}


def safe_id(value):
    if not value or Path(value).name!=value or value in ('.','..') or '\\' in value:
        raise ValueError(f'Unsafe identifier: {value!r}')


def inspect_manifests(root):
    """Check all rows and split isolation before any image export."""
    counts={};digests={};samples={};seen=set()
    for split in SPLITS:
        path=root/f'{split}.tsv'
        digests[split]=hashlib.sha256(path.read_bytes()).hexdigest()
        count=0
        with path.open(newline='') as handle:
            reader=csv.DictReader(handle,delimiter='\t')
            if not REQUIRED.issubset(reader.fieldnames or []):raise ValueError(f'Missing columns in {path}')
            if set(EXTRA)&set(reader.fieldnames):raise ValueError('Expected coordinate manifests, not exported manifests')
            for row in reader:
                for key in ['tile_id','pair_id','sample_id']:safe_id(row[key])
                if row['split']!=split:raise ValueError('Split label disagrees with input filename')
                if row['tile_id'] in seen:raise ValueError(f"Duplicate tile ID: {row['tile_id']}")
                seen.add(row['tile_id'])
                previous=samples.setdefault(row['sample_id'],split)
                if previous!=split:raise ValueError(f"Sample leaks across splits: {row['sample_id']}")
                if min(int(row['x']),int(row['y']))<0 or int(row['tile_size'])<1:raise ValueError('Invalid coordinates')
                if row['qpi_transform'] not in ('identity','transpose','rotate_cw90','flip_lr'):raise ValueError('Unknown QPI orientation')
                matrix=json.loads(row['HE_to_oriented_QPI'])
                if len(matrix)!=3 or any(len(v)!=3 for v in matrix):raise ValueError('Invalid matrix dimensions')
                count+=1
        counts[split]=count
    return dict(input_manifest_sha256=digests,expected_counts=counts,sample_splits=samples,
                format_version=2,qpi_format='TIFF, original numerical dtype/values',
                he_format='TIFF, lossless uint8 RGB, bilinear global alignment',
                processing='No contrast conversion or intensity normalization')


def write_pair(qpi,he,qpath,hpath):
    import numpy as np
    import tifffile
    if qpi.ndim!=2 or he.shape!=(*qpi.shape,3) or he.dtype!=np.uint8 or not np.isfinite(qpi).all():
        raise ValueError('Unexpected tile shape/dtype or nonfinite values')
    # Lossless, uncompressed TIFF: no quantization or invented physical metadata.
    qtemp=qpath.with_suffix('.tif.tmp');htemp=hpath.with_suffix('.tif.tmp')
    tifffile.imwrite(qtemp,qpi,photometric='minisblack',metadata={'axes':'YX'})
    tifffile.imwrite(htemp,he,photometric='rgb',metadata={'axes':'YXS'})
    qtemp.replace(qpath);htemp.replace(hpath)


def existing_pair(qpath,hpath,n):
    if not qpath.is_file() or not hpath.is_file():return False
    import numpy as np
    import tifffile
    try:
        q=tifffile.imread(qpath);h=tifffile.imread(hpath)
        if q.shape!=(n,n) or not np.isfinite(q).all():return False
        if h.shape!=(n,n,3) or h.dtype!=np.uint8:return False
        with tifffile.TiffFile(hpath) as tif:
            if tif.pages[0].photometric!=tifffile.PHOTOMETRIC.RGB:return False
        return True
    except (ValueError,OSError,EOFError):return False


def export(args,reader_factory=None):
    config=inspect_manifests(args.manifest_dir)
    out=args.output_dir.resolve()
    config['manifest_dir']=str(args.manifest_dir.resolve())
    if out.exists():
        if not args.resume:raise ValueError('Output exists; use a new directory or --resume')
        if json.loads((out/'export_config.json').read_text())!=config:
            raise ValueError('Resume configuration/input manifests differ')
    else:
        out.mkdir(parents=True)
        (out/'export_config.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'INCOMPLETE').write_text('Export in progress. Use the dataset only after COMPLETE.json exists.\n')
    (out/'COMPLETE.json').unlink(missing_ok=True)
    if reader_factory is None:
        from aligned_tile_loader import AlignedTileReader
        reader_factory=AlignedTileReader
    counts={};rendered=0;reused=0
    with reader_factory() as tile_reader:
        for split in SPLITS:
            count=0
            temporary=out/f'{split}.tsv.partial'
            with (args.manifest_dir/f'{split}.tsv').open(newline='') as source,temporary.open('w',newline='') as target:
                rows=csv.DictReader(source,delimiter='\t')
                writer=csv.DictWriter(target,fieldnames=rows.fieldnames+EXTRA,delimiter='\t');writer.writeheader()
                for row in rows:
                    folder=Path(split)/row['pair_id']
                    qrelative=Path('qpi')/folder/(row['tile_id']+'.tif')
                    hrelative=Path('he')/folder/(row['tile_id']+'.tif')
                    qpath,hpath=out/qrelative,out/hrelative
                    if args.resume and existing_pair(qpath,hpath,int(row['tile_size'])):
                        reused+=1
                    else:
                        qpath.parent.mkdir(parents=True,exist_ok=True);hpath.parent.mkdir(parents=True,exist_ok=True)
                        qpi,he=tile_reader.read(row)
                        write_pair(qpi,he,qpath,hpath);rendered+=1
                    # Paths are relative to the exported dataset root for portability.
                    writer.writerow(dict(row,qpi_path=qrelative.as_posix(),he_path=hrelative.as_posix()))
                    count+=1
                    if count%args.log_every==0:print(f'{split}: {count}/{config["expected_counts"][split]}',flush=True)
            if count!=config['expected_counts'][split]:raise ValueError('Manifest changed during export')
            temporary.replace(out/f'{split}.tsv');counts[split]=count
            print(f'{split}: {count} pairs complete',flush=True)
    # Detect input edits between preflight and completion.
    if inspect_manifests(args.manifest_dir)['input_manifest_sha256']!=config['input_manifest_sha256']:
        raise ValueError('Input manifests changed during export')
    (out/'COMPLETE.json').write_text(json.dumps(dict(counts=counts,rendered_this_run=rendered,reused_this_run=reused),indent=2)+'\n')
    (out/'INCOMPLETE').unlink()
    print(f'Export complete: {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--log-every',type=int,default=500)
    args=p.parse_args()
    if args.log_every<1:p.error('--log-every must be positive')
    if args.manifest_dir.resolve()==args.output_dir.resolve():p.error('Output must differ from input manifest directory')
    try:export(args)
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))


if __name__=='__main__':main()
