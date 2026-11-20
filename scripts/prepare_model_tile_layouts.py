#!/usr/bin/env python3
"""Build SPAGHETTI and paired pix2pix-Turbo layouts from exact exported pairs.

No contrast conversion or registration. QPI RGB encoding uses training-only
sampled percentile limits, shared across all models and splits.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

SPLITS=('train','validation','test')


def rows(root,split):
    with (root/f'{split}.tsv').open(newline='') as f:
        yield from csv.DictReader(f,delimiter='\t')


def source_path(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Exported paths must stay within dataset root')
    return path


def inspect(root):
    if not (root/'COMPLETE.json').is_file() or (root/'INCOMPLETE').exists():
        raise ValueError('Canonical export is incomplete')
    counts={};hashes={};samples={};seen=set()
    for split in SPLITS:
        hashes[split]=hashlib.sha256((root/f'{split}.tsv').read_bytes()).hexdigest();count=0
        for row in rows(root,split):
            tile=row['tile_id']
            if not tile or Path(tile).name!=tile or tile in ('.','..') or '\\' in tile:raise ValueError('Unsafe tile ID')
            if tile in seen:raise ValueError('Duplicate tile ID')
            seen.add(tile)
            if row['split']!=split:raise ValueError('Incorrect split label')
            if samples.setdefault(row['sample_id'],split)!=split:raise ValueError('Sample leakage across splits')
            for key in ('qpi_path','he_path'):
                if not source_path(root,row[key]).is_file():raise ValueError(f'Missing {key} for {tile}')
            count+=1
        counts[split]=count
    if not counts['train']:raise ValueError('Empty training set')
    return dict(counts=counts,manifest_sha256=hashes,sample_splits=samples)


def read_qpi(path):
    if path.suffix.lower() in ('.tif','.tiff'):
        import tifffile
        return tifffile.imread(path)
    return np.load(path,allow_pickle=False)  # legacy numerical exports


def read_he(path,n):
    if path.suffix.lower() in ('.tif','.tiff'):
        import tifffile
        array=tifffile.imread(path)
    else:
        with Image.open(path) as image:
            if image.mode!='RGB':raise ValueError('Expected RGB H&E')
            array=np.asarray(image).copy()
    if array.shape!=(n,n,3) or array.dtype!=np.uint8:raise ValueError('Invalid canonical H&E shape/dtype')
    return array


def training_limits(root,count,budget,low_percentile,high_percentile):
    """Deterministic roughly equal sampling per train tile; bounded sample memory."""
    if budget<count:raise ValueError('Sample budget must be at least training tile count')
    per_tile=max(1,budget//count);samples=[]
    for row in rows(root,'train'):
        a=read_qpi(source_path(root,row['qpi_path']))
        if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('Invalid numerical QPI tile')
        k=min(per_tile,a.size)
        # Midpoints of evenly spaced intervals; deterministic, no held-out fitting.
        indices=np.minimum(((np.arange(k)+.5)*a.size/k).astype(np.int64),a.size-1)
        samples.append(np.asarray(a).ravel()[indices].astype(np.float64))
    sample=np.concatenate(samples)
    low,high=np.percentile(sample,[low_percentile,high_percentile])
    if not math.isfinite(low) or not math.isfinite(high) or high<=low:
        raise ValueError('Training QPI has degenerate scaling limits; raw export remains available')
    return dict(low=float(low),high=float(high),sample_pixels=int(sample.size),
                percentile_levels=[low_percentile,high_percentile],sampling='Equal deterministic midpoint samples per training tile')


def encode_qpi(array,limits):
    if array.ndim!=2 or not np.isfinite(array).all():raise ValueError('Invalid QPI tile')
    scaled=np.clip((array.astype(np.float64)-limits['low'])/(limits['high']-limits['low']),0,1)
    pixels=np.rint(scaled*255).astype(np.uint8)
    return np.repeat(pixels[:,:,None],3,axis=2)


def valid_png(path,n):
    try:
        with Image.open(path) as image:
            if image.mode!='RGB' or image.size!=(n,n):return False
            image.verify()
        return True
    except (OSError,ValueError):return False


def save_png(array,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.png.tmp')
    Image.fromarray(array).save(temp,format='PNG');temp.replace(path)


def link_or_copy(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix('.png.tmp');temp.unlink(missing_ok=True)
    try:os.link(source,temp)
    except OSError:shutil.copyfile(source,temp)
    temp.replace(dest)


def prepare(args):
    root=args.paired_dir.resolve();out=args.output_dir.resolve()
    if root==out or out.is_relative_to(root):raise ValueError('Model output must be separate from canonical export')
    info=inspect(root)
    config=dict(format_version=1,paired_dir=str(root),input=info,prompt=args.prompt,
        sample_budget=args.sample_budget,percentiles=[args.low_percentile,args.high_percentile],
        encoding='Training-fitted clipped linear grayscale to uint8 RGB, same values for both models',
        turbo_semantics='turbo/train_* is training; turbo/test_* is validation; turbo_heldout/test_* is final testing')
    if out.exists():
        if not args.resume:raise ValueError('Output exists; use a new directory or --resume')
        if json.loads((out/'layout_config.json').read_text())!=config:raise ValueError('Resume config differs')
    else:
        out.mkdir(parents=True);(out/'layout_config.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'INCOMPLETE').write_text('Use only after COMPLETE.json exists and INCOMPLETE is absent.\n')
    (out/'COMPLETE.json').unlink(missing_ok=True)
    limits=training_limits(root,info['counts']['train'],args.sample_budget,args.low_percentile,args.high_percentile)
    old=out/'qpi_encoding.json'
    if args.resume and old.exists() and json.loads(old.read_text())!=limits:raise ValueError('Training scaling changed since previous run')
    old.write_text(json.dumps(limits,indent=2)+'\n')
    statistics={}
    for split in SPLITS:
        # Keep held-out testing out of Turbo's routinely evaluated test_A/B.
        turbo=out/('turbo_heldout' if split=='test' else 'turbo')
        turbo_split='train' if split=='train' else 'test'
        captions={};lists=dict(path_1=[],path_2=[])
        below=above=pixels=count=0
        manifest=out/'spaghetti'/f'{split}.tsv';manifest.parent.mkdir(parents=True,exist_ok=True)
        temporary=manifest.with_suffix('.tsv.partial')
        with temporary.open('w',newline='') as handle:
            writer=None
            for row in rows(root,split):
                n=int(row['tile_size']);name=row['tile_id']+'.png'
                qpath=out/'spaghetti'/split/'QPI'/name
                hpath=out/'spaghetti'/split/'HE'/name
                q=read_qpi(source_path(root,row['qpi_path']))
                if q.shape!=(n,n) or not np.isfinite(q).all():raise ValueError('Invalid QPI dimensions/values')
                below+=int(np.sum(q<limits['low']));above+=int(np.sum(q>limits['high']));pixels+=q.size
                if not args.resume or not valid_png(qpath,n):save_png(encode_qpi(q,limits),qpath)
                source_he=source_path(root,row['he_path'])
                he=read_he(source_he,n)
                if not args.resume or not valid_png(hpath,n):save_png(he,hpath)
                for source,dest in [(qpath,turbo/f'{turbo_split}_A'/name),(hpath,turbo/f'{turbo_split}_B'/name)]:
                    if not args.resume or not valid_png(dest,n):link_or_copy(source,dest)
                captions[name]=args.prompt
                # Relative to spaghetti/; helper resolves to absolute lists.
                lists['path_1'].append(qpath.relative_to(out/'spaghetti').as_posix())
                lists['path_2'].append(hpath.relative_to(out/'spaghetti').as_posix())
                extra=dict(qpi_rgb_path=lists['path_1'][-1],he_rgb_path=lists['path_2'][-1],
                           canonical_qpi_path=str(source_path(root,row['qpi_path'])),canonical_he_path=str(source_he))
                if writer is None:
                    writer=csv.DictWriter(handle,fieldnames=list(row)+list(extra),delimiter='\t');writer.writeheader()
                writer.writerow(dict(row,**extra));count+=1
                if count%args.log_every==0:print(f'{split}: {count}/{info["counts"][split]} model pairs',flush=True)
        temporary.replace(manifest)
        (out/'spaghetti'/f'{split}_paths.json').write_text(json.dumps(lists,indent=2)+'\n')
        turbo.mkdir(parents=True,exist_ok=True)
        (turbo/f'{turbo_split}_prompts.json').write_text(json.dumps(captions,indent=2)+'\n')
        statistics[split]=dict(tiles=count,below_low_fraction=below/max(1,pixels),above_high_fraction=above/max(1,pixels))
        print(f'{split}: {count} model pairs complete',flush=True)
    if inspect(root)!=info:raise ValueError('Canonical manifests changed during preparation')
    (out/'COMPLETE.json').write_text(json.dumps(dict(statistics=statistics),indent=2)+'\n')
    (out/'INCOMPLETE').unlink()
    print(f'Model layouts complete: {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--sample-budget',type=int,default=1000000)
    p.add_argument('--low-percentile',type=float,default=1);p.add_argument('--high-percentile',type=float,default=99)
    p.add_argument('--prompt',default='H&E stained histology tissue')
    p.add_argument('--log-every',type=int,default=500)
    args=p.parse_args()
    if not 0<=args.low_percentile<args.high_percentile<=100 or min(args.sample_budget,args.log_every)<1:p.error('Invalid parameters')
    try:prepare(args)
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))


if __name__=='__main__':main()
