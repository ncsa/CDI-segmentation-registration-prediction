#!/usr/bin/env python3
"""Describe virtually aligned native-pixel tiles; write manifests, not images."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import tempfile

DEFAULT_SPLITS={'AA21219-1':'train','AA21226-1':'train','AA21248_1':'test',
                'AA21249-1':'validation','AA21251-1':'train','AA21254-1':'train'}


def split_assignments(path=None):
    return read_tsv(path) if path else [dict(sample_id=k,split=v) for k,v in DEFAULT_SPLITS.items()]


ORIENTATIONS={'identity','transpose','rotate_cw90','flip_lr'}
FIELDS=['tile_id','sample_id','pair_id','split','qpi_file','he_file','qpi_transform',
        'x','y','tile_size','HE_to_oriented_QPI','alignment_json']


def read_tsv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))


def multiply(a,b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def translation(x,y):return [[1,0,x],[0,1,y],[0,0,1]]


def lift_transform(report):
    m=report['HE_crop_to_QPI_crop']
    if len(m)!=3 or any(len(row)!=3 for row in m) or not all(math.isfinite(v) for row in m for v in row):
        raise ValueError('Invalid transform')
    if any(abs(a-b)>1e-10 for a,b in zip(m[2],[0,0,1])):raise ValueError('Expected affine transform')
    qx,qy=report['qpi_origin_xy'];hx,hy=report['he_origin_xy']
    return multiply(multiply(translation(qx,qy),m),translation(-hx,-hy))


def inverse_affine(m):
    a,b,tx=m[0];c,d,ty=m[1];det=a*d-b*c
    if not math.isfinite(det) or abs(det)<1e-12:raise ValueError('Singular transform')
    return [[d/det,-b/det,(b*ty-d*tx)/det],[-c/det,a/det,(c*tx-a*ty)/det],[0,0,1]]


def covered(inv,x,y,n,he_width,he_height):
    for px,py in [(x,y),(x+n-1,y),(x,y+n-1),(x+n-1,y+n-1)]:
        hx=inv[0][0]*px+inv[0][1]*py+inv[0][2]
        hy=inv[1][0]*px+inv[1][1]*py+inv[1][2]
        if not (0<=hx<=he_width-1 and 0<=hy<=he_height-1):return False
    return True


def dimensions(path):
    import tifffile
    with tifffile.TiffFile(path) as tif:
        series=tif.series[0];dims=dict(zip(series.axes,series.shape))
        return dict(width=int(dims['X']),height=int(dims['Y']),channels=int(dims.get('C',1)*dims.get('S',1)),
                    axes=series.axes,shape=list(series.shape),dtype=str(series.dtype))


def resolve_alignment(pair,roots):
    # Later roots take precedence; only actual successful estimates qualify.
    for root in reversed(roots):
        path=root/pair['pair_id']/'result.json'
        if path.is_file():
            report=json.loads(path.read_text())
            if 'HE_crop_to_QPI_crop' in report:
                if report['transform']!=pair['transform']:raise ValueError(f'{path}: orientation differs from pairing manifest')
                for key in ['qpi_file','he_file']:
                    if Path(report[key]).name!=Path(pair[key]).name:raise ValueError(f'{path}: {key} differs from pairing manifest')
                return path.resolve(),report
    raise ValueError(f"No successful alignment for {pair['pair_id']}")


def build(args):
    pairs=read_tsv(args.pairs);split_rows=split_assignments(args.splits)
    splits={r['sample_id']:r['split'] for r in split_rows}
    if len(splits)!=len(split_rows):raise ValueError('Duplicate sample split assignment')
    if set(splits.values())-{'train','validation','test'}:raise ValueError('Unknown split label')
    if len({r['pair_id'] for r in pairs})!=len(pairs):raise ValueError('Duplicate pair ID')
    if not pairs:raise ValueError('Empty pair manifest')
    if {p['sample_id'] for p in pairs}!=set(splits):raise ValueError('Sample split assignments must exactly cover the pair manifest')
    if args.output_dir.exists():raise ValueError('Choose a new output directory')
    # Validate every input and transform before enumerating any tiles.
    plans=[]
    for pair in pairs:
        if pair['transform'] not in ORIENTATIONS:raise ValueError('Unknown orientation')
        for key in ['pair_id','sample_id']:
            if Path(pair[key]).name!=pair[key] or pair[key] in ('','.','..'):raise ValueError('Unsafe identifier')
        paths=[]
        for key in ['qpi_file','he_file']:
            relative=Path(pair[key])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Expected relative input paths')
            path=(args.input_dir/relative).resolve()
            if not path.is_file():raise ValueError(f'Missing source: {path}')
            paths.append(path)
        result,report=resolve_alignment(pair,args.results_roots)
        matrix=lift_transform(report);inv=inverse_affine(matrix)
        q,h=map(dimensions,paths)
        if q['channels']!=1 or h['channels']!=3 or h['dtype']!='uint8':raise ValueError('Expected grayscale QPI and uint8 RGB H&E')
        width,height=q['width'],q['height']
        if pair['transform'] in ('transpose','rotate_cw90'):width,height=height,width
        if report.get('source_dimensions'):
            old=report['source_dimensions']
            if old['qpi_original_wh']!=[q['width'],q['height']] or old['he_wh']!=[h['width'],h['height']]:
                raise ValueError(f"Source dimensions changed for {pair['pair_id']}")
        plans.append((pair,paths,result,report,matrix,inv,width,height,h,q))
    args.output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='tile-manifests-',dir=args.output_dir.parent) as temp:
        staging=Path(temp)/'dataset';staging.mkdir();(staging/'alignments').mkdir()
        counts=Counter();summaries=[]
        handles={name:(staging/f'{name}.tsv').open('w',newline='') for name in ['train','validation','test']}
        writers={name:csv.DictWriter(f,fieldnames=FIELDS,delimiter='\t') for name,f in handles.items()}
        for writer in writers.values():writer.writeheader()
        try:
            for pair,paths,result,report,matrix,inv,width,height,h,q in plans:
                split=splits[pair['sample_id']];count=0;excluded=0
                # Snapshot exact accepted report; rows also contain a self-sufficient matrix.
                (staging/'alignments'/f"{pair['pair_id']}.json").write_text(json.dumps(report,indent=2)+'\n')
                for y in range(0,height-args.tile_size+1,args.stride):
                    for x in range(0,width-args.tile_size+1,args.stride):
                        if not covered(inv,x,y,args.tile_size,h['width'],h['height']):excluded+=1;continue
                        writers[split].writerow(dict(tile_id=f"{pair['pair_id']}_x{x}_y{y}_s{args.tile_size}",
                            sample_id=pair['sample_id'],pair_id=pair['pair_id'],split=split,
                            qpi_file=str(paths[0]),he_file=str(paths[1]),qpi_transform=pair['transform'],
                            x=x,y=y,tile_size=args.tile_size,HE_to_oriented_QPI=json.dumps(matrix,separators=(',',':')),
                            alignment_json=str(result)))
                        count+=1
                if count==0:raise ValueError(f"No fully covered tiles for {pair['pair_id']}")
                counts[split]+=count
                summaries.append(dict(pair_id=pair['pair_id'],sample_id=pair['sample_id'],split=split,tiles=count,
                    excluded_coverage=excluded,oriented_qpi_wh=[width,height],source_qpi=q,source_he=h,alignment_json=str(result)))
                print(f"{pair['pair_id']}: {split}, {count} tiles",flush=True)
        finally:
            for handle in handles.values():handle.close()
        provenance=dict(tile_size=args.tile_size,stride=args.stride,split_assignments=splits,
            input_dir=str(args.input_dir.resolve()),results_roots=[str(p.resolve()) for p in args.results_roots],
            counts=dict(counts),pairs=summaries,
            filtering='Full geometric H&E coverage only; no tissue, texture, color, or calibration assumptions',
            coordinates='Zero-based native pixel centers, oriented QPI whole-image reference; H&E->QPI matrix',
            rendering='Unchanged QPI values; bilinear H&E; no per-tile registration or intensity normalization')
        (staging/'dataset.json').write_text(json.dumps(provenance,indent=2)+'\n')
        (staging/'pairings.tsv').write_text(args.pairs.read_text())
        with (staging/'dataset_splits.tsv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['sample_id','split'],delimiter='\t')
            writer.writeheader();writer.writerows(split_rows)
        staging.rename(args.output_dir)
    print(f'Created {dict(counts)} in {args.output_dir}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base=Path(__file__).resolve().parents[1]
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--results-roots',type=Path,nargs='+',required=True,help='Later roots take precedence over earlier roots')
    p.add_argument('--pairs',type=Path,default=base/'manifest/pair_transformations.tsv')
    p.add_argument('--splits',type=Path,help='Optional override; otherwise generate the agreed specimen split internally')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--tile-size',type=int,default=512);p.add_argument('--stride',type=int,default=512)
    args=p.parse_args()
    if min(args.tile_size,args.stride)<1:p.error('Tile size and stride must be positive')
    try:build(args)
    except (ValueError,OSError,KeyError,TypeError) as exc:p.error(str(exc))


if __name__=='__main__':main()
