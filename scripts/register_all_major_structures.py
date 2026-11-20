#!/usr/bin/env python3
"""Run the working major-structure alignment independently for manifest pairs."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


def read_pairs(path, selected):
    with path.open(newline='') as handle:
        reader=csv.DictReader(handle,delimiter='\t')
        required={'pair_id','qpi_file','he_file','transform'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Manifest needs columns {sorted(required)}')
        pairs=list(reader)
    ids=[row['pair_id'] for row in pairs]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate pair IDs')
    for row in pairs:
        if Path(row['pair_id']).name!=row['pair_id'] or row['pair_id'] in ('','.','..'):
            raise ValueError('Unsafe pair ID')
        if row['transform'] not in ('identity','transpose','rotate_cw90','flip_lr'):
            raise ValueError(f"Unknown transform for {row['pair_id']}")
        for key in ('qpi_file','he_file'):
            if Path(row[key]).is_absolute() or '..' in Path(row[key]).parts:
                raise ValueError('Input filenames must be relative to input root')
    unknown=set(selected or [])-set(ids)
    if unknown:raise ValueError(f'Unknown pair IDs: {sorted(unknown)}')
    return [row for row in pairs if not selected or row['pair_id'] in selected]


def build_command(args,row,destination):
    return [sys.executable,str(Path(__file__).with_name('register_center_major_structures.py')),
            '--qpi-file',str(args.input_dir/row['qpi_file']),
            '--he-file',str(args.input_dir/row['he_file']),
            '--transform',row['transform'],'--crop-size',str(args.crop_size),
            '--search-size',str(args.search_size),'--ratio',str(args.ratio),
            '--ransac-pixels',str(args.ransac_pixels),'--sigmas',*[str(s) for s in args.sigmas],
            '--scale-min',str(args.scale_min),'--scale-max',str(args.scale_max),'--nfeatures',str(args.nfeatures),
            *(['--fit-crop'] if args.fit_crop else []),'--output-dir',str(destination)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True,help='Root containing sample directories')
    p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'manifest/pair_transformations.tsv')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--pair-ids',nargs='+',help='Optional subset of manifest pair IDs')
    p.add_argument('--crop-size',type=int,default=8096);p.add_argument('--search-size',type=int,default=2048)
    p.add_argument('--sigmas',nargs='+',type=float,default=[2,4,8]);p.add_argument('--ratio',type=float,default=.8)
    p.add_argument('--ransac-pixels',type=float,default=5)
    p.add_argument('--resume',action='store_true',help='Skip existing pair directories; never overwrite them')
    p.add_argument('--dry-run',action='store_true',help='Print plan without loading images or writing files')
    p.add_argument("--fit-crop",action="store_true")
    p.add_argument("--scale-min",type=float,default=.98);p.add_argument("--scale-max",type=float,default=1.02)
    p.add_argument("--nfeatures",type=int,default=6000)
    args=p.parse_args()
    if not 0<args.scale_min<=args.scale_max or args.nfeatures<1:p.error("Invalid scale bounds or feature count")
    try:pairs=read_pairs(args.manifest,args.pair_ids)
    except (ValueError,OSError) as exc:p.error(str(exc))
    if min(args.crop_size,args.search_size)<32 or min(args.sigmas)<=0 or not 0<args.ratio<1 or args.ransac_pixels<=0:
        p.error('Invalid alignment parameters')
    if args.dry_run:
        for row in pairs: print(json.dumps(dict(pair_id=row['pair_id'],command=build_command(args,row,args.output_dir/row['pair_id']))))
        print(f'{len(pairs)} pairs planned');return
    if args.output_dir.exists() and not args.resume:p.error('Output exists; choose a new directory or use --resume')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    records=[]
    fields=['pair_id','transform','status','inliers','coverage_fraction','scale','rotation_degrees','valid_overlap_fraction','message']
    def save_summary():
        temp=args.output_dir/'summary.tsv.tmp'
        with temp.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t');writer.writeheader();writer.writerows(records)
        temp.replace(args.output_dir/'summary.tsv')
    for row in pairs:
        dest=args.output_dir/row['pair_id']
        record=dict(pair_id=row['pair_id'],transform=row['transform'])
        records.append(record)
        if dest.exists():
            record.update(status='existing_skipped',message='Existing directory preserved; inspect its result/log before reuse')
        elif not all((args.input_dir/row[k]).is_file() for k in ('qpi_file','he_file')):
            record.update(status='missing_input',message='; '.join(str(args.input_dir/row[k]) for k in ('qpi_file','he_file') if not (args.input_dir/row[k]).is_file()))
        else:
            command=build_command(args,row,dest)
            print(f"Running {row['pair_id']} ({row['transform']})",flush=True)
            with (args.output_dir/f"{row['pair_id']}.log").open('w') as log:
                log.write(json.dumps(command)+'\n');log.flush()
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                record.update(status='error',message=f'Exit {result.returncode}; see pair log')
            else:
                try:
                    report=json.loads((dest/'result.json').read_text())
                    if 'selected_candidate' in report:
                        required=['qpi_crop.tif','he_aligned.tif','valid_overlap.tif','after.jpg']
                        if not all((dest/name).is_file() for name in required):raise ValueError('Incomplete aligned outputs')
                        record.update(status='aligned_review_required',valid_overlap_fraction=report['valid_overlap_fraction'])
                        candidate=report['candidates'][report['selected_candidate']]
                        record.update({k:candidate[k] for k in ('inliers','coverage_fraction','scale','rotation_degrees')})
                    else:record.update(status='no_candidate',message=report.get('status','No supported match'))
                except (OSError,ValueError,KeyError,IndexError) as exc:record.update(status='error',message=str(exc))
        save_summary()
        print(f"{row['pair_id']}: {record['status']}",flush=True)
    (args.output_dir/'batch_parameters.json').write_text(json.dumps(dict(
        manifest=str(args.manifest.resolve()),input_dir=str(args.input_dir.resolve()),
        pair_ids=[r['pair_id'] for r in pairs],crop_size=args.crop_size,search_size=args.search_size,
        sigmas=args.sigmas,ratio=args.ratio,ransac_pixels=args.ransac_pixels,
        fit_crop=args.fit_crop,scale_bounds=[args.scale_min,args.scale_max],nfeatures=args.nfeatures),indent=2)+'\n')
    if any(r['status'] in ('error','missing_input') for r in records):sys.exit(1)


if __name__=='__main__':main()
