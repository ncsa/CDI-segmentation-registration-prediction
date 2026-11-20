#!/usr/bin/env python3
"""Check exact AA21254-1 filenames/headers and run recorded center alignment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def pair_paths(input_dir, roi):
    sample=input_dir/'AA21254-1'
    he_roi=2 if roi==1 else 1
    return (sample/'QPI'/f'AA21254-1_ROI{roi}_QPI.tif',
            sample/'HE'/f'AA21254-1_ROI{he_roi}_Composite_normalized.tif')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True,help='inputs root containing AA21254-1')
    p.add_argument('--output-dir',type=Path,required=True,help='New output root')
    p.add_argument('--rois',type=int,nargs='+',choices=[1,2],default=[1])
    p.add_argument('--crop-size',type=int,default=8096)
    p.add_argument('--dry-run',action='store_true',help='Check filenames and show commands, without reading images/writing outputs')
    args=p.parse_args()
    if len(args.rois)!=len(set(args.rois)):p.error('Duplicate ROI selection')
    if args.crop_size<32:p.error('Crop size must be at least 32')
    if args.output_dir.exists() and not args.dry_run:p.error('Choose a new output directory; prior results are preserved')
    missing=False
    commands=[]
    for roi in args.rois:
        qpi,he=pair_paths(args.input_dir,roi)
        dest=args.output_dir/f'AA21254-1_ROI{roi}'
        command=[sys.executable,str(Path(__file__).with_name('register_center_major_structures.py')),
                 '--qpi-file',str(qpi),'--he-file',str(he),'--transform','transpose',
                 '--crop-size',str(args.crop_size),'--search-size','2048','--sigmas','2','4','8',
                 '--output-dir',str(dest)]
        print(f'QPI ROI{roi} -> H&E ROI{2 if roi==1 else 1}; transpose QPI',flush=True)
        for path in (qpi,he):
            print(f'{"FOUND" if path.is_file() else "MISSING"}: {path}',flush=True)
            missing |= not path.is_file()
        print(json.dumps(command),flush=True)
        commands.append((roi,qpi,he,dest,command))
    if missing:raise SystemExit('Required files missing; no alignment started')
    if args.dry_run:return
    import tifffile
    args.output_dir.mkdir(parents=True)
    failed=False
    for roi,qpi,he,dest,command in commands:
        log_path=args.output_dir/f'AA21254-1_ROI{roi}.log'
        with log_path.open('w') as log:
            log.write('Exact QPI files only; L405/L477 excluded. Recorded opposite-ROI H&E pairing.\n')
            log.write(json.dumps(command)+'\n')
            try:
                for path in (qpi,he):
                    with tifffile.TiffFile(path) as slide:
                        series=slide.series[0]
                        log.write(json.dumps(dict(path=str(path),shape=list(series.shape),axes=series.axes,
                                                  dtype=str(series.dtype),series_count=len(slide.series)))+'\n')
                log.flush()
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:
                    failed=True;print(f'ROI{roi}: error (exit {result.returncode}); see {log_path}',flush=True)
                else:
                    report=json.loads((dest/'result.json').read_text())
                    print(f'ROI{roi}: {report["status"]}; diagnostics: {dest / "result.json"}',flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc(file=log);failed=True
                print(f'ROI{roi}: error {exc}; see {log_path}',flush=True)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
