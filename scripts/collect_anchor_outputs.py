#!/usr/bin/env python3
"""Collect array outputs without omitting missing/unresolved pairs. Creates no directories."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    with path.open() as handle:
        reader=csv.DictReader(handle,delimiter='\t')
        return reader.fieldnames,list(reader)


def write(path,fields,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t');writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--anchor-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if not args.output_dir.is_dir():parser.error('Create output directory in Bash first')
    _,pairs=read(args.manifest)
    coverage=[];tiles=[];fields=None
    for i,pair in enumerate(pairs):
        task=args.anchor_dir/f'pair_{i}'
        entry={k:pair[k] for k in ['sample_id','roi_id','pair_id']}
        entry.update(task_index=i,status='missing',mapping_status='',qpi_nonzero_pixels='',
                     mapped_nonzero_pixels='',mapped_nonzero_fraction='',local_supported='',
                     local_windows='',train_tiles=0,validation_tiles=0,heldout_tiles=0,message='')
        summary_path=task/'coverage.json'
        if summary_path.exists():
            data=json.loads(summary_path.read_text())
            if data['pair_id']!=pair['pair_id']:parser.error(f'Pair mismatch in {task}')
            for key in ['status','mapping_status','qpi_nonzero_pixels','mapped_nonzero_pixels',
                        'mapped_nonzero_fraction','local_supported','local_windows']:
                entry[key]=data.get(key,'')
            for split in ['train','validation','heldout']:
                entry[f'{split}_tiles']=data.get('candidate_split_counts',{}).get(split,0)
            if (task/'tiles.tsv').exists():
                found,rows=read(task/'tiles.tsv')
                if fields is not None and fields!=found:parser.error('Tile schemas differ')
                fields=found
                if any(r['pair_id']!=pair['pair_id'] for r in rows):parser.error(f'Tile pair mismatch in {task}')
                tiles.extend(rows)
        elif (task/'failure.json').exists():
            entry.update(status='failed',message=json.loads((task/'failure.json').read_text())['error'])
        else:
            entry['message']='Task not finished or not started; partial outputs not included in combined tile manifests'
        coverage.append(entry)
    write(args.output_dir/'coverage_by_pair.tsv',list(coverage[0]) if coverage else ['pair_id','status'],coverage)
    if fields is None:
        fields=['sample_id','roi_id','pair_id','tile_id','x','y','width','height','split',
                'qpi_path','he_path','mask_path','mapping_status','qpi_nonzero_fraction',
                'he_valid_fraction','nearest_local_anchor_px','review_status','message']
    # Always replace manifests, even when empty, rather than leaving stale rows.
    write(args.output_dir/'tiles.tsv',fields,tiles)
    for split in ['train','validation','heldout']:
        write(args.output_dir/f'{split}.tsv',fields,
              [r for r in tiles if r['split']==split and r['he_path']])
    print(f'Inventoried {len(pairs)} pairs; combined {len(tiles)} tile records. Outputs remain unreviewed candidates.')
    return 1 if any(r['status'] in ['missing','failed'] or r['mapping_status']=='global_unresolved' for r in coverage) else 0


if __name__=='__main__':raise SystemExit(main())
