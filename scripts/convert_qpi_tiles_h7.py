#!/usr/bin/env python3
"""Mirror exported QPI tiles as H7 asinh contrast TIFFs.

Fit intensity parameters on deterministic training-only samples, then freeze
them for all splits. No registration, resizing, PNG output, or source writes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

SPLITS = ('train', 'validation', 'test')


def safe_id(value):
    if not value or value in ('.', '..') or Path(value).name != value or '\\' in value:
        raise ValueError(f'Unsafe identifier: {value!r}')


def load_rows(root):
    if not (root/'COMPLETE.json').is_file() or (root/'INCOMPLETE').exists():
        raise ValueError('Source tile export is incomplete')
    result, hashes, seen, sample_splits = {}, {}, set(), {}
    for split in SPLITS:
        path = root/f'{split}.tsv'
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline='') as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            fields = reader.fieldnames or []
            if not {'pair_id', 'tile_id'}.issubset(fields):
                raise ValueError(f'{path}: pair_id and tile_id columns are required')
            if 'contrast_path' in fields:
                raise ValueError('Expected source export manifests, not contrast manifests')
            records = []
            for row in reader:
                safe_id(row['pair_id']); safe_id(row['tile_id'])
                key = (row['pair_id'], row['tile_id'])
                if key in seen:
                    raise ValueError(f'Duplicate pair/tile identity: {key}')
                seen.add(key)
                if row.get('split', split) != split:
                    raise ValueError('Split column disagrees with manifest name')
                if row.get('sample_id'):
                    if sample_splits.setdefault(row['sample_id'], split) != split:
                        raise ValueError(f"Sample appears in multiple splits: {row['sample_id']}")
                folder = root/'qpi'/split/row['pair_id']
                if row.get('qpi_path'):
                    relative = Path(row['qpi_path'])
                    if relative.is_absolute():
                        raise ValueError('qpi_path must be relative to the source dataset')
                    source = root/relative
                else:
                    matches = [p for p in folder.glob(row['tile_id']+'.*')
                               if p.suffix.lower() in ('.tif', '.tiff')]
                    if len(matches) != 1:
                        raise ValueError(f'Expected one TIFF for {split}/{key}, found {len(matches)}')
                    source = matches[0]
                if (source.parent.resolve() != folder.resolve()
                        or source.stem != row['tile_id']
                        or source.suffix.lower() not in ('.tif', '.tiff')
                        or not source.resolve().is_relative_to((root/'qpi').resolve())
                        or not source.is_file()):
                    raise ValueError(f'QPI path does not match requested tile layout: {source}')
                records.append((row, source))
            # Detect unlisted TIFFs rather than silently leave some unconverted.
            listed = {p.resolve() for _, p in records}
            actual = {p.resolve() for p in (root/'qpi'/split).rglob('*')
                      if p.is_file() and p.suffix.lower() in ('.tif', '.tiff')}
            if listed != actual:
                raise ValueError(f'{split}: manifest and QPI TIFF tree disagree')
            result[split] = (fields, records)
    if not result['train'][1]:
        raise ValueError('Training split is empty; normalization cannot be fitted')
    return result, hashes


def read_tile(path, row):
    a = tifffile.imread(path)
    if a.ndim != 2 or a.dtype.kind not in 'uif' or not np.isfinite(a).all():
        raise ValueError(f'Expected finite numerical grayscale TIFF: {path}')
    if row.get('tile_size'):
        n = int(row['tile_size'])
        if a.shape != (n, n):
            raise ValueError(f'Tile size disagrees with manifest: {path}')
    return a


def fit_training(records, budget, low_percentile, high_percentile):
    if budget < len(records):
        raise ValueError('--sample-budget must be at least the training tile count')
    per_tile = max(1, budget//len(records))
    samples = []
    for row, path in records:
        a = read_tile(path, row)
        k = min(per_tile, a.size)
        indices = np.minimum(((np.arange(k)+.5)*a.size/k).astype(np.int64), a.size-1)
        samples.append(a.ravel()[indices].astype(np.float64))
    values = np.concatenate(samples)
    low, median, high = np.percentile(values, [low_percentile, 50, high_percentile])
    if high <= low:
        raise ValueError('Training data has a degenerate percentile interval')
    return dict(low=float(low), median=float(median), high=float(high),
                percentile_levels=[low_percentile, 50, high_percentile],
                sample_pixels=int(values.size),
                sampling='Equal deterministic midpoint samples per training tile; no held-out fitting')


def encode(a, fit, scale, bit_depth, invert):
    width = fit['high']-fit['low']
    denominator = width*scale
    lower = np.arcsinh((fit['low']-fit['median'])/denominator)
    upper = np.arcsinh((fit['high']-fit['median'])/denominator)
    transformed = np.arcsinh((a.astype(np.float64)-fit['median'])/denominator)
    normalized = np.clip((transformed-lower)/(upper-lower), 0, 1)
    if invert:
        normalized = 1-normalized
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    gray = np.rint(normalized*((1 << bit_depth)-1)).astype(dtype)
    return np.repeat(gray[..., None], 3, axis=2)


def source_signature(data):
    digest = hashlib.sha256()
    for split in SPLITS:
        for _, path in data[split][1]:
            stat = path.stat()
            digest.update(json.dumps([str(path), stat.st_size, stat.st_mtime_ns]).encode())
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def convert(args):
    root = args.paired_dir.resolve()
    out = root/'contrast'
    data, hashes = load_rows(root)
    signature = source_signature(data)
    fit = fit_training(data['train'][1], args.sample_budget,
                       args.low_percentile, args.high_percentile)
    config = dict(format_version=1, method='H7 signed asinh tone mapping',
                  source_dataset=str(root), manifest_sha256=hashes,
                  source_size_mtime_signature=signature, training_fit=fit,
                  asinh_scale=args.asinh_scale, inverted=args.invert, bit_depth=args.bit_depth,
                  sample_budget=args.sample_budget, output='Uncompressed lossless RGB TIFF; three identical channels',
                  formula='t=asinh((I-median)/((high-low)*scale)); map t(low)..t(high) to 0..1; clip; optionally invert; quantize',
                  limitation='Empirical contrast mapping, not calibrated phase reconstruction. '
                  'Unlike the single-crop experiment, one training-fitted mapping is shared by every tile and split.')
    if out.exists():
        if not args.resume:
            raise ValueError('contrast/ already exists; use --resume for the identical configuration')
        if json.loads((out/'export_config.json').read_text()) != config:
            raise ValueError('Resume configuration, normalization, or source inventory changed')
    else:
        out.mkdir()
        write_json(out/'export_config.json', config)
    (out/'INCOMPLETE').write_text('Use only when COMPLETE.json exists and INCOMPLETE is absent.\n')
    (out/'COMPLETE.json').unlink(missing_ok=True)
    stats = {}
    for split in SPLITS:
        (out/split).mkdir(exist_ok=True)
        fields, records = data[split]
        temp = out/f'{split}.tsv.partial'
        count = reused = below = above = pixels = 0
        with temp.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields+['contrast_path'], delimiter='\t')
            writer.writeheader()
            for row, source in records:
                a = read_tile(source, row)
                rgb = encode(a, fit, args.asinh_scale, args.bit_depth, args.invert)
                target = out/split/row['pair_id']/source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                valid = False
                if args.resume and target.is_file():
                    try:
                        old = tifffile.imread(target)
                        with tifffile.TiffFile(target) as t:
                            valid = (len(t.pages) == 1
                                     and t.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
                                     and old.dtype == rgb.dtype and np.array_equal(old, rgb))
                    except (OSError, ValueError, EOFError):
                        pass
                if valid:
                    reused += 1
                else:
                    partial = target.with_suffix(target.suffix+'.partial')
                    tifffile.imwrite(partial, rgb, photometric='rgb', metadata={'axes': 'YXS'})
                    partial.replace(target)
                # All image paths remain relative to the original dataset root.
                writer.writerow(dict(row, contrast_path=target.relative_to(root).as_posix()))
                below += int(np.count_nonzero(a < fit['low']))
                above += int(np.count_nonzero(a > fit['high']))
                pixels += a.size
                count += 1
                if count % args.log_every == 0:
                    print(f'{split}: {count}/{len(records)}', flush=True)
        temp.replace(out/f'{split}.tsv')
        stats[split] = dict(tiles=count, reused=reused, written=count-reused,
                            below_training_low_fraction=below/max(1,pixels),
                            above_training_high_fraction=above/max(1,pixels))
        print(f'{split}: {count} contrast TIFFs complete', flush=True)
    _, final_hashes = load_rows(root)
    if final_hashes != hashes or source_signature(data) != signature:
        raise ValueError('Source export changed during conversion')
    write_json(out/'COMPLETE.json', dict(statistics=stats))
    (out/'INCOMPLETE').unlink()
    print(f'H7 conversion complete: {out}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired-dir', type=Path, required=True)
    p.add_argument('--asinh-scale', type=float, default=.1)
    p.add_argument('--low-percentile', type=float, default=1.)
    p.add_argument('--high-percentile', type=float, default=99.)
    p.add_argument('--sample-budget', type=int, default=1000000)
    p.add_argument('--bit-depth', type=int, choices=[8,16], default=8)
    p.add_argument('--invert', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--log-every', type=int, default=500)
    args = p.parse_args()
    if (not np.isfinite(args.asinh_scale) or args.asinh_scale <= 0
            or not 0 <= args.low_percentile < 50 < args.high_percentile <= 100
            or min(args.sample_budget, args.log_every) < 1):
        p.error('Invalid scale, percentile interval, sample budget, or logging interval')
    try:
        convert(args)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
