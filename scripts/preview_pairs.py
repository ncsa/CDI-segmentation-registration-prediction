#!/usr/bin/env python3
"""Make paired TIFF overview sheets without resizing or modifying source files.

Dependencies: numpy, tifffile, Pillow, zarr; imagecodecs for compressed TIFFs.
Paths in the input manifest must be absolute. Series 0 is used, as in the manifest.
No registration, rotation, flipping, or physical-scale inference is performed.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile


def thumbnail(path, reduction, max_chunk_mb):
    """Read sparse samples from a pyramid, memory map, or chunked TIFF view."""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = series.axes
        dims = dict(zip(axes, series.shape))
        if not all(a in dims for a in "YX"):
            raise ValueError(f"Unsupported axes: {axes}")
        if any(n > 1 and a not in "YXCS" for a, n in zip(axes, series.shape)):
            raise ValueError(f"Unsupported image stack: {axes} {series.shape}")
        width, height = dims['X'], dims['Y']
        level_index = 0
        for index, level in enumerate(series.levels):
            ld = dict(zip(level.axes, level.shape))
            if width / ld['X'] <= reduction and height / ld['Y'] <= reduction:
                level_index = index
        level = series.levels[level_index]
        ld = dict(zip(level.axes, level.shape))
        sx = max(1, int(reduction / (width / ld['X'])))
        sy = max(1, int(reduction / (height / ld['Y'])))
        slices = tuple(slice(None, None, sy) if a == 'Y' else
                       slice(None, None, sx) if a == 'X' else
                       slice(None) if a in 'CS' else 0 for a in level.axes)
        kept_axes = ''.join(a for a in level.axes if a in 'YXCS')
        store = None
        try:
            if level_index == 0:
                try:
                    array = tifffile.memmap(path, series=0, mode='r')
                    reader = 'memory map'
                except (ValueError, OSError):
                    array = None
            else:
                array = None
            if array is None:
                import zarr
                store = tif.aszarr(series=0, level=level_index)
                array = zarr.open(store, mode='r')
                chunk_bytes = math.prod(array.chunks) * array.dtype.itemsize
                if chunk_bytes > max_chunk_mb * 1024 ** 2:
                    raise ValueError(f"TIFF chunk requires {chunk_bytes / 1024**2:.1f} MiB; "
                                     f"exceeds --max-chunk-mb={max_chunk_mb}. No full-image fallback attempted")
                reader = 'chunked TIFF'
            sampled = np.array(array[slices], copy=True)
        finally:
            if store is not None:
                store.close()
        # Convert CYX / YXS etc. into a conventional image array.
        channel_axes = [i for i, a in enumerate(kept_axes) if a in 'CS']
        order = [kept_axes.index('Y'), kept_axes.index('X')] + channel_axes
        sampled = sampled.transpose(order)
        if sampled.ndim > 2:
            sampled = sampled.reshape(sampled.shape[0], sampled.shape[1], -1)
            if sampled.shape[2] == 1:
                sampled = sampled[:, :, 0]
            elif sampled.shape[2] != 3:
                raise ValueError(f"Expected 1 or 3 channels, got {sampled.shape[2]}")
        target = (max(1, round(width / reduction)), max(1, round(height / reduction)))
        return sampled, target, width, height, level_index, reader


def display_image(array, target, modality):
    if modality == 'qpi':
        if array.ndim != 2:
            raise ValueError('QPI must be single-channel')
        finite = np.isfinite(array)
        if not finite.any():
            raise ValueError('QPI has no finite values')
        low, high = np.percentile(array[finite], [1, 99])
        scaled = np.zeros(array.shape, dtype=np.uint8)
        if high > low:
            values = np.nan_to_num(array.astype(np.float32), nan=float(low),
                                   posinf=float(high), neginf=float(low))
            scaled = (np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        note = f'QPI display stretch: p1={low:.4g}, p99={high:.4g}'
        image = Image.fromarray(scaled).convert('RGB')
    else:
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError('H&E preview expects 3-channel uint8 RGB; no automatic color conversion')
        image = Image.fromarray(array)
        note = 'H&E: original RGB values'
    return image.resize(target, Image.Resampling.LANCZOS), note


def grid_panel(image, width, height):
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    w, h = panel.size
    for i in range(1, 4):
        x, y = round((w-1)*i/4), round((h-1)*i/4)
        draw.line((x, 0, x, h-1), fill='cyan', width=1)
        draw.line((0, y, w-1, y), fill='cyan', width=1)
        draw.text((x+2, 4), f'x={round((width-1)*i/4)}', fill='yellow', stroke_width=1, stroke_fill='black')
        draw.text((4, y+2), f'y={round((height-1)*i/4)}', fill='yellow', stroke_width=1, stroke_fill='black')
    for xy, label, anchor in [((4, 4), 'TL (0,0)', 'la'), ((w-4, 4), f'TR ({width-1},0)', 'ra'),
                              ((4, h-4), f'BL (0,{height-1})', 'ld'),
                              ((w-4, h-4), f'BR ({width-1},{height-1})', 'rd')]:
        draw.text(xy, label, fill='yellow', anchor=anchor, stroke_width=1, stroke_fill='black')
    return panel


def make_sheet(pair_id, images, metadata, reduction):
    col = max(image.width for image in images.values()) + 32
    row_height = max(image.height for image in images.values()) + 65
    sheet = Image.new('RGB', (col*2, row_height*2+90), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 10), pair_id, fill='black')
    draw.text((16, 30), f'Both images: 1 preview pixel ~ {reduction:.3f} original pixels; physical scale unknown/unverified.', fill='black')
    draw.text((16, 50), 'Independent image origins. Grid coordinates do not establish correspondence. Sources unchanged.', fill='black')
    for index, mod in enumerate(('qpi', 'he')):
        image = images[mod]
        meta = metadata[mod]
        x = index*col+16
        for row in (0, 1):
            y = 90+row*row_height
            draw.text((x, y), f'{mod.upper()} {meta["width"]} x {meta["height"]} | ' + ('overview' if row == 0 else 'original-pixel coordinate guide'), fill='black')
            draw.text((x, y+18), meta['display_note'], fill='black')
            panel = image if row == 0 else grid_panel(image, meta['width'], meta['height'])
            sheet.paste(panel, (x, y+42))
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--max-side', type=int, default=1600, help='Maximum thumbnail side (default 1600)')
    parser.add_argument('--max-chunk-mb', type=int, default=512, help='Maximum decoded TIFF chunk size in MiB')
    parser.add_argument('--pair-id', action='append', help='Only preview this pair; may be repeated')
    args = parser.parse_args()
    if args.max_side < 128 or args.max_chunk_mb < 1:
        parser.error('--max-side must be >=128 and --max-chunk-mb must be >=1')
    with args.manifest.open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if not {'pair_id', 'qpi_path', 'he_path'}.issubset(reader.fieldnames or []):
            parser.error('manifest requires pair_id, qpi_path, he_path')
        pairs = list(reader)
    ids = [p['pair_id'] for p in pairs]
    if len(ids) != len(set(ids)):
        parser.error('duplicate pair_id in manifest')
    if args.pair_id:
        missing = set(args.pair_id) - set(ids)
        if missing:
            parser.error(f'unknown pair IDs: {sorted(missing)}')
        pairs = [p for p in pairs if p['pair_id'] in args.pair_id]
    output = args.output_dir.resolve()
    if not output.is_dir():
        parser.error(f'Output directory does not exist: {output}; create it before running')
    results = []
    for pair in pairs:
        result = dict(pair_id=pair['pair_id'], status='error', sheet_path='', qpi_thumbnail='',
                      he_thumbnail='', reduction='', qpi_reader='', he_reader='', message='')
        try:
            paths = {mod: Path(pair[f'{mod}_path']) for mod in ('qpi', 'he')}
            if any(not p.is_absolute() for p in paths.values()):
                raise ValueError('Manifest image paths must be absolute')
            dimensions = []
            for path in paths.values():
                with tifffile.TiffFile(path) as tif:
                    dims = dict(zip(tif.series[0].axes, tif.series[0].shape))
                    dimensions.extend([dims['X'], dims['Y']])
            reduction = max(1., max(dimensions)/args.max_side)
            images, metadata = {}, {}
            for mod, path in paths.items():
                array, target, width, height, level, method = thumbnail(path, reduction, args.max_chunk_mb)
                images[mod], note = display_image(array, target, mod)
                metadata[mod] = dict(width=width, height=height, display_note=note)
                result[f'{mod}_reader'] = f'{method}; pyramid level {level}'
            safe_id = re.sub(r'[^A-Za-z0-9_.-]', '_', pair['pair_id'])
            # Include manifest position to prevent sanitized-name collisions.
            prefix = f'{ids.index(pair["pair_id"])+1:03d}_{safe_id}'
            for mod, image in images.items():
                path = output / f'{prefix}_{mod}.png'
                image.save(path)
                result[f'{mod}_thumbnail'] = str(path)
            sheet_path = output / f'{prefix}_overview.jpg'
            make_sheet(pair['pair_id'], images, metadata, reduction).save(sheet_path, quality=92)
            result.update(status='ok', sheet_path=str(sheet_path), reduction=reduction)
            print(f'OK {pair["pair_id"]}', flush=True)
        except Exception as exc:
            result['message'] = f'{type(exc).__name__}: {exc}'
            print(f'ERROR {pair["pair_id"]}: {exc}', file=sys.stderr, flush=True)
        results.append(result)
        # Persist progress after every pair so interrupted jobs retain an index.
        with (output / 'preview_index.tsv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result), delimiter='\t')
            writer.writeheader()
            writer.writerows(results)
    if not pairs:
        print('No pairs selected', file=sys.stderr)
        return 1
    errors = sum(r['status'] != 'ok' for r in results)
    print(f'{len(results)-errors}/{len(results)} previews created in {output}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
