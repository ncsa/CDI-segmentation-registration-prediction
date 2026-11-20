#!/usr/bin/env python3
"""Coarse affine H&E-to-QPI registration with palom; original TIFFs are read-only.

Run in the pinned palom environment described in PALOM_SETUP.md.
Output directory must already exist. Default is QC only; --write-images enables
full-resolution tiled RGB H&E and geometric/support overlap masks on the QPI grid.
The overlap mask excludes zero-valued mosaic padding, NOT glass/background tissue.
"""
import argparse
import contextlib
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

import cv2
import dask.array as da
import numpy as np
from PIL import Image, ImageDraw
import tifffile
import zarr
from skimage.transform import AffineTransform
from palom import register, block_affine

from preview_pairs import display_image


@contextlib.contextmanager
def open_image(path):
    """Lazy series-0 TIFF, normalized to CYX, without palom's scale assumptions."""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        store = series.aszarr()
        try:
            array = da.from_zarr(zarr.open(store, mode='r'))
            axes = series.axes
            for index in range(len(axes)-1, -1, -1):
                if axes[index] not in 'YXCS':
                    if array.shape[index] != 1:
                        raise ValueError(f'Unsupported stack axis {axes}')
                    array = da.take(array, 0, axis=index)
                    axes = axes[:index] + axes[index+1:]
            channels = [i for i, a in enumerate(axes) if a in 'CS']
            array = array.transpose(channels + [axes.index('Y'), axes.index('X')])
            array = array.reshape((-1, array.shape[-2], array.shape[-1]))
            yield array
        finally:
            store.close()


def estimate(qpi_thumb, he_thumb, qpi_factor, he_factor, keypoints, min_inliers):
    """palom ensemble matcher returns failure explicitly, avoiding identity fallback."""
    matrix, mask = register.ensambled_match(
        qpi_thumb, he_thumb, n_keypoints=keypoints, return_match_mask=True,
        auto_mask=False, plot_match_result=False)
    count = int(np.count_nonzero(mask)) if mask is not None else 0
    if matrix is None or count < min_inliers:
        raise ValueError(f'Insufficient affine matches: {count} inliers; need {min_inliers}')
    coarse = np.vstack([matrix, [0, 0, 1]])
    # Exact per-axis scale and pixel-center offset for resized thumbnail coordinates.
    def thumb_to_full(factor):
        sy = sx = factor
        return np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    qscale = thumb_to_full(qpi_factor)
    hscale = thumb_to_full(he_factor)
    full = qscale @ coarse @ np.linalg.inv(hscale)
    singular = np.linalg.svd(full[:2, :2], compute_uv=False)
    if not np.isfinite(full).all() or min(singular) < .05 or max(singular) > 20:
        raise ValueError('Degenerate or extreme affine transform; inspect pair manually')
    return full, coarse, count, int(mask.size)


def warp_block(source, matrix, y, x, height, width, is_mask=False):
    return block_affine.block_affine((y, x), (height, width),
                                     AffineTransform(matrix=matrix), source, is_mask=is_mask)


def qc_sheet(qpi, he, matrix, path):
    h, w = qpi.shape
    aligned = cv2.warpAffine(he, matrix[:2], (w, h))
    qrgb = np.repeat(qpi[:, :, None], 3, axis=2)
    overlay = cv2.addWeighted(qrgb, .5, aligned, .5, 0)
    yy, xx = np.indices((h, w))
    check = ((yy // max(1, h//8) + xx // max(1, w//8)) % 2).astype(bool)
    checker = np.where(check[:, :, None], qrgb, aligned)
    sheet = Image.new('RGB', (2*w, 2*(h+32)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (title, array) in enumerate([
        ('Fixed QPI (display contrast only)', qrgb), ('Affine H&E on QPI grid', aligned),
        ('50/50 overlay', overlay), ('Checkerboard: QPI / registered H&E', checker)]):
        x, y = (i % 2)*w, (i // 2)*(h+32)
        draw.text((x+8, y+8), title, fill='black')
        sheet.paste(Image.fromarray(array), (x, y+32))
    sheet.save(path, quality=92)


def detail_sheet(qpi, he, matrix, path, size=512):
    """Five fixed spatial locations; these may include background. No clinical labels."""
    h, w = qpi.shape[-2:]
    size = min(size, h, w)
    sheet = Image.new('RGB', (2*size, 5*(size+30)), 'white')
    draw = ImageDraw.Draw(sheet)
    locations = [(.25, .25), (.25, .75), (.5, .5), (.75, .25), (.75, .75)]
    for i, (fy, fx) in enumerate(locations):
        y = min(h-size, max(0, round(h*fy-size/2)))
        x = min(w-size, max(0, round(w*fx-size/2)))
        q = qpi[0, y:y+size, x:x+size].compute(scheduler='synchronous')
        rgb = np.stack([warp_block(he[c], matrix, y, x, size, size) for c in range(3)], axis=-1)
        qi, _ = display_image(q, (size, size), 'qpi')
        top = i*(size+30)
        draw.text((5, top+6), f'QPI x={x}, y={y}; {size}x{size} original pixels', fill='black')
        draw.text((size+5, top+6), 'H&E at same QPI coordinates', fill='black')
        sheet.paste(qi, (0, top+30))
        sheet.paste(Image.fromarray(rgb), (size, top+30))
    sheet.save(path, quality=92)


def write_registered(qpi, he, matrix, he_path, mask_path, tile):
    h, w = qpi.shape[-2:]
    support = da.any(he != 0, axis=0).astype('uint8')

    def tiles(mask=False):
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                bh, bw = min(tile, h-y), min(tile, w-x)
                if mask:
                    # Warp source support linearly and require full interpolation support.
                    valid = warp_block(support.astype('float32'), matrix, y, x, bh, bw) >= .999
                    valid &= qpi[0, y:y+bh, x:x+bw].compute(scheduler='synchronous') != 0
                    array = np.zeros((tile, tile), dtype='uint8')
                    array[:bh, :bw] = valid.astype('uint8')
                else:
                    array = np.zeros((tile, tile, 3), dtype='uint8')
                    array[:bh, :bw] = np.stack([
                        warp_block(he[c], matrix, y, x, bh, bw) for c in range(3)], axis=-1)
                yield array
    common = dict(bigtiff=True, tile=(tile, tile), compression='deflate',
                  resolutionunit='NONE', metadata={'axes': 'YXS'}, maxworkers=1)
    tifffile.imwrite(he_path, data=tiles(), shape=(h, w, 3), dtype='uint8',
                     photometric='rgb', **common)
    common['metadata'] = {'axes': 'YX', 'description': '1=nonzero QPI and fully supported nonzero HE mosaic; not a tissue mask'}
    tifffile.imwrite(mask_path, data=tiles(True), shape=(h, w), dtype='uint8',
                     photometric='minisblack', **common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pair-id', action='append', help='Repeat to select multiple pairs; default all')
    parser.add_argument('--thumbnail-size', type=int, default=2000)
    parser.add_argument('--keypoints', type=int, default=8000)
    parser.add_argument('--min-inliers', type=int, default=12)
    parser.add_argument('--tile-size', type=int, default=512)
    parser.add_argument('--write-images', action='store_true', help='Write full-resolution outputs as well as QC')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if not args.output_dir.is_dir():
        parser.error('Output directory must exist; create it with mkdir -p in Bash')
    if args.thumbnail_size < 256 or args.keypoints < 100 or args.min_inliers < 3:
        parser.error('thumbnail-size >=256, keypoints >=100, min-inliers >=3 required')
    if args.tile_size < 16 or args.tile_size % 16:
        parser.error('tile-size must be a positive multiple of 16')
    output = args.output_dir.resolve()
    with args.manifest.open() as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if not {'pair_id', 'sample_id', 'roi_id', 'qpi_path', 'he_path'} <= set(reader.fieldnames or []):
            parser.error('Manifest lacks required pairing columns')
        rows = list(reader)
    ids = [r['pair_id'] for r in rows]
    if len(ids) != len(set(ids)):
        parser.error('Duplicate pair IDs')
    if args.pair_id:
        if set(args.pair_id)-set(ids):
            parser.error('Unknown requested pair ID')
        rows = [r for r in rows if r['pair_id'] in args.pair_id]
    results = []
    for row in rows:
        result = {key: row[key] for key in ('sample_id', 'roi_id', 'pair_id', 'qpi_path')}
        result.update(source_he_path=row['he_path'], registered_he_path='', overlap_mask_path='',
                      transform_path='', qc_path='', details_path='', width='', height='',
                      status='failed', review_status='unreviewed', message='')
        try:
            qpath, hpath = Path(row['qpi_path']), Path(row['he_path'])
            if not qpath.is_absolute() or not hpath.is_absolute():
                raise ValueError('Source paths must be absolute')
            prefix = f'{ids.index(row["pair_id"])+1:03d}_' + re.sub(r'[^A-Za-z0-9_.-]', '_', row['pair_id'])
            files = {key: output / f'{prefix}_{suffix}' for key, suffix in
                     [('transform', 'transform.json'), ('qc', 'registration.jpg'),
                      ('details', 'details.jpg'), ('he', 'HE_registered.tif'), ('mask', 'overlap_mask.tif')]}
            if not args.overwrite and any(p.exists() for p in files.values()):
                raise FileExistsError('Pair outputs already exist; use another output directory or --overwrite')
            with open_image(qpath) as qpi, open_image(hpath) as he:
                if qpi.shape[0] != 1 or he.shape[0] != 3 or he.dtype != np.uint8:
                    raise ValueError('Expected single-channel QPI and uint8 RGB H&E')
                result.update(width=qpi.shape[2], height=qpi.shape[1])
                images, factors = {}, {}
                for mod, path, source in [('qpi', qpath, qpi), ('he', hpath, he)]:
                    factor = max(1, math.ceil(max(source.shape[-2:])/args.thumbnail_size))
                    factors[mod] = factor
                    # Mean pooling gives a known pixel-center transform and avoids
                    # aliasing on the fine QPI texture. Read chunks synchronously.
                    reduced = da.coarsen(np.mean, source.rechunk((1, 1024, 1024)),
                                         {1: factor, 2: factor}, trim_excess=True)
                    array = reduced.compute(scheduler='synchronous')
                    array = array[0] if mod == 'qpi' else array.transpose(1, 2, 0).clip(0, 255).astype('uint8')
                    target = (array.shape[1], array.shape[0])
                    images[mod], _ = display_image(array, target, mod)
                qthumb = np.asarray(images['qpi'])[:, :, 0]
                hthumb = np.asarray(images['he'])
                cv2.setRNGSeed(0)
                matrix, coarse, inliers, matches = estimate(qthumb, hthumb[:, :, 1],
                    factors['qpi'], factors['he'], args.keypoints, args.min_inliers)
                info = dict(model='global_affine_only', direction='HE_xy_to_QPI_xy',
                            matrix=matrix.tolist(), thumbnail_matrix=coarse.tolist(),
                            inliers=inliers, candidate_matches=matches,
                            qpi_shape_yx=list(qpi.shape[-2:]), he_shape_yx=list(he.shape[-2:]),
                            physical_pixel_size_um=None, review_status='unreviewed',
                            thumbnail_mean_pool_factors=factors,
                            registration_channel='HE green; QPI percentile display stretch',
                            versions={p: importlib.metadata.version(p) for p in ['palom', 'numpy', 'tifffile', 'zarr']})
                files['transform'].write_text(json.dumps(info, indent=2)+'\n')
                qc_sheet(qthumb, hthumb, coarse, files['qc'])
                detail_sheet(qpi, he, matrix, files['details'])
                result.update(transform_path=str(files['transform']), qc_path=str(files['qc']),
                              details_path=str(files['details']))
                if args.write_images:
                    write_registered(qpi, he, matrix, files['he'], files['mask'], args.tile_size)
                    result.update(registered_he_path=str(files['he']), overlap_mask_path=str(files['mask']))
                result['status'] = 'written' if args.write_images else 'qc_only'
                result['message'] = f'{inliers}/{matches} affine inliers; inspect QC before training'
            print(f'{row["pair_id"]}: {result["status"]}; {result["message"]}', flush=True)
        except Exception as exc:
            result['message'] = f'{type(exc).__name__}: {exc}'
            print(f'{row["pair_id"]}: FAILED: {exc}', file=sys.stderr, flush=True)
        results.append(result)
        with (output / 'registration_manifest.tsv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result), delimiter='\t')
            writer.writeheader()
            writer.writerows(results)
    return 1 if not results or any(r['status'] == 'failed' for r in results) else 0


if __name__ == '__main__':
    sys.exit(main())
