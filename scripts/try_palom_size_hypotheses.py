#!/usr/bin/env python3
"""Estimate affine transforms for scaled centers or native sliding-window searches."""
import argparse
import csv
import contextlib
import os
import json
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import dask.array as da
import zarr
from PIL import Image, ImageDraw
from palom import register
import numpy as np
import tifffile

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


def estimate(qpi_thumb, he_thumb, qpi_factor, he_factor, keypoints):
    """Return the fitted transform and diagnostics without alignment acceptance tests."""
    matrix, mask = register.ensambled_match(
        qpi_thumb, he_thumb, n_keypoints=keypoints, return_match_mask=True,
        auto_mask=False, plot_match_result=False)
    count = int(np.count_nonzero(mask)) if mask is not None else 0
    if matrix is None:
        raise ValueError('Palom returned no transform')
    coarse = np.vstack([matrix, [0, 0, 1]])
    # Exact per-axis scale and pixel-center offset for resized thumbnail coordinates.
    def thumb_to_full(factor):
        sy = sx = factor
        return np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    qscale = thumb_to_full(qpi_factor)
    hscale = thumb_to_full(he_factor)
    full = qscale @ coarse @ np.linalg.inv(hscale)
    if not np.isfinite(full).all():
        raise ValueError('Palom returned nonfinite transform coefficients')
    return full, coarse, count, int(mask.size)



def qc_sheet(qpi, he, path, checker_divisions=4):
    """Four before panels; H&E is oriented but no fitted affine warp is applied."""
    h, w = qpi.shape
    qrgb = np.repeat(qpi[:, :, None], 3, axis=2)
    yy, xx = np.indices((h, w))
    check = ((yy // max(1, h//checker_divisions) +
              xx // max(1, w//checker_divisions)) % 2).astype(bool)
    checker = np.where(check[:, :, None], qrgb, he)
    overlay = cv2.addWeighted(qrgb, .5, he, .5, 0)
    sheet = Image.new('RGB', (2*w, 2*(h+32)), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, (title, array) in enumerate([
        ('QPI (display contrast only)', qrgb),
        ('H&E (rotation hypothesis; before affine)', he),
        ('50/50 overlay (before affine)', overlay),
        ('Checkerboard (before affine)', checker),
    ]):
        x, y = (index % 2)*w, (index // 2)*(h+32)
        draw.text((x+8, y+8), title, fill='black')
        sheet.paste(Image.fromarray(array), (x, y+32))
    sheet.save(path, quality=92, subsampling=0)



def qpi_display(raw, bounds=None):
    valid = np.isfinite(raw) & (raw != 0)
    if bounds is None:
        bounds = np.percentile(raw[valid], [1, 99]) if valid.any() else [0, 1]
    low, high = map(float, bounds)
    if high <= low:
        high = low+1
    scaled = (np.clip((np.nan_to_num(raw.astype('float32'), nan=low)-low)/(high-low), 0, 1)*255).astype('uint8')
    # Contrast enhancement is display-only; zeros remain identifiable as padding.
    enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(scaled)
    enhanced[~valid] = 0
    return Image.fromarray(enhanced).convert('RGB'), [low, high]




def resize_map(source_yx, target_yx):
    """Original -> resized pixel centers, OpenCV convention."""
    sy, sx = np.asarray(target_yx, dtype=float) / source_yx
    return np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])


def center_tile(array, size):
    h, w = array.shape[-2:]
    if min(h, w) < size:
        raise ValueError(f'Image {w}x{h} cannot supply an unscaled {size}x{size} center tile')
    y, x = (h-size)//2, (w-size)//2
    raw = array[:, y:y+size, x:x+size].compute(scheduler='synchronous')
    transform = np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]])
    return raw, transform, [x, y]


def rotation_summary(matrix):
    linear = matrix[:2, :2]
    u, singular, vt = np.linalg.svd(linear)
    rotation = u @ vt
    reflected = bool(np.linalg.det(rotation) < 0)
    return dict(rotation_degrees=None if reflected else float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
                reflected=reflected, principal_scales=singular.tolist(),
                translation_xy=matrix[:2, 2].tolist())


def save_qc(q, h, path, checker_divisions=4):
    target = [min(q.shape[0], 1200), min(q.shape[1], 1200)]
    qc_sheet(cv2.resize(q, tuple(target[::-1]), interpolation=cv2.INTER_AREA),
             cv2.resize(h, tuple(target[::-1]), interpolation=cv2.INTER_AREA),
             path, checker_divisions)


def quarter_turn_map(shape_yx, degrees):
    """Unrotated -> np.rot90 crop pixel centers, with no interpolation."""
    h, w = shape_yx
    matrices = {
        0: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        90: [[0, 1, 0], [-1, 0, w-1], [0, 0, 1]],
        180: [[-1, 0, w-1], [0, -1, h-1], [0, 0, 1]],
        270: [[0, -1, h-1], [1, 0, 0], [0, 0, 1]],
    }
    return np.asarray(matrices[degrees], dtype=float)


def search_windows(shape_yx, size, stride):
    """Row-major native windows; include the far edges when stride does not divide."""
    axes = []
    for length in shape_yx:
        if length < size:
            raise ValueError('Search image is smaller than the center tile')
        positions = list(range(0, length-size+1, stride))
        if positions[-1] != length-size:
            positions.append(length-size)
        axes.append(positions)
    return [(y, x) for y in axes[0] for x in axes[1]]


def piece_mapping(working, maps, small, arrays):
    """Map the center piece into the other original image, including crop origins."""
    other = 'he' if small == 'qpi' else 'qpi'
    relative = np.linalg.inv(working) if small == 'qpi' else working
    to_original = np.linalg.inv(maps[other]) @ relative
    h, w = arrays[small].shape[:2]
    points = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, h-1, 1], [0, h-1, 1],
                       [(w-1)/2, (h-1)/2, 1.]]).T
    mapped = (to_original @ points)[:2].T
    center_input = (np.linalg.inv(maps[small]) @ points[:, -1])[:2]
    return dict(source_modality=small, destination_modality=other,
                piece_to_other_original_xy=to_original.tolist(),
                mapped_corners_xy=mapped[:4].tolist(), mapped_center_xy=mapped[4].tolist(),
                source_center_original_xy=center_input.tolist(),
                center_coordinate_difference_xy=(mapped[4]-center_input).tolist(),
                transform_summary=rotation_summary(relative))


def run_experiment(qpi, he, mode, args, prefix):
    shapes = {'qpi': list(qpi.shape[-2:]), 'he': list(he.shape[-2:])}
    metadata = dict(experiment=mode, qpi_path=str(args.qpi_file), he_path=str(args.he_file),
                    original_shapes_yx=shapes, review_status='unreviewed',
                    model='Palom global affine; rotation is polar decomposition, not a rigid-only fit')
    if mode in ('scale', 'scale_center'):
        big = max(shapes, key=lambda key: int(np.prod(shapes[key])))
        small = 'he' if big == 'qpi' else 'qpi'
        target = shapes[big]
        reduction = max(1., max(target)/args.match_size)
        work_yx = [max(1, round(v/reduction)) for v in target]
        if mode == 'scale_center' and min(target) < args.crop_size:
            raise ValueError('Equal-size images cannot supply the requested center tile')
        arrays, maps = {}, {}
        for name, source in [('qpi', qpi), ('he', he)]:
            raw = source.compute(scheduler='synchronous')
            raw = raw[0] if name == 'qpi' else raw.transpose(1, 2, 0).copy()
            if name == small:
                raw = cv2.resize(raw, tuple(target[::-1]), interpolation=cv2.INTER_LINEAR)
            if mode == 'scale_center':
                y, x = [(v-args.crop_size)//2 for v in target]
                tile = raw[y:y+args.crop_size, x:x+args.crop_size].copy()
                del raw
                arrays[name] = np.asarray(qpi_display(tile)[0]) if name == 'qpi' else tile
                crop_map = np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]])
                maps[name] = crop_map @ resize_map(shapes[name], target)
            else:
                reduced = cv2.resize(raw, tuple(work_yx[::-1]), interpolation=cv2.INTER_AREA)
                del raw
                arrays[name] = np.asarray(qpi_display(reduced)[0]) if name == 'qpi' else reduced
                maps[name] = resize_map(target, work_yx) @ resize_map(shapes[name], target)
        metadata.update(larger_by_pixel_area=big, resized_image=small,
                        requested_target_shape_yx=target, working_shape_yx=work_yx,
                        smaller_original_to_target=resize_map(shapes[small], target).tolist(),
                        note='Smaller image is resized at full resolution in memory. Palom matches reduced copies of the equal-size images. Aspect ratio may change.')
        if mode == 'scale_center':
            metadata.update(crop_size=args.crop_size, crop_origins_xy={k: [x, y] for k in shapes},
                            working_shape_yx=[args.crop_size, args.crop_size],
                            note='After equal-size scaling, align center tiles at native scaled-grid resolution; no further resizing for matching.')
    else:
        sources = {'qpi': qpi, 'he': he}
        small = args.small_modality
        large = 'he' if small == 'qpi' else 'qpi'
        large_shape = shapes[large]
        search_yx = [min(args.search_size, v) if args.search_size else v for v in large_shape]
        search_origin = [(v-n)//2 for v, n in zip(large_shape, search_yx)]
        windows = search_windows(search_yx, args.crop_size, args.stride)
        if args.task_index is None or not 0 <= args.task_index < len(windows):
            raise ValueError(f'--task-index must be in 0..{len(windows)-1}')
        wy, wx = windows[args.task_index]
        arrays, maps, origins = {}, {}, {}
        for name, source in sources.items():
            if name == small:
                raw, maps[name], origins[name] = center_tile(source, args.crop_size)
            else:
                y, x = search_origin[0]+wy, search_origin[1]+wx
                raw = source[:, y:y+args.crop_size, x:x+args.crop_size].compute(scheduler='synchronous')
                origins[name] = [x, y]
                maps[name] = np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]])
            tile = raw[0] if name == 'qpi' else raw.transpose(1, 2, 0)
            arrays[name] = np.asarray(qpi_display(tile)[0]) if name == 'qpi' else tile
        metadata.update(small_modality=small, search_modality=large,
                        crop_size=args.crop_size, crop_origins_xy=origins,
                        search_origin_xy=search_origin[::-1], search_shape_yx=search_yx,
                        window_origin_in_search_xy=[wx, wy], stride=args.stride,
                        task_index=args.task_index, task_count=len(windows),
                        note='Native pixels; no input resizing. Each task reports a candidate transform, not alignment validity.')
    q = arrays['qpi'][:, :, 0]
    h = arrays['he']
    rotation = args.rotation if mode == 'search' else 0
    # Save one unrotated H&E crop for the entire search task.
    if mode != 'search' or args.rotation == args.rotations[0]:
        he_name = 'search_he_crop.jpg' if mode == 'search' else f'{mode}_he_crop.jpg'
        Image.fromarray(h).save(args.output_dir/he_name, quality=92, subsampling=0)
    rotation_map = quarter_turn_map(h.shape[:2], rotation)
    h = np.ascontiguousarray(np.rot90(h, rotation//90))
    arrays['he'] = h
    maps['he'] = rotation_map @ maps['he']
    metadata.update(he_rotation_ccw_degrees=rotation,
                    he_crop_to_rotated_crop_xy=rotation_map.tolist(),
                    checker_divisions=args.checker_divisions)
    # Save inputs even when matching fails.
    save_qc(q, h, str(prefix)+'_before.jpg', args.checker_divisions)
    metadata['original_to_working_xy'] = {k: v.tolist() for k, v in maps.items()}
    try:
        cv2.setRNGSeed(0)
        working, _, inliers, matches = estimate(q, h[:, :, 1], 1, 1, args.keypoints)
        original = np.linalg.inv(maps['qpi']) @ working @ maps['he']
        metadata.update(status='transform_estimated', direction='original_HE_xy_to_original_QPI_xy',
                        matrix=original.tolist(), working_HE_to_QPI=working.tolist(),
                        working_transform_summary=rotation_summary(working),
                        original_transform_summary=rotation_summary(original),
                        inliers=inliers, candidate_matches=matches)
        metadata['piece_mapping'] = piece_mapping(working, maps,
                                                          args.small_modality if mode == 'search' else 'he',
                                                          arrays)
    except Exception as exc:
        metadata.update(status='calculation_error', message=f'{type(exc).__name__}: {exc}')
    metadata['before_qc_file'] = str(prefix.name)+'_before.jpg'
    metadata['after_qc_file'] = None
    metadata['he_crop_file'] = 'search_he_crop.jpg' if mode == 'search' else f'{mode}_he_crop.jpg'
    Path(str(prefix)+'_result.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True,
                        help='Complete QPI TIFF path, assembled by the calling shell')
    parser.add_argument('--he-file', type=Path, required=True,
                        help='Complete H&E TIFF path, assembled by the calling shell')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--experiment', choices=['scale', 'scale_center', 'search'], default='scale')
    parser.add_argument('--match-size', type=int, default=2000, help='Maximum whole-image working dimension; center tiles are never reduced')
    parser.add_argument('--crop-size', type=int, default=8192)
    parser.add_argument('--keypoints', type=int, default=8000)
    parser.add_argument('--small-modality', choices=['qpi', 'he'], default='qpi')
    parser.add_argument('--search-size', type=int, default=0, help='0 scans the whole other slide; positive values select a centered search crop')
    parser.add_argument('--stride', type=int, default=1024)
    parser.add_argument('--checker-divisions', type=int, default=4, help='Checker cells per QC side; 4 doubles the previous block side')
    parser.add_argument('--rotations', type=int, nargs='+', choices=[0, 90, 180, 270], default=[0, 90, 180, 270], help='Counterclockwise H&E rotations per search task')
    parser.add_argument('--task-index', type=int, help='Zero-based sliding window index (search only)')
    parser.add_argument('--list-windows', action='store_true', help='Print search task inventory and exit')
    args = parser.parse_args()
    if not args.output_dir.is_dir():
        parser.error('Create the output directory first')
    if min(args.match_size, args.crop_size) < 32 or args.keypoints < 100 or args.stride <= 0 or args.search_size < 0 or (args.search_size and args.search_size < args.crop_size) or args.checker_divisions < 1 or args.stride > args.crop_size:
        parser.error('Sizes >=32, keypoints >=100, search-size = 0 or >= crop-size, checker-divisions >=1, and 0 < stride <= crop-size required')
    for name, path in [('QPI', args.qpi_file), ('H&E', args.he_file)]:
        if not path.is_file():
            parser.error(f'{name} input file does not exist: {path}')
    if args.list_windows:
        path = args.he_file if args.small_modality == 'qpi' else args.qpi_file
        with open_image(path) as image:
            shape = [min(args.search_size, v) if args.search_size else v for v in image.shape[-2:]]
        for index, (y, x) in enumerate(search_windows(shape, args.crop_size, args.stride)):
            print(f'{index}\t{x}\t{y}')
        return 0
    if args.experiment == 'search' and args.task_index is None:
        parser.error('--experiment search requires --task-index')
    modes = ['scale', 'scale_center'] if args.experiment == 'scale' else [args.experiment]
    # Refuse reuse before writing anything, preserving previous run inventories.
    if any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty; choose a new directory')
    results = []
    comparisons = [(mode, rotation) for mode in modes
                   for rotation in (list(dict.fromkeys(args.rotations)) if mode == 'search' else [0])]
    for mode, rotation in comparisons:
        args.rotation = rotation
        prefix = args.output_dir / (f'search_rot{rotation:03d}' if mode == 'search' else mode)
        try:
            with open_image(args.qpi_file) as qpi, open_image(args.he_file) as he:
                if qpi.shape[0] != 1 or he.shape[0] != 3 or he.dtype != np.uint8:
                    raise ValueError('Expected single-channel QPI and uint8 RGB H&E')
                result = run_experiment(qpi, he, mode, args, prefix)
        except Exception as exc:
            result = dict(status='calculation_error', message=f'{type(exc).__name__}: {exc}')
            Path(str(prefix)+'_result.json').write_text(json.dumps(result, indent=2)+'\n')
        results.append(dict(qpi_path=str(args.qpi_file), he_path=str(args.he_file), experiment=mode, he_rotation_ccw_degrees=rotation, status=result['status'],
                            result_path=str(prefix)+'_result.json', message=result.get('message', 'Transform estimate only; no validity judgment')))
        summary = result.get('original_transform_summary', {})
        mapping = result.get('piece_mapping', {})
        results[-1].update(
            translation_x=summary.get('translation_xy', [None, None])[0],
            translation_y=summary.get('translation_xy', [None, None])[1],
            rotation_degrees=summary.get('rotation_degrees'),
            reflected=summary.get('reflected'),
            principal_scales=json.dumps(summary.get('principal_scales')),
            mapped_piece_center_xy=json.dumps(mapping.get('mapped_center_xy')),
            matrix_HE_to_QPI=json.dumps(result.get('matrix')))
        print(f'{mode} HE rotation={rotation}: {result["status"]}', flush=True)
        with (args.output_dir/'experiments.tsv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[-1]), delimiter='\t')
            writer.writeheader()
            writer.writerows(results)
    return int(not results or any(r['status'] == 'calculation_error' for r in results))


if __name__ == '__main__':
    sys.exit(main())
