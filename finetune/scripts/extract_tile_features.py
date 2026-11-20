#!/usr/bin/env python3
"""Extract structural features and optional nucleus instances from one native tile."""
import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import sobel
from skimage.color import rgb2hed
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries


def load_image(path, modality):
    if path.suffix.lower() in {'.tif', '.tiff'}:
        with tifffile.TiffFile(path) as tiff:
            series = tiff.series[0]
            axes = series.axes
            array = series.asarray()
        # Normalize TIFF CYX/YXS (and singleton axes) to YX or YXC.
        for index in reversed(range(len(axes))):
            if axes[index] not in 'YXCS':
                if array.shape[index] != 1:
                    raise ValueError(f'Expected a 2-D tile, found {axes} {array.shape}')
                array = np.take(array, 0, axis=index)
                axes = axes[:index] + axes[index+1:]
        order = [axes.index('Y'), axes.index('X')] + [i for i, a in enumerate(axes) if a in 'CS']
        array = array.transpose(order).reshape(array.shape[axes.index('Y')], array.shape[axes.index('X')], -1)
    else:
        with Image.open(path) as image:
            array = np.asarray(image.convert('RGB') if modality == 'he' else image)
        if array.ndim == 2:
            array = array[..., None]
    expected = 3 if modality == 'he' else 1
    if array.ndim != 3 or array.shape[-1] != expected:
        raise ValueError(f'{modality} requires {expected} channel(s), got {array.shape}')
    return array if modality == 'he' else array[..., 0]


def summarize(array):
    values = array[np.isfinite(array)]
    if not values.size:
        raise ValueError('Tile has no finite pixels')
    return dict(mean=float(values.mean()), std=float(values.std()),
                percentiles_1_50_99=np.percentile(values, [1, 50, 99]).tolist())


def instance_features(labels, signal, origin, cell_types):
    # Compact sparse instance IDs for regionprops while retaining source IDs.
    ids, inverse = np.unique(labels, return_inverse=True)
    dense = inverse.reshape(labels.shape) + int(ids[0] != 0)
    source_ids = ids if ids[0] == 0 else np.r_[0, ids]
    records = []
    for region in regionprops(dense, intensity_image=signal):
        instance_id = int(source_ids[region.label])
        y, x = region.centroid
        y0, x0, y1, x1 = region.bbox
        records.append(dict(
            instance_id=instance_id,
            centroid_tile_xy=[x, y],
            centroid_frame_xy=[x + origin[0], y + origin[1]],
            bbox_tile_xyxy=[x0, y0, x1, y1],
            area_px=int(region.area),
            perimeter_px=float(region.perimeter),
            major_axis_px=float(region.axis_major_length),
            minor_axis_px=float(region.axis_minor_length),
            eccentricity=float(region.eccentricity),
            solidity=float(region.solidity),
            signal_mean=float(region.intensity_mean),
            signal_std=float(region.intensity_image[region.image].std()),
            touches_tile_edge=bool(x0 == 0 or y0 == 0 or x1 == labels.shape[1] or y1 == labels.shape[0]),
            cell_type=cell_types.get(instance_id)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-file', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--modality', choices=['qpi', 'he'], required=True)
    parser.add_argument('--tile-id', required=True)
    parser.add_argument('--pair-id', required=True)
    parser.add_argument('--frame-id', required=True, help='Pixel grid that defines the origin')
    parser.add_argument('--origin-xy', type=int, nargs=2, default=[0, 0], metavar=('X', 'Y'))
    parser.add_argument('--role', choices=['source', 'reference', 'prediction'], required=True)
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument('--labels-file', type=Path, help='Native instance TIFF, background=0')
    masks.add_argument('--cellpose', action='store_true', help='Estimate instances on H&E hematoxylin')
    parser.add_argument('--cellpose-model', default='cpsam')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--diameter', type=float)
    parser.add_argument('--output-labels', type=Path, help='Save generated instance TIFF')
    parser.add_argument('--cell-types', type=Path, help='Optional TSV with instance_id and cell_type')
    parser.add_argument('--structure-file', type=Path, help='Optional native gradient-magnitude TIFF')
    parser.add_argument('--overlay-file', type=Path, help='Optional RGB PNG with instance outlines')
    args = parser.parse_args()
    if args.cellpose and (args.modality != 'he' or args.output_labels is None):
        parser.error('--cellpose requires H&E input and --output-labels')
    if not args.cellpose and args.output_labels:
        parser.error('--output-labels is for generated Cellpose masks')
    if (args.cell_types or args.overlay_file) and not (args.cellpose or args.labels_file):
        parser.error('Cell types and overlays require instance labels')

    image = load_image(args.input_file, args.modality)
    signal = (rgb2hed(image)[..., 0] if args.modality == 'he' else image).astype('float32')
    if not np.isfinite(signal).all():
        raise ValueError('Tile contains nonfinite pixels')
    gradient = np.hypot(sobel(signal, axis=0), sobel(signal, axis=1))
    report = dict(schema_version=1, input_file=str(args.input_file.resolve()),
                  tile_id=args.tile_id, pair_id=args.pair_id, role=args.role, modality=args.modality,
                  frame_id=args.frame_id, origin_xy=args.origin_xy, shape_yx=list(signal.shape),
                  signal='hematoxylin_rgb2hed' if args.modality == 'he' else 'native_qpi',
                  signal_summary=summarize(signal), gradient_summary=summarize(gradient),
                  instance_source=None, labels_file=None, instance_count=None, instances=None)
    if args.structure_file:
        args.structure_file.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(args.structure_file, gradient, photometric='minisblack')
        report['structure_file'] = str(args.structure_file.resolve())

    labels_path = args.labels_file
    labels = None
    if args.cellpose:
        from cellpose import models
        model = models.CellposeModel(gpu=args.gpu, pretrained_model=args.cellpose_model)
        labels, *_ = model.eval(signal, diameter=args.diameter)
        labels = np.asarray(labels)
        labels_path = args.output_labels
        report['instance_source'] = dict(kind='automated', method='cellpose_on_hematoxylin',
                                         model=args.cellpose_model, version=version('cellpose'),
                                         diameter_px=args.diameter)
    elif labels_path:
        labels = tifffile.imread(labels_path)
        report['instance_source'] = dict(kind='supplied_labels')
    if labels is not None:
        if (labels.shape != signal.shape or not np.issubdtype(labels.dtype, np.integer)
                or labels.min() < 0 or labels.max() > np.iinfo(np.uint32).max):
            raise ValueError('Expected a matching-size 2-D integer instance map with nonnegative uint32-compatible IDs')
        if args.cellpose:
            labels_path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(labels_path, labels.astype('uint32'), photometric='minisblack')
        cell_types = {}
        if args.cell_types:
            with args.cell_types.open(newline='') as handle:
                cell_types = {int(row['instance_id']): row['cell_type']
                              for row in csv.DictReader(handle, delimiter='\t')}
        records = instance_features(labels, signal, args.origin_xy, cell_types)
        report.update(labels_file=str(labels_path.resolve()), instances=records, instance_count=len(records))
        if args.overlay_file:
            if args.modality == 'he' and image.dtype == np.uint8:
                overlay = image.copy()
            else:
                lo, hi = np.percentile(signal, [1, 99])
                gray = (np.clip((signal-lo)/max(float(hi-lo), 1e-12), 0, 1)*255).astype('uint8')
                overlay = np.repeat(gray[..., None], 3, axis=2)
            overlay[find_boundaries(labels, mode='inner')] = [0, 255, 255]
            args.overlay_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(overlay).save(args.overlay_file)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'{args.tile_id} {args.role}: {report["instance_count"]} instances (null means unsegmented)')


if __name__ == '__main__':
    main()
