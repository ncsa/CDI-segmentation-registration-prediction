#!/usr/bin/env python3
"""Compare real and virtual H&E instances on a shared, declared pixel grid."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def compare(reference, prediction, tolerance):
    for key in ('pair_id', 'tile_id', 'frame_id', 'origin_xy', 'shape_yx'):
        if reference[key] != prediction[key]:
            raise ValueError(f'Reference and prediction must share {key}')
    if reference['modality'] != 'he' or prediction['modality'] != 'he':
        raise ValueError('Compare real and virtual H&E reports')
    if reference['instances'] is None or prediction['instances'] is None:
        raise ValueError('Both reports need instance labels. Unsegmented is distinct from zero detections.')
    real, fake = reference['instances'], prediction['instances']
    pairs = []
    if real and fake:
        distance = cdist([r['centroid_frame_xy'] for r in real], [p['centroid_frame_xy'] for p in fake])
        valid = distance <= tolerance
        # Invalid pairs cost more than all feasible matches combined.
        penalty = min(len(real), len(fake)) + 1
        rows, cols = linear_sum_assignment(np.where(valid, distance / tolerance, penalty))
        pairs = [(i, j, float(distance[i, j])) for i, j in zip(rows, cols) if valid[i, j]]
    matches = []
    if pairs:
        real_mask = tifffile.imread(reference['labels_file'])
        fake_mask = tifffile.imread(prediction['labels_file'])
        for i, j, distance in pairs:
            r, p = real[i], fake[j]
            rx0, ry0, rx1, ry1 = r['bbox_tile_xyxy']
            px0, py0, px1, py1 = p['bbox_tile_xyxy']
            x0, y0, x1, y1 = min(rx0, px0), min(ry0, py0), max(rx1, px1), max(ry1, py1)
            rm = real_mask[y0:y1, x0:x1] == r['instance_id']
            pm = fake_mask[y0:y1, x0:x1] == p['instance_id']
            matches.append(dict(reference_id=r['instance_id'], prediction_id=p['instance_id'],
                                centroid_distance_px=distance,
                                mask_iou=float(np.count_nonzero(rm & pm)/np.count_nonzero(rm | pm)),
                                prediction_to_reference_area_ratio=p['area_px']/r['area_px'],
                                eccentricity_difference=p['eccentricity']-r['eccentricity'],
                                hematoxylin_mean_difference=p['signal_mean']-r['signal_mean'],
                                hematoxylin_std_difference=p['signal_std']-r['signal_std'],
                                reference_cell_type=r['cell_type'], prediction_cell_type=p['cell_type']))
    tp = len(pairs)
    matched_real = {i for i, _, _ in pairs}
    matched_fake = {j for _, j, _ in pairs}
    return dict(pair_id=reference['pair_id'], tile_id=reference['tile_id'],
                frame_id=reference['frame_id'], centroid_tolerance_px=tolerance,
                reference_count=len(real), prediction_count=len(fake),
                tp=tp, fp=len(fake)-tp, fn=len(real)-tp,
                precision=tp/len(fake) if fake else None,
                recall=tp/len(real) if real else None,
                f1=2*tp/(len(real)+len(fake)) if real or fake else None,
                mean_matched_iou=float(np.mean([m['mask_iou'] for m in matches])) if matches else None,
                missed_reference_ids=[r['instance_id'] for i, r in enumerate(real) if i not in matched_real],
                extra_prediction_ids=[p['instance_id'] for j, p in enumerate(fake) if j not in matched_fake],
                matches=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-json', type=Path, required=True)
    parser.add_argument('--prediction-json', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--tolerance-px', type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.tolerance_px) or args.tolerance_px <= 0:
        parser.error('--tolerance-px must be finite and positive')
    result = compare(json.loads(args.reference_json.read_text()),
                     json.loads(args.prediction_json.read_text()), args.tolerance_px)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({key: result[key] for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')})


if __name__ == '__main__':
    main()
