#!/usr/bin/env python3
"""Rank completed Palom search outputs and report the leading affine estimate.

Standard library only. No job monitoring, source TIFF reads, or local imports.
Ranking: ascending symmetric tile-local affine displacement, then task index.
Discrete H&E orientation and window location are search hypotheses; the score measures
the residual transform within the hypothesized corresponding tiles.
"""
import argparse
import csv
import json
import math
import html
import shutil
from pathlib import Path


def affine(value):
    if not isinstance(value, list) or len(value) != 3 or any(len(row) != 3 for row in value):
        raise ValueError('Expected a 3x3 affine matrix')
    m = [[float(x) for x in row] for row in value]
    if not all(math.isfinite(x) for row in m for x in row):
        raise ValueError('Nonfinite matrix')
    if any(abs(x-y) > 1e-9 for x, y in zip(m[2], [0, 0, 1])):
        raise ValueError('Matrix is not affine')
    return m


def inverse(m):
    a, b, tx = m[0]
    c, d, ty = m[1]
    det = a*d-b*c
    if det == 0:
        raise ValueError('Singular affine matrix has no inverse')
    return [[d/det, -b/det, (b*ty-d*tx)/det],
            [-c/det, a/det, (c*tx-a*ty)/det], [0., 0., 1.]]


def apply(m, point):
    x, y = point
    return [m[0][0]*x+m[0][1]*y+m[0][2],
            m[1][0]*x+m[1][1]*y+m[1][2]]


def movement_score(data):
    """Exact RMS displacement over all tile pixel centers, in both directions.

    Measures deviation from identity in oriented crop-local coordinates. A whole
    tile translation moves every pixel equally; scale/shear/rotation also move
    pixels away from their initial locations. Averaging both transform directions
    prevents near-collapsed fits from gaining an artificially small score.
    """
    size = int(data['crop_size'])
    if size <= 1:
        raise ValueError('Invalid tile size')
    m = affine(data['working_HE_to_QPI'])
    inv = inverse(m)
    center = [(size-1)/2]*2
    variance = (size*size-1)/12
    def components(matrix):
        mapped = apply(matrix, center)
        shift2 = sum((mapped[i]-center[i])**2 for i in range(2))
        deformation2 = variance*sum((matrix[i][j]-(1 if i == j else 0))**2
                                    for i in range(2) for j in range(2))
        return shift2, deformation2
    forward, backward = components(m), components(inv)
    translation2 = (forward[0]+backward[0])/2
    deformation2 = (forward[1]+backward[1])/2
    rms = math.sqrt(translation2+deformation2)
    return dict(movement_rms_pixels=rms,
                movement_rms_fraction_of_tile_side=rms/size,
                center_movement_rms_pixels=math.sqrt(translation2),
                deformation_rms_pixels=math.sqrt(deformation2))


def analyze(input_dir):
    cases, skipped, identities = [], [], set()
    for path in sorted(input_dir.rglob('*_result.json')):
        try:
            data = json.loads(path.read_text())
            if data.get('experiment') != 'search':
                skipped.append(dict(path=str(path), reason='Not a native search result'))
                continue
            # Prevent ranking different image pairs or search configurations together.
            identity = json.dumps([data.get(key) for key in (
                'qpi_path', 'he_path', 'small_modality', 'crop_size',
                'search_origin_xy', 'search_shape_yx', 'stride')], sort_keys=True)
            identities.add(identity)
            if data.get('status') != 'transform_estimated':
                raise ValueError(data.get('message', 'No completed transform estimate'))
            if not data.get('qpi_path') or not data.get('he_path'):
                raise ValueError('Missing source image paths')
            m = affine(data['matrix'])
            inv = inverse(m)
            count, total = int(data['inliers']), int(data['candidate_matches'])
            if count < 0 or total < count or total <= 0:
                raise ValueError('Invalid matching counts')
            score = movement_score(data)
            cases.append(dict(**score, path=str(path), data=data, matrix=m, inverse=inv,
                              inliers=count, candidate_matches=total,
                              inlier_fraction=count/total,
                              task_index=int(data['task_index']),
                              he_rotation_ccw_degrees=int(data.get('he_rotation_ccw_degrees', 0))))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            skipped.append(dict(path=str(path), reason=str(exc)))
    if len(identities) > 1:
        raise ValueError('Folder contains multiple image pairs or search configurations; analyze each run separately')
    cases.sort(key=lambda c: (c['movement_rms_fraction_of_tile_side'], c['task_index'], c['he_rotation_ccw_degrees'], c['path']))
    return cases, skipped


def report_best(case):
    data, m, inv = case['data'], case['matrix'], case['inverse']
    small = data['small_modality']
    if small not in ('qpi', 'he'):
        raise ValueError('Unknown small_modality')
    destination = 'he' if small == 'qpi' else 'qpi'
    transform = inv if small == 'qpi' else m
    size = int(data['crop_size'])
    x, y = data['crop_origins_xy'][small]
    corners = [[x, y], [x+size-1, y], [x+size-1, y+size-1], [x, y+size-1]]
    center = [x+(size-1)/2, y+(size-1)/2]
    mapped_center = apply(transform, center)
    return dict(
        selection='Minimum residual affine movement after the tested orientation and window placement; visual review required',
        ranking_rule='symmetric tile-local RMS displacement ascending; ties by task index then orientation',
        movement_score=movement_score(data),
        movement_score_note='Window-origin displacement and explicit 0/90/180/270 orientation are search hypotheses, excluded from residual score; inlier counts do not affect ranking',
        result_path=case['path'], task_index=case['task_index'],
        he_rotation_ccw_degrees=data.get('he_rotation_ccw_degrees', 0),
        qpi_path=data['qpi_path'], he_path=data['he_path'],
        inliers=case['inliers'], candidate_matches=case['candidate_matches'],
        inlier_fraction=case['inlier_fraction'],
        original_HE_to_QPI=m, original_QPI_to_HE=inv,
        original_HE_to_QPI_summary=data.get('original_transform_summary'),
        small_modality=small, destination_modality=destination,
        center_piece_original_to_other_original=transform,
        source_corners_xy=corners, mapped_corners_xy=[apply(transform, p) for p in corners],
        source_center_xy=center, mapped_center_xy=mapped_center,
        center_coordinate_difference_xy=[mapped_center[i]-center[i] for i in range(2)],
        coordinate_note='Original image pixel coordinates; center difference is across independent grids, not physical motion',
        crop_origins_xy=data['crop_origins_xy'],
        window_origin_in_search_xy=data.get('window_origin_in_search_xy'))


def export_visual_cases(cases, output_dir):
    """Copy saved QC for portable visual review; no imaging dependency needed."""
    reports, sections = [], []
    for rank, case in enumerate(cases, 1):
        report = report_best(case)
        report['rank'] = rank
        path = Path(case['path'])
        prefix = path.name[:-len('_result.json')]
        images = []
        for label in ('before', 'after'):
            saved_name = case['data'].get(f'{label}_qc_file', f'{prefix}_{label}.jpg')
            if saved_name is None:
                continue
            source = path.parent / saved_name
            # Production saves relative filenames, keeping moved run directories usable.
            if source.is_file():
                filename = f'rank_{rank:02d}_{label}.jpg'
                shutil.copyfile(source, output_dir/filename)
                report[f'{label}_qc_file'] = filename
                images.append(f'<h3>{label.title()}</h3><a href="{filename}"><img src="{filename}" alt="{label} comparison"></a>')
            else:
                report[f'{label}_qc_file'] = None
                images.append(f'<p>{label.title()} QC unavailable: {html.escape(str(source))}</p>')
        filename = f'rank_{rank:02d}_transform.json'
        (output_dir/filename).write_text(json.dumps(report, indent=2)+'\n')
        reports.append(report)
        sections.append(f'<section><h2>Rank {rank}: task {report["task_index"]}, '
                        f'H&amp;E rotation {report["he_rotation_ccw_degrees"]} degrees CCW</h2>'
                        f'<p>Residual movement RMS {case["movement_rms_pixels"]:.3f} pixels; '
                        f'inliers (diagnostic only) {case["inliers"]}/{case["candidate_matches"]}; '
                        f'fraction {case["inlier_fraction"]:.4f}. '
                        f'<a href="{filename}">Transformation JSON</a></p>' + ''.join(images) + '</section>')
    (output_dir/'top_cases.json').write_text(json.dumps(reports, indent=2)+'\n')
    (output_dir/'top_cases.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Top matching cases</title>'
        '<style>body{font-family:Arial;margin:24px;max-width:1500px}img{max-width:100%}'
        'section{border-top:1px solid #aaa;margin-top:32px}</style>'
        '<h1>Top matching cases</h1><p>Ranked by smallest residual affine movement; visual review required. '
        'Rotation hypotheses from the same window may occupy multiple ranks.</p>' + ''.join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--top-n', type=int, default=10, help='Number of leading cases to export for visual review')
    parser.add_argument('--input-dir', type=Path, required=True, help='Finished search run containing task subdirectories')
    parser.add_argument('--output-dir', type=Path, required=True, help='Existing empty analysis directory')
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error('--top-n must be positive')
    if not args.input_dir.is_dir():
        parser.error('Input directory does not exist')
    if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
        parser.error('Create an empty output directory first')
    try:
        cases, skipped = analyze(args.input_dir)
        if not cases:
            (args.output_dir/'skipped_cases.json').write_text(json.dumps(skipped, indent=2)+'\n')
            parser.error('No usable transform estimates; see skipped_cases.json')
        best = report_best(cases[0])
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    best['ranked_case_count'] = len(cases)
    if len(cases) > 1:
        best['runner_up'] = dict(result_path=cases[1]['path'], inliers=cases[1]['inliers'],
                                 inlier_fraction=cases[1]['inlier_fraction'])
        best['runner_up']['movement_rms_pixels'] = cases[1]['movement_rms_pixels']
        best['movement_rms_margin_pixels'] = cases[1]['movement_rms_pixels']-cases[0]['movement_rms_pixels']
    (args.output_dir/'best_transform.json').write_text(json.dumps(best, indent=2)+'\n')
    (args.output_dir/'skipped_cases.json').write_text(json.dumps(skipped, indent=2)+'\n')
    with (args.output_dir/'ranked_cases.tsv').open('w', newline='') as handle:
        fields = ['rank', 'task_index', 'he_rotation_ccw_degrees', 'movement_rms_pixels',
                  'movement_rms_fraction_of_tile_side', 'center_movement_rms_pixels', 'deformation_rms_pixels', 'inliers', 'candidate_matches', 'inlier_fraction', 'result_path',
                  'original_HE_to_QPI']
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for rank, case in enumerate(cases, 1):
            writer.writerow(dict(rank=rank, task_index=case['task_index'],
                                 he_rotation_ccw_degrees=case['he_rotation_ccw_degrees'],
                                 **{key: case[key] for key in ('movement_rms_pixels', 'movement_rms_fraction_of_tile_side',
                                                              'center_movement_rms_pixels', 'deformation_rms_pixels')},
                                 inliers=case['inliers'],
                                 candidate_matches=case['candidate_matches'], inlier_fraction=case['inlier_fraction'],
                                 result_path=case['path'], original_HE_to_QPI=json.dumps(case['matrix'])))
    export_visual_cases(cases[:args.top_n], args.output_dir)
    print(json.dumps(best, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
