#!/usr/bin/env python3
"""Bounded SIFT registration of native center crops."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import tifffile
import zarr

class Source:

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.tif = tifffile.TiffFile(self.path)
        series = self.tif.series[0]
        self.axes, self.shape = (series.axes, series.shape)
        self.dim = dict(zip(self.axes, self.shape))
        self.height, self.width = (self.dim['Y'], self.dim['X'])
        self.channels = self.dim.get('C', 1) * self.dim.get('S', 1)
        self.dtype = series.dtype
        self.store = series.aszarr()
        self.array = zarr.open(self.store, mode='r')
        return self

    def __exit__(self, *exc):
        self.store.close()
        self.tif.close()

    def read(self, x, y, width, height, channel=None):
        """Original pixel rectangle; black only outside the source extent."""
        x0, y0 = (max(0, x), max(0, y))
        x1, y1 = (min(self.width, x + width), min(self.height, y + height))
        nchan = self.channels if channel is None else 1
        output = np.zeros((height, width, nchan), dtype=self.dtype)
        if x1 > x0 and y1 > y0:
            slices = {'Y': slice(y0, y1), 'X': slice(x0, x1)}
            kept = 'YX'
            for axis in 'CS':
                if channel is None:
                    slices[axis] = slice(None)
                    kept += axis
                else:
                    slices[axis] = channel if self.dim.get(axis, 1) > 1 else 0
            keys = tuple((slices.get(a, 0) for a in self.axes))
            raw = np.asarray(self.array[keys])
            remaining = ''.join((a for a in self.axes if a in kept))
            order = [remaining.index('Y'), remaining.index('X')] + [i for i, a in enumerate(remaining) if a in 'CS']
            raw = raw.transpose(order).reshape(y1 - y0, x1 - x0, nchan)
            output[y0 - y:y1 - y, x0 - x:x1 - x] = raw
        return output

    def center(self, size, channel=None):
        origin = [(self.width - size) // 2, (self.height - size) // 2]
        return (self.read(*origin, size, size, channel=channel), origin)

def orient(image, operation):
    """Interpolation-free QPI orientation, plus original-to-oriented matrix."""
    h, w = image.shape[:2]
    matrices = {'identity': [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 'transpose': [[0, 1, 0], [1, 0, 0], [0, 0, 1]], 'rotate_cw90': [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]], 'flip_lr': [[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]]}
    operations = {'identity': lambda a: a, 'transpose': lambda a: a.T, 'rotate_cw90': lambda a: np.rot90(a, -1), 'flip_lr': lambda a: a[:, ::-1]}
    return (operations[operation](image), np.asarray(matrices[operation], dtype=float))

def crop_matrix(origin):
    """Original pixel coordinates -> crop-local pixel coordinates."""
    x, y = origin
    return np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]])


def qpi_uint8(raw, bounds=None):
    """Convert native intensities to uint8 for matching or display."""
    low, high = bounds if bounds is not None else (float(np.min(raw)), float(np.max(raw)))
    out = np.empty(raw.shape, dtype='uint8')
    for y in range(0, raw.shape[0], 256):
        values = raw[y:y+256].astype('float64')
        out[y:y+256] = (np.clip((values-low)/max(high-low, 1e-12), 0, 1)*255).astype('uint8')
    return out, [float(low), float(high)]


def save_four(qpi, he, path, title):
    h, w = qpi.shape
    q = np.repeat(qpi[:, :, None], 3, axis=2)
    image = Image.new('RGB', (2 * w, 2 * (h + 40)), 'white')
    draw = ImageDraw.Draw(image)
    panels = [('Oriented QPI', q), ('H&E', he)]
    for i, (label, pixels) in enumerate(panels):
        draw.text((i * w + 8, 8), f'{title}: {label}', fill='black')
        image.paste(Image.fromarray(pixels), (i * w, 40))
    overlay = cv2.addWeighted(q, 0.5, he, 0.5, 0)
    draw.text((8, h + 48), f'{title}: 50/50 overlay', fill='black')
    image.paste(Image.fromarray(overlay), (0, h + 80))
    del overlay
    cells = ((np.arange(h)[:, None] // max(1, h // 4) + np.arange(w)[None, :] // max(1, w // 4)) % 2).astype(bool)
    checker = np.where(cells[:, :, None], q, he)
    draw.text((w + 8, h + 48), f'{title}: checkerboard', fill='black')
    image.paste(Image.fromarray(checker), (w, h + 80))
    image.save(path, format='JPEG', quality=95, subsampling=0)

def match_points(qpi, he_green):
    detector = cv2.SIFT_create()
    print(f'SIFT native dimensions: QPI={qpi.shape}, H&E={he_green.shape}', flush=True)
    qkey, qdesc = detector.detectAndCompute(np.ascontiguousarray(qpi), None)
    hkey, hdesc = detector.detectAndCompute(np.ascontiguousarray(he_green), None)
    if qdesc is None or hdesc is None:
        raise RuntimeError('SIFT returned no descriptors for one of the images')
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    nearest = matcher.knnMatch(qdesc, hdesc, k=1)
    matches = [row[0] for row in nearest if row]
    qp = np.float32([qkey[m.queryIdx].pt for m in matches])
    hp = np.float32([hkey[m.trainIdx].pt for m in matches])
    return qp, hp, dict(qpi_keypoints=len(qkey), he_keypoints=len(hkey))


def bounded_fit(qp, hp, shape, max_shift_px=None):
    """Fit H&E -> oriented QPI with a bounded uniform-scale similarity."""
    if len(qp) < 2:
        raise ValueError('Fewer than two matched points')
    angle_limit = 40.
    scale_min, scale_max = .98, 1.02
    center = (np.asarray(shape[::-1], dtype=float) - 1) / 2
    centered = hp - center
    radius = np.linalg.norm(center)
    final_tolerance = 5.

    def candidate(angle, scale, tolerance):
        theta = np.deg2rad(angle)
        c, s = np.cos(theta), np.sin(theta)
        linear = scale * np.array([[c, -s], [s, c]])
        offsets = qp - (centered @ linear.T + center)
        # Only offsets that can support an in-bounds center translation vote.
        nearby = offsets if max_shift_px is None else offsets[(np.abs(offsets) <= max_shift_px + tolerance).all(axis=1)]
        shift = np.zeros(2)
        if len(nearby):
            bins = np.rint(nearby / tolerance).astype(np.int64)
            keys = bins[:, 0] * (np.ptp(bins[:, 1]) + 1) + bins[:, 1]
            unique, counts = np.unique(keys, return_counts=True)
            shift = np.median(nearby[keys == unique[counts.argmax()]], axis=0)
            if max_shift_px is not None:
                shift = np.clip(shift, -max_shift_px, max_shift_px)
        residual = np.linalg.norm(offsets - shift, axis=1)
        inliers = residual <= tolerance
        matrix = np.eye(3)
        matrix[:2, :2] = linear
        matrix[:2, 2] = center + shift - linear @ center
        count = int(inliers.sum())
        median = float(np.median(residual[inliers])) if count else float('inf')
        rank = (count, -median, -abs(angle), -abs(scale - 1))
        return rank, angle, scale, matrix, residual

    # Coarse-to-fine joint angle and scale search. Only in-bounds candidates
    # are constructed. The final comparison uses native-pixel residuals.
    angle_low, angle_high = -angle_limit, angle_limit
    scale_low, scale_high = scale_min, scale_max
    best = candidate(0., 1., final_tolerance)
    for angle_step, scale_step in ((2., .02), (.2, .002), (.02, .0002), (.002, .00002)):
        angles = np.linspace(angle_low, angle_high, max(2, int(np.ceil((angle_high-angle_low)/angle_step))+1))
        scales = np.linspace(scale_low, scale_high, max(2, int(np.ceil((scale_high-scale_low)/scale_step))+1))
        tolerance = final_tolerance + radius * (np.deg2rad(angle_step)*scale_max + scale_step) / 2
        peak = max((candidate(angle, scale, tolerance) for angle in angles for scale in scales),
                   key=lambda result: result[0])
        _, angle, scale, _, _ = peak
        refined = candidate(angle, scale, final_tolerance)
        best = max(best, refined, key=lambda result: result[0])
        angle_low, angle_high = max(-angle_limit, angle-angle_step), min(angle_limit, angle+angle_step)
        scale_low, scale_high = max(scale_min, scale-scale_step), min(scale_max, scale+scale_step)

    # Refine the winning consensus with a constrained least-squares estimate.
    for _ in range(3):
        supported = best[4] <= final_tolerance
        if supported.sum() < 2:
            break
        h = hp[supported].astype(float)
        q = qp[supported].astype(float)
        h -= h.mean(axis=0)
        q -= q.mean(axis=0)
        energy = np.sum(h*h)
        if energy == 0:
            break
        dot = np.sum(h*q)
        cross = np.sum(h[:, 0]*q[:, 1] - h[:, 1]*q[:, 0])
        angle = float(np.clip(np.degrees(np.arctan2(cross, dot)), -angle_limit, angle_limit))
        theta = np.deg2rad(angle)
        scale = float(np.clip((dot*np.cos(theta)+cross*np.sin(theta))/energy, scale_min, scale_max))
        trial = candidate(angle, scale, final_tolerance)
        if trial[0] <= best[0]:
            break
        best = trial

    _, angle, scale, matrix, residual = best
    inliers = residual <= final_tolerance
    return matrix, dict(rotation_degrees_image_xy=float(angle), uniform_scale=float(scale),
                        rotation_bounds_deg=[-angle_limit, angle_limit], scale_bounds=[scale_min, scale_max],
                        translation_xy=matrix[:2, 2].tolist(),
                        center_shift_he_to_qpi_xy=(matrix[:2, :2] @ center + matrix[:2, 2] - center).tolist(),
                        max_center_shift_per_axis_px=max_shift_px,
                        before_inliers=int((np.linalg.norm(qp-hp, axis=1) <= final_tolerance).sum()),
                        descriptor_pairs=len(qp),
                        inliers=int(inliers.sum()),
                        qpi_inlier_span_xy_px=np.ptp(qp[inliers], axis=0).tolist() if inliers.any() else None,
                        median_residual_inliers_native_pixels=float(np.median(residual[inliers])) if inliers.any() else None)


def process(args):
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    report = dict(qpi_file=str(args.qpi_file), he_file=str(args.he_file), mode='center', matcher='SIFT', qpi_transform=args.transform, crop_size=args.crop_size, model='bounded_similarity', resolution='Native pixels; no downsampling', image_preprocessing='QPI linear min-max conversion to uint8 only; no image filtering', before_file=str(prefix) + '_before.jpg', after_file=str(prefix) + '_after.jpg')
    with Source(args.qpi_file) as qsource, Source(args.he_file) as hsource:
        report['source_dimensions_yx'] = dict(qpi=[qsource.height, qsource.width], he=[hsource.height, hsource.width])
        hcenter, horigin = hsource.center(args.crop_size)
        qraw, qorigin = qsource.center(args.crop_size, channel=0)
        qoriented, operation = orient(qraw[:, :, 0], args.transform)
        qmatch, bounds = qpi_uint8(qoriented)
        # Use the same contrast range for the before and after panels.
        nonzero = qoriented[qoriented != 0]
        display_bounds = np.percentile(nonzero, [1, 99]) if nonzero.size else bounds
        del nonzero
        qcenter, center_bounds = qpi_uint8(qoriented, display_bounds)
        # Brighten display midtones without changing the feature-matching input.
        lut = np.rint(255 * (np.arange(256) / 255) ** args.qpi_display_gamma).astype(np.uint8)
        qcenter = lut[qcenter]
        qcenter[qoriented == 0] = 0
        del qoriented, qraw
        he_match = hcenter[:, :, 1]
        qoriginal_to_working = operation @ crop_matrix(qorigin)
        he_original_to_working = crop_matrix(horigin)
        report.update(qpi_linear_range=bounds, qpi_center_display_linear_range=center_bounds, qpi_display_gamma=args.qpi_display_gamma, qpi_center_origin_xy=qorigin, he_center_origin_xy=horigin, original_QPI_to_working=qoriginal_to_working.tolist())
        save_four(qcenter, hcenter, report['before_file'], 'Before SIFT; independent center crops')
        report['matching_dimensions_yx'] = dict(qpi=list(qmatch.shape), he=list(he_match.shape))
        try:
            qp, hp, match_info = match_points(qmatch, he_match)
            fitted, diagnostics = bounded_fit(qp, hp, he_match.shape, args.max_shift_px)
            diagnostics.update(match_info)
        except Exception as exc:
            report.update(calculation_status='transform_unavailable', error=f'{type(exc).__name__}: {exc}')
            save_four(qcenter, hcenter, report['after_file'], 'NO TRANSFORM ESTIMATED; unregistered')
        else:
            report.update(calculation_status='transform_estimated', working_HE_to_oriented_QPI=fitted.tolist(), **diagnostics)
            original = np.linalg.inv(qoriginal_to_working) @ fitted @ he_original_to_working
            report['original_HE_to_original_QPI'] = original.tolist()
            try:
                report['original_QPI_to_original_HE'] = np.linalg.inv(original).tolist()
            except np.linalg.LinAlgError as exc:
                report['inverse_error'] = str(exc)
            try:
                after = cv2.warpAffine(hcenter, fitted[:2], (args.crop_size, args.crop_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                save_four(qcenter, after, report['after_file'], 'After SIFT')
                report['after_render_status'] = 'saved'
            except Exception as exc:
                report['after_render_status'] = f'{type(exc).__name__}: {exc}'
                save_four(qcenter, hcenter, report['after_file'], 'RENDER UNAVAILABLE; unregistered')
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    parser.add_argument('--transform', choices=['identity', 'transpose', 'rotate_cw90', 'flip_lr'], required=True)
    parser.add_argument('--max-shift-px', type=float,
                        help='Optional maximum H&E center displacement per axis in native pixels')
    parser.add_argument('--qpi-display-gamma', type=float, default=.65,
                        help='QPI panel brightness only. Below 1 brightens midtones.')
    args = parser.parse_args()
    if not np.isfinite(args.qpi_display_gamma) or args.qpi_display_gamma <= 0:
        parser.error('--qpi-display-gamma must be finite and positive')
    if args.max_shift_px is not None and (not np.isfinite(args.max_shift_px) or args.max_shift_px < 0):
        parser.error('--max-shift-px must be finite and nonnegative')
    report = process(args)
    Path(str(args.output_prefix) + '_result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
if __name__ == '__main__':
    main()
