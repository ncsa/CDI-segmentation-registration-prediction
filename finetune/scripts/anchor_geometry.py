"""Geometry for anchor-guided paired cropping. Coordinates are always (x,y)."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def apply(matrix, xy):
    xy = np.asarray(xy, dtype=float)
    return xy @ np.asarray(matrix)[:2, :2].T + np.asarray(matrix)[:2, 2]


def spatial_unique(q, h, confidence, cell=8):
    order = np.argsort(-np.asarray(confidence))
    seen, keep = set(), []
    for i in order:
        key = tuple(np.floor(np.asarray(q[i])/cell).astype(int))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return np.asarray(q)[keep], np.asarray(h)[keep], np.asarray(confidence)[keep]


def fit_mapping(q, h, shape, threshold, min_inliers=12, allow_reflection=False):
    """Fit H->Q with spatially withheld cells; selection checks are not ground truth."""
    q, h = np.asarray(q, float), np.asarray(h, float)
    height, width = shape
    if len(q) < min_inliers+4:
        raise ValueError(f'Only {len(q)} unique matches; need at least {min_inliers+4}')
    cells = np.minimum(3, (q / [width, height]*4).astype(int)).clip(0, 3)
    hold = (cells[:, 0]+2*cells[:, 1]) % 3 == 0
    if hold.sum() < 4 or (~hold).sum() < min_inliers:
        raise ValueError('Insufficient matches across spatial fit/check regions')
    candidates = []
    for name, estimator in [('similarity', cv2.estimateAffinePartial2D), ('affine', cv2.estimateAffine2D)]:
        matrix, _ = estimator(h[~hold], q[~hold], method=cv2.RANSAC,
                              ransacReprojThreshold=threshold, maxIters=10000, confidence=.999)
        if matrix is None:
            continue
        matrix = np.vstack([matrix, [0, 0, 1]])
        singular = np.linalg.svd(matrix[:2, :2], compute_uv=False)
        if not np.isfinite(matrix).all() or (not allow_reflection and np.linalg.det(matrix[:2, :2]) <= 0) or singular.min() < .1 or singular.max() > 10:
            continue
        error = np.linalg.norm(apply(matrix, h)-q, axis=1)
        inlier = error <= threshold
        train_n = int((inlier & ~hold).sum())
        check_n = int((inlier & hold).sum())
        coverage = len(set(map(tuple, cells[inlier])))
        if train_n < min_inliers or check_n < 4 or coverage < 4:
            continue
        check_fraction = check_n/int(hold.sum())
        if check_fraction < .15:
            continue
        metric = check_fraction*np.sqrt(coverage)*np.log1p(check_n)
        candidates.append(dict(model=name, matrix=matrix, inlier=inlier,
                               holdout=hold, error=error, score=float(metric),
                               check_inliers=check_n, fit_inliers=train_n,
                               check_fraction=check_fraction, occupied_cells=coverage,
                               check_median_px=float(np.median(error[inlier & hold]))))
    if not candidates:
        raise ValueError('No spatially supported mapping passed fit/check screening')
    candidates.sort(key=lambda c: c['score'], reverse=True)
    best = candidates[0]
    # Prefer similarity when its evidence is comparable; no default shear.
    for candidate in candidates:
        if candidate['model'] == 'similarity' and candidate['score'] >= .9*best['score']:
            best = candidate
    return best


def local_prediction(qxy, hxy, expected_h, q_shape, min_matches=12):
    """Median H-space residual, requiring distributed, consistent local matches."""
    if len(qxy) < min_matches:
        raise ValueError('Too few local matches')
    residual = np.asarray(hxy)-np.asarray(expected_h)
    center = np.median(residual, axis=0)
    distances = np.linalg.norm(residual-center, axis=1)
    limit = max(3., 3*np.median(distances))
    good = distances <= limit
    if good.sum() < min_matches:
        raise ValueError('Too few consistent local matches')
    span = np.ptp(np.asarray(qxy)[good], axis=0)
    if np.any(span < np.asarray(q_shape)[::-1]*.15):
        raise ValueError('Local matches are spatially concentrated')
    return np.median(residual[good], axis=0), good, float(np.median(distances[good]))


class CoordinateMap:
    """Global Q->H mapping plus bounded, smoothly weighted local residuals."""
    def __init__(self, he_to_qpi, centers=None, residuals=None, radius=4096):
        self.inverse = np.linalg.inv(he_to_qpi)
        self.centers = np.asarray(centers if centers is not None else [], float).reshape(-1, 2)
        self.residuals = np.asarray(residuals if residuals is not None else [], float).reshape(-1, 2)
        self.radius = radius
        self.tree = cKDTree(self.centers) if len(self.centers) else None

    def map(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        base = apply(self.inverse, xy)
        if self.tree is None:
            return base, np.full(len(xy), np.inf)
        distance, indices = self.tree.query(xy, k=min(4, len(self.centers)))
        if distance.ndim == 1:
            distance, indices = distance[:, None], indices[:, None]
        weights = 1 / np.maximum(distance, 1.)**2
        correction = (self.residuals[indices]*weights[:, :, None]).sum(axis=1)/weights.sum(axis=1)[:, None]
        # Fade outside supported neighborhoods instead of unlimited extrapolation.
        nearest = distance[:, 0]
        taper = np.exp(-np.maximum(0, nearest/self.radius-1)**2)
        return base+correction*taper[:, None], nearest

    def valid_jacobian(self, xy, step=8):
        xy = np.asarray(xy).reshape(-1, 2)
        base, _ = self.map(xy)
        dx, _ = self.map(xy+[step, 0])
        dy, _ = self.map(xy+[0, step])
        det = np.linalg.det(np.stack([(dx-base)/step, (dy-base)/step], axis=-1))
        reference = np.linalg.det(self.inverse[:2, :2])
        return bool(np.all((det/reference > .25) & (det/reference < 4)))


def split_tile(x, width, size, gap):
    """Freeze spatial stripes before matching/cropping, with excluded boundary gaps."""
    a, b = .7*width, .85*width
    if x+size <= a-gap/2:
        return 'train'
    if x >= a+gap/2 and x+size <= b-gap/2:
        return 'validation'
    if x >= b+gap/2:
        return 'heldout'
    return 'guard_gap'
