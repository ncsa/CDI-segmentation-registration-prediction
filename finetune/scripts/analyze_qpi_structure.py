#!/usr/bin/env python3
"""Exploratory native-pixel QPI edge structure; no physical calibration assumed."""
import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage as ndi
import skimage
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
import tifffile
from prepare_common_crops import Slide, oriented_tile


def features(image, sigma, min_area):
    smooth = ndi.gaussian_filter(image, sigma=sigma, mode='reflect')
    dx = ndi.sobel(smooth, axis=1, mode='reflect') / 8
    dy = ndi.sobel(smooth, axis=0, mode='reflect') / 8
    gradient = np.hypot(dx, dy)
    threshold = float(threshold_otsu(gradient)) if gradient.max() > gradient.min() else float(gradient.max())
    mask = gradient > threshold
    labels, count = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area
    keep[0] = False
    mask = keep[labels]
    del labels
    skeleton = skeletonize(mask)
    return smooth, gradient, mask, skeleton, threshold


def topology(skeleton):
    neighbors = ndi.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - skeleton
    _, components = ndi.label(skeleton, structure=np.ones((3, 3)))
    return dict(pixels=int(skeleton.sum()), components=int(components),
                endpoint_pixels=int(np.sum(skeleton & (neighbors == 1))),
                branch_pixels=int(np.sum(skeleton & (neighbors > 2))))


def distances(source, target):
    if not source.any() or not target.any():
        return None
    values = ndi.distance_transform_edt(~target)[source]
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                fraction_within_2px=float(np.mean(values <= 2)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qpi-file', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--crop-size', type=int, default=8096)
    p.add_argument('--transform', choices=['identity', 'transpose', 'rotate_cw90', 'flip_lr'], default='transpose')
    p.add_argument('--sigma', type=float, default=1.5)
    p.add_argument('--comparison-sigma', type=float, default=3.0)
    p.add_argument('--min-area', type=int, default=32)
    p.add_argument('--channel', type=int, help='Explicit zero-based flattened C/S channel if multichannel')
    args = p.parse_args()
    if args.crop_size < 1 or args.sigma <= 0 or args.comparison_sigma <= 0 or args.min_area < 1:
        p.error('Crop size, sigmas, and minimum area must be positive')
    # A new output directory prevents accidental replacement of data or prior runs.
    out = args.output_dir
    if out.exists():
        p.error('Output directory already exists; choose a new directory')
    with Slide(args.qpi_file) as slide:
        width, height = slide.width, slide.height
        if args.transform in ('transpose', 'rotate_cw90'):
            width, height = height, width
        n = args.crop_size
        if n > min(width, height):
            p.error('Requested crop exceeds source; refusing padding or resizing')
        x, y = (width-n)//2, (height-n)//2
        source = dict(path=str(args.qpi_file.resolve()), axes=slide.axes,
                      shape=list(slide.array.shape), dtype=str(slide.dtype),
                      channels=slide.channels, original_width=slide.width, original_height=slide.height,
                      nonspatial_indices='0 for axes other than Y/X/C/S')
        raw = oriented_tile(slide, args.transform, x, y, n, n)
    if raw.ndim == 3:
        if args.channel is None or not 0 <= args.channel < raw.shape[2]:
            p.error(f'Multichannel source ({raw.shape[2]} channels): choose --channel explicitly')
        image = raw[:, :, args.channel]
    else:
        if args.channel not in (None, 0):
            p.error('Single-channel source only supports channel 0')
        image = raw
    if not np.isfinite(image).all():
        p.error('Nonfinite pixels found; choose and document a missing-data policy before analysis')
    out.mkdir(parents=True)
    tifffile.imwrite(out/'original_crop.tif', raw, metadata={'axes': 'YX' if raw.ndim == 2 else 'YXS'})
    low, high = float(image.min()), float(image.max())
    percentiles = np.percentile(image, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    # Exact statistics cover the crop; quantization diagnostic uses a deterministic sample.
    sample = image.ravel()[::max(1, image.size//1000000)]
    levels = np.unique(sample)
    stats = dict(range=[low, high], percentiles=percentiles.tolist(),
                 percentile_levels=[0, 1, 5, 25, 50, 75, 95, 99, 100],
                 min_fraction=float(np.mean(image == low)), max_fraction=float(np.mean(image == high)),
                 sampled_unique_levels=int(len(levels)), quantization_sample_pixels=int(sample.size),
                 median_sample_level_gap=float(np.median(np.diff(levels))) if len(levels)>1 else None)
    # Float64 derived copy; original dtype/values retained in original_crop.tif.
    work = image.astype(np.float64)
    smooth, gradient, mask, skeleton, threshold = features(work, args.sigma, args.min_area)
    for name, data in [('smoothed', smooth), ('gradient_magnitude', gradient),
                       ('structural_mask', mask.astype(np.uint8)), ('centerline', skeleton.astype(np.uint8))]:
        tifffile.imwrite(out/f'{name}.tif', data, photometric='minisblack')
    del smooth, gradient
    alt_smooth, alt_gradient, alt_mask, alt_skeleton, alt_threshold = features(work, args.comparison_sigma, args.min_area)
    del alt_smooth, alt_gradient
    sensitivity = dict(primary_to_comparison=distances(skeleton, alt_skeleton),
                       comparison_to_primary=distances(alt_skeleton, skeleton),
                       mask_iou=float(np.sum(mask & alt_mask)/max(1, np.sum(mask | alt_mask))))
    metrics = dict(primary=topology(skeleton), comparison=topology(alt_skeleton), sensitivity=sensitivity,
                   foreground_fraction=float(mask.mean()), otsu_threshold=threshold,
                   comparison_otsu_threshold=alt_threshold)
    tifffile.imwrite(out/'comparison_centerline.tif', alt_skeleton.astype(np.uint8))
    # Compact figures only: all feature computations above use native pixels.
    stride = max(1, int(np.ceil(n/1600)))
    sl = np.s_[::stride, ::stride]
    original_view = image[sl]
    vmin, vmax = percentiles[1], percentiles[-2]
    if vmax <= vmin:
        vmin, vmax = low, high if high > low else low+1
    fig, axes = plt.subplots(1, 5, figsize=(25, 5), constrained_layout=True)
    for ax, name, title in zip(axes, ['original_crop', 'smoothed', 'gradient_magnitude', 'structural_mask', 'centerline'],
                               ['Original QPI', f'Gaussian σ={args.sigma:g} px', 'Sobel magnitude', 'Gradient-band mask', 'Edge-band skeleton']):
        if name == 'original_crop':
            view = original_view
        elif name == 'centerline':
            view = ndi.maximum_filter(skeleton, size=stride)[sl]
        else:
            view = tifffile.memmap(out/f'{name}.tif')[sl]
        opts = dict(vmin=vmin, vmax=vmax) if name in ('original_crop', 'smoothed') else {}
        if name == 'gradient_magnitude':
            opts = dict(vmin=0, vmax=float(np.percentile(view, 99)))
        ax.imshow(view, cmap='gray', **opts)
        ax.set_title(title); ax.axis('off')
    fig.savefig(out/'five_representations.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    for ax, skel, title in zip(axes, [skeleton, alt_skeleton], ['Primary centerlines', 'Stronger smoothing centerlines']):
        ax.imshow(original_view, cmap='gray', vmin=vmin, vmax=vmax)
        visible = ndi.maximum_filter(skel, size=stride)[sl]
        rgba = np.zeros((*visible.shape, 4)); rgba[..., 0] = 1; rgba[..., 3] = visible*.85
        ax.imshow(rgba); ax.set_title(title); ax.axis('off')
    fig.savefig(out/'centerline_overlay.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    counts, bins = np.histogram(image, bins=256)
    np.savetxt(out/'histogram.csv', np.column_stack([bins[:-1], bins[1:], counts]), delimiter=',', header='left,right,count', comments='')
    axes[0].stairs(counts, bins); axes[0].set_yscale('symlog'); axes[0].set_title('Crop intensity histogram')
    axes[1].plot(np.median(work, axis=0)); axes[1].set_title('Column medians (native x)')
    axes[2].plot(np.median(work, axis=1)); axes[2].set_title('Row medians (native y)')
    fig.savefig(out/'intensity_diagnostics.png', dpi=160); plt.close(fig)
    report = dict(source=source, crop=dict(size=n, oriented_origin_xy=[x,y], transform=args.transform, channel=args.channel),
                  intensity=stats, metrics=metrics, parameters=dict(sigma=args.sigma, comparison_sigma=args.comparison_sigma,
                  min_area=args.min_area, gaussian_boundary='reflect', derivative='scipy Sobel / 8; magnitude hypot',
                  segmentation='Otsu on full native gradient; 8-connected component area cleanup; no closing/filling/pruning',
                  skeletonization='skimage skeletonize default Zhang', display_stride=stride),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                skimage=skimage.__version__, matplotlib=matplotlib.__version__, tifffile=tifffile.__version__))
    (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    text = f'''# Exploratory QPI structure report

Source: `{source['path']}`. Source shape/axes: {source['shape']} / {source['axes']}; dtype {source['dtype']}; channels {source['channels']}.
Analysis: {n} × {n} native pixels, {args.transform}, oriented origin ({x}, {y}), channel {args.channel}.
All intensity statistics below describe the selected crop/channel, not the whole slide.

## Intensity inspection
Range: {low:g} to {high:g}. Percentiles (0,1,5,25,50,75,95,99,100): {stats['percentiles']}.
Fractions at observed minimum/maximum: {stats['min_fraction']:.6g} / {stats['max_fraction']:.6g}.
Deterministic quantization sample: {len(levels)} unique values in {sample.size} pixels; median level gap {stats['median_sample_level_gap']}.
Repeated extrema may suggest clipping but can also be background; sampled level spacing is not proof of quantization.
Inspect intensity_diagnostics.png for distribution, broad gradients, periodic striping, and abrupt transitions.
Row/column medians mix background and tissue; no background region was independently identified, and no artifact correction was applied.

## Processing and structural observations
Original values/dtype are saved unchanged after orientation/cropping. Derived operations use float64 without intensity normalization.
Gaussian sigma {args.sigma:g} pixels; reflect boundaries; Sobel derivatives divided by 8; Otsu gradient threshold {threshold:g}.
Removed 8-connected components smaller than {args.min_area} pixels. No filling, closing, branch pruning, or registration.
Foreground fraction: {metrics['foreground_fraction']:.6g}. Primary skeleton: {metrics['primary']}.
Branch counts are branch *pixels*, not distinct junctions; endpoints and components are continuity diagnostics, not anatomical labels.

Stronger smoothing sigma {args.comparison_sigma:g} pixels has threshold {alt_threshold:g} and skeleton {metrics['comparison']}.
Bidirectional nearest-skeleton distance diagnostics (native pixels): {sensitivity}.
Distances include extraction/topology changes and are not measured displacement of corresponding tissue features.
Dense or unrelated centerlines can also have small nearest-neighbor distances.

## Interpretation and required visual review
Inspect five_representations.png and centerline_overlay.png, especially thick/diffuse folds.
Whether gradients highlight tissue or noise, and whether paths are anatomically plausible, requires visual review; numerical extraction alone cannot decide this.
Many short components/endpoints can flag fragmentation. Dense junction pixels can flag branching/noise, but real anatomy can produce both.
Compare both overlays for persistent paths and missing branches. Changes can reflect smoothing, threshold changes, or skeleton instability.
The simplest segmentation here detects high-gradient *bands*. Its skeletons usually trace tissue transitions, not the medial axes of broad tissue folds or open spaces.
Therefore it may retain the boundary-width dependence this experiment seeks to reduce. Low-gradient tissue interiors may be omitted.
No hole filling was used because it could turn closed contours into falsely inferred tissue regions.
Full-resolution TIFFs support inspection beyond the compact figures; overview centerlines are thickened for visibility only, with stride {stride}.
Original/smoothed figures share the crop's 1st–99th percentile display window; gradient display uses its sampled 99th percentile.

## Registration relevance and limits
Persistent paths are candidate registration cues only. No H&E correspondence or improvement over pixel/boundary registration has been tested.
Continuity, branch stability, and agreement with visible anatomy should be reviewed before a separate registration experiment.
For actual fold/open-space medial axes, a validated region mask would be needed; this baseline deliberately makes no tissue-intensity assumption.
Unknown scaling/normalization prevents physical interpretation. No absolute OPD, thickness, refractive index, or dry mass is estimated.
Success or failure does not establish whether this input is calibrated QPI. All lengths are pixels; all intensities are stored/derived numerical units.
'''
    (out/'report.md').write_text(text)
    print(f'Analysis saved to {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
