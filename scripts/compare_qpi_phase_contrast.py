#!/usr/bin/env python3
"""Render an already oriented QPI crop and create portable comparison PNGs.

No cropping, transposition, smoothing, segmentation, or grid correction is applied.
The optical model matches qpi_to_phase_contrast.py; phase scaling is assumed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw


def window(a):
    return [float(v) for v in np.percentile(a, [1, 99])]


def preview(a, limits):
    lo, hi = limits
    return Image.fromarray(np.uint8(np.rint(
        np.clip((a.astype(np.float32)-lo)/max(hi-lo, 1e-12), 0, 1)*255)))


def sheet(images, labels, path, side):
    canvas = Image.new('RGB', (side*len(images), side+44), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(zip(images, labels)):
        canvas.paste(im.resize((side, side), Image.Resampling.LANCZOS), (i*side, 44))
        draw.text((i*side+8, 8), label, fill='black')
    canvas.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crop-file', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--phase-span-radians', type=float, default=1.)
    p.add_argument('--reference-amplitude', type=float, default=.3)
    p.add_argument('--detail-size', type=int, default=768)
    args = p.parse_args()
    if not np.isfinite(args.phase_span_radians) or args.phase_span_radians <= 0:
        p.error('phase span must be finite and positive')
    if not np.isfinite(args.reference_amplitude) or not 0 <= args.reference_amplitude <= 1:
        p.error('reference amplitude must be between zero and one')
    if args.detail_size < 16:
        p.error('detail size must be at least 16')
    if args.output_dir.exists():
        p.error('Choose a new output directory to preserve earlier results')
    qpi = tifffile.imread(args.crop_file)
    if qpi.ndim != 2 or min(qpi.shape) < 16 or not np.isfinite(qpi).all():
        p.error('Expected a finite, two-dimensional grayscale crop')
    lo, hi = window(qpi)
    if hi <= lo:
        p.error('No usable percentile range for assumed phase scaling')
    median = float(np.median(qpi))
    out = args.output_dir
    out.mkdir(parents=True)
    # Process rows in chunks to avoid full-size complex intermediate arrays.
    def field(rows):
        phase = (rows.astype(np.float64)-median)/(hi-lo)*args.phase_span_radians
        return np.exp(1j*phase)
    total = 0j
    for y in range(0, len(qpi), 128):
        total += field(qpi[y:y+128]).sum()
    direct = total/qpi.size
    arrays = [qpi]
    limits = [window(qpi)]
    names = ['QPI', 'plus90', 'minus90']
    for name, shift in zip(names[1:], [np.pi/2, -np.pi/2]):
        a = tifffile.memmap(out/f'{name}_intensity_float32.tif',
                           shape=qpi.shape, dtype='float32', photometric='minisblack')
        reference = (args.reference_amplitude*np.exp(1j*shift)-1)*direct
        for y in range(0, len(qpi), 128):
            a[y:y+128] = np.abs(field(qpi[y:y+128])+reference)**2
        a.flush()
        arrays.append(a)
        limits.append(window(a))
    common = [min(v[0] for v in limits[1:]), max(v[1] for v in limits[1:])]
    for name, a, lim in zip(names, arrays, limits):
        preview(a, lim).save(out/f'{name}_display.png')
    images = [preview(a, lim) for a, lim in zip(arrays, limits)]
    sheet(images, ['QPI: p1-p99', 'plus90: own p1-p99', 'minus90: own p1-p99'],
          out/'overview_stretched.png', 900)
    sheet([images[0], preview(arrays[1], common), preview(arrays[2], common)],
          ['QPI: p1-p99', 'plus90: shared scale', 'minus90: shared scale'],
          out/'overview_common_scale.png', 900)
    # Fixed spatial coverage, not inferred anatomical labels. Coordinates saved.
    h, w = qpi.shape
    n = min(args.detail_size, h, w)
    regions = []
    marked = images[0].convert('RGB')
    draw = ImageDraw.Draw(marked)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 2, figsize=(13, 15))
    for i, (fx, fy) in enumerate([(.5,.5), (.25,.25), (.75,.25), (.25,.75), (.75,.75)]):
        x = max(0, min(w-n, round(fx*w-n/2)))
        y = max(0, min(h-n, round(fy*h-n/2)))
        box = (x, y, x+n, y+n)
        draw.rectangle(box, outline='red', width=max(2, w//1500))
        draw.text((x+8, y+8), f'R{i+1}', fill='red', stroke_width=1)
        regions.append(dict(name=f'R{i+1}', box_xyxy=list(box), profile_y=y+n//2))
        cropped = [a[y:y+n, x:x+n] for a in arrays]
        sheet([preview(a, lim) for a, lim in zip(cropped, limits)],
              ['QPI', 'plus90: own scale', 'minus90: own scale'],
              out/f'R{i+1}_stretched.png', n)
        sheet([preview(cropped[0], limits[0])]+[preview(a, common) for a in cropped[1:]],
              ['QPI', 'plus90: shared scale', 'minus90: shared scale'],
              out/f'R{i+1}_common_scale.png', n)
        profiles = [a[n//2].astype(float) for a in cropped]
        np.savetxt(out/f'R{i+1}_profiles.csv',
                   np.column_stack([np.arange(x,x+n)]+profiles), delimiter=',',
                   header='crop_x,qpi_stored_units,plus90_intensity,minus90_intensity', comments='')
        axes[i,0].plot(np.arange(x,x+n), profiles[0], linewidth=.7)
        axes[i,0].set_ylabel(f'R{i+1}: stored QPI units')
        for name, profile in zip(names[1:], profiles[1:]):
            axes[i,1].plot(np.arange(x,x+n), profile, label=name, linewidth=.7)
        axes[i,1].set_ylabel('Synthetic intensity')
        axes[i,1].legend()
    for ax in axes.flat:
        ax.set_xlabel('x in original crop (pixels)')
    fig.suptitle('Horizontal center-row profiles; spatial samples, not annotated boundaries')
    fig.tight_layout()
    fig.savefig(out/'profiles.png', dpi=140)
    plt.close(fig)
    marked.thumbnail((1600,1600))
    marked.save(out/'region_locations.png')
    report = dict(source=str(args.crop_file.resolve()), shape=list(qpi.shape), dtype=str(qpi.dtype),
                  input_percentiles_1_99=[lo,hi], input_median=median,
                  assumed_phase_span_radians=args.phase_span_radians,
                  reference_amplitude=args.reference_amplitude,
                  direct_field_real_imag=[direct.real,direct.imag],
                  display_windows=dict(zip(names, limits)), common_pc_window=common,
                  regions=regions, preprocessing='None; input crop already oriented',
                  model='Pure phase; image-wide DC reference shifted +/-pi/2 and attenuated',
                  limitations=['Phase scale is assumed, not measured.',
                               'No finite aperture, annular illumination, or absorption model.',
                               'Regions and profile lines are spatial samples, not anatomical labels.',
                               'Display PNGs are uint8 percentile-scaled; intensity TIFFs retain float32.',
                               'No H&E correspondence, calibration, or model improvement is established.'])
    (out/'parameters.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Saved comparisons to {out}', flush=True)


if __name__ == '__main__':
    main()
