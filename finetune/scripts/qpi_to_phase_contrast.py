#!/usr/bin/env python3
"""Native-resolution synthetic phase contrast using an ideal DC phase plate.

Pure-phase object, unit illumination, no absorption or finite-aperture model.
The DC field is attenuated and shifted by +/- pi/2. This is an idealized
rendering, not a reconstruction of a particular phase-contrast microscope.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from prepare_common_crops import Slide, oriented_tile


def render(phase, shift, attenuation):
    field = np.exp(1j * phase)
    direct = field.mean()
    return np.abs(field + (attenuation * np.exp(1j * shift) - 1) * direct)**2


def display(values):
    low, high = np.percentile(values, [1, 99])
    pixels = np.clip((values-low)/max(float(high-low), 1e-12), 0, 1)
    return Image.fromarray(np.rint(pixels*255).astype(np.uint8)).convert('RGB')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qpi-file', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--crop-size', type=int, required=True)
    p.add_argument('--transform', choices=['identity', 'transpose', 'rotate_cw90', 'flip_lr'], required=True)
    p.add_argument('--phase-units', choices=['radians', 'uncalibrated'], required=True)
    p.add_argument('--phase-span-radians', type=float, default=1.0,
                   help='Exploratory phase span between input percentiles 1 and 99; uncalibrated mode only')
    p.add_argument('--reference-amplitude', type=float, default=0.3)
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    size = args.crop_size
    with Slide(args.qpi_file) as slide:
        w, h = slide.width, slide.height
        if args.transform in ('transpose', 'rotate_cw90'):
            w, h = h, w
        x, y = (w-size)//2, (h-size)//2
        qpi = oriented_tile(slide, args.transform, x, y, size, size)
    tifffile.imwrite(out/'qpi_center.tif', qpi, photometric='minisblack')
    phase = qpi.astype(np.float32)
    low, high = np.percentile(phase, [1, 99])
    if args.phase_units == 'uncalibrated':
        # Linear conversion only: do not clip, smooth, or remove grids.
        phase = (phase-low)/max(float(high-low), 1e-12)*args.phase_span_radians
    phase -= np.median(phase)
    panels = [('QPI', display(qpi))]
    for name, shift in [('plus90', np.pi/2), ('minus90', -np.pi/2)]:
        intensity = render(phase, shift, args.reference_amplitude).astype(np.float32)
        tifffile.imwrite(out/f'phase_contrast_{name}.tif', intensity, photometric='minisblack')
        image = display(intensity)
        image.save(out/f'phase_contrast_{name}.jpg', quality=95, subsampling=0)
        panels.append((f'Synthetic PC: {name}', image))
    sheet = Image.new('RGB', (3*size, size+28), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate(panels):
        sheet.paste(image, (i*size, 28))
        draw.text((i*size+8, 6), label, fill='black')
    sheet.save(out/'comparison.jpg', quality=95, subsampling=0)
    report = dict(qpi_file=str(args.qpi_file), transform=args.transform,
                  crop_size=size, oriented_crop_origin_xy=[x, y],
                  phase_units=args.phase_units,
                  phase_span_radians=args.phase_span_radians if args.phase_units == 'uncalibrated' else None,
                  input_percentiles_1_99=[float(low), float(high)],
                  reference_amplitude=args.reference_amplitude,
                  model='Pure-phase object; only DC field attenuated and shifted by +/- pi/2',
                  limitations='No microscope calibration, finite aperture, annular illumination, or absorption',
                  display='Each panel independently scaled at percentiles 1 and 99; TIFF intensities unscaled')
    (out/'parameters.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'Saved {out / "comparison.jpg"}', flush=True)


if __name__ == '__main__':
    main()
