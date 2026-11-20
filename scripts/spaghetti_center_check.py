#!/usr/bin/env python3
"""Compare one native QPI crop, zero-shot SPAGHETTI, and its paired H&E field."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import tifffile

from prepare_common_crops import Slide, oriented_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qpi-file', type=Path, required=True)
    parser.add_argument('--he-file', type=Path, required=True)
    parser.add_argument('--transform', choices=['identity', 'transpose', 'rotate_cw90', 'flip_lr'], required=True)
    parser.add_argument('--crop-size', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    size = args.crop_size
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    with Slide(args.qpi_file) as qpi, Slide(args.he_file) as he:
        qw, qh = qpi.width, qpi.height
        if args.transform in ('transpose', 'rotate_cw90'):
            qw, qh = qh, qw
        w, h = min(qw, he.width), min(qh, he.height)
        if not 0 < size <= min(w, h):
            parser.error(f'Crop size must fit the {w} x {h} shared field')
        x, y = (w-size)//2, (h-size)//2
        qx, qy = (qw-w)//2+x, (qh-h)//2+y
        hx, hy = (he.width-w)//2+x, (he.height-h)//2+y
        qpi_tile = oriented_tile(qpi, args.transform, qx, qy, size, size)
        he_tile = he.read(hx, hy, size, size)

    qpi_path = output/'qpi.tif'
    tifffile.imwrite(qpi_path, qpi_tile, photometric='minisblack')
    tifffile.imwrite(output/'real_he.tif', he_tile, photometric='rgb')
    # SPAGHETTI's default CLI transform resizes to 256x256.
    # Supply a native-resolution RGB tensor normalized to the expected [-1,1].
    import torch
    from spaghetti.inferences import Spaghetti
    low_input, high_input = float(qpi_tile.min()), float(qpi_tile.max())
    model_input = ((qpi_tile.astype(np.float32)-low_input) /
                   max(high_input-low_input, 1e-12))
    model_input = torch.from_numpy(model_input).unsqueeze(0).repeat(3, 1, 1) * 2 - 1
    model = Spaghetti(str(args.checkpoint))
    generated = model.inference([model_input], names=['qpi'], save_path=None)[0]
    pixels = generated.permute(1, 2, 0).numpy()
    prediction = Image.fromarray(np.rint(np.clip(pixels, 0, 1)*255).astype(np.uint8))
    prediction_path = output/'virtual_he.png'
    prediction.save(prediction_path)
    if prediction.size != (size, size):
        raise ValueError(f'SPAGHETTI returned {prediction.size}, expected {(size, size)}')
    low, high = np.percentile(qpi_tile, [1, 99])
    display = (255*np.clip((qpi_tile.astype(float)-low)/max(high-low, 1e-12), 0, 1)).astype('uint8')
    panel = Image.new('RGB', (3*size, size+28), 'white')
    draw = ImageDraw.Draw(panel)
    for i, (label, image) in enumerate([
        ('QPI', Image.fromarray(display)),
        ('SPAGHETTI zero-shot', prediction),
        ('Real H&E', Image.fromarray(he_tile)),
    ]):
        draw.text((i*size+8, 6), label, fill='black')
        panel.paste(image, (i*size, 28))
    panel.save(output/'comparison.png')
    (output/'crop.json').write_text(json.dumps(dict(
        qpi_file=str(args.qpi_file), he_file=str(args.he_file), qpi_transform=args.transform,
        crop_size=size, common_grid_origin_xy=[x, y], oriented_qpi_origin_xy=[qx, qy],
        he_origin_xy=[hx, hy], checkpoint=str(args.checkpoint),
        prediction_file=str(prediction_path),
        inference='SPAGHETTI Python API with native-resolution tensor',
        input_linear_range=[low_input, high_input],
        input_tensor_shape=list(model_input.shape),
        crop_selection='Center of each oriented slide; orientation only, residual registration not applied'), indent=2)+'\n')


if __name__ == '__main__':
    main()
