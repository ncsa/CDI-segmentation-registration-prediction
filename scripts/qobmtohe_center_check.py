#!/usr/bin/env python3
"""Compare one native QPI crop, zero-shot qOBMtoHE, and its paired H&E field."""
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
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--invert-qpi', action='store_true', help='Invert normalized QPI for the inverted checkpoint')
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
    # Preserve the native crop dimensions; normalize intensities only.
    import torch
    from upit.models.cyclegan import resnet_generator
    low_input, high_input = float(qpi_tile.min()), float(qpi_tile.max())
    normalized = ((qpi_tile.astype(np.float32)-low_input) /
                  max(high_input-low_input, 1e-12))
    if args.invert_qpi:
        normalized = 1-normalized
    Image.fromarray(np.rint(normalized*255).astype(np.uint8)).save(output/'model_input.png')
    model_input = torch.from_numpy(normalized.copy()).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)*2-1
    print(f'Loading checkpoint: {args.checkpoint}', flush=True)
    saved = torch.load(args.checkpoint, map_location='cpu')
    state = saved['model']
    # Domain A is qOBM; G_B maps A to H&E, as in UPIT inference.
    generator_state = {key[len('G_B.'):]: value for key, value in state.items()
                       if key.startswith('G_B.')}
    model = resnet_generator(3, 3, n_blocks=12)
    model.load_state_dict(generator_state, strict=True)
    model.eval().to(args.device)
    print(f'Inference on {args.device}: {tuple(model_input.shape)}', flush=True)
    with torch.inference_mode():
        generated = model(model_input.to(args.device))[0].cpu()
    pixels = (generated.permute(1, 2, 0).numpy()+1)/2
    prediction = Image.fromarray(np.rint(np.clip(pixels, 0, 1)*255).astype(np.uint8))
    prediction_path = output/'virtual_he.png'
    prediction.save(prediction_path)
    low, high = np.percentile(qpi_tile, [1, 99])
    display = (255*np.clip((qpi_tile.astype(float)-low)/max(high-low, 1e-12), 0, 1)).astype('uint8')
    panel = Image.new('RGB', (3*size, size+28), 'white')
    draw = ImageDraw.Draw(panel)
    for i, (label, image) in enumerate([
        ('QPI', Image.fromarray(display)),
        ('qOBMtoHE zero-shot', prediction),
        ('Real H&E', Image.fromarray(he_tile)),
    ]):
        draw.text((i*size+8, 6), label, fill='black')
        panel.paste(image, (i*size, 28))
    panel.save(output/'comparison.png')
    print(f'Saved comparison: {output / "comparison.png"}', flush=True)
    (output/'crop.json').write_text(json.dumps(dict(
        qpi_file=str(args.qpi_file), he_file=str(args.he_file), qpi_transform=args.transform,
        crop_size=size, common_grid_origin_xy=[x, y], oriented_qpi_origin_xy=[qx, qy],
        he_origin_xy=[hx, hy], checkpoint=str(args.checkpoint),
        prediction_file=str(prediction_path),
        inference='qOBMtoHE combined inverted checkpoint, G_B, 12 residual blocks',
        device=args.device, invert_qpi=args.invert_qpi,
        prediction_shape=list(pixels.shape),
        input_linear_range=[low_input, high_input],
        input_tensor_shape=list(model_input.shape),
        crop_selection='Center of each oriented slide; orientation only, residual registration not applied'), indent=2)+'\n')


if __name__ == '__main__':
    main()
