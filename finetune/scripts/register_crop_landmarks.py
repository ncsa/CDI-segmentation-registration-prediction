#!/usr/bin/env python3
"""Prepare a browser landmark picker, then align one native QPI/H&E center crop."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def fit_similarity(moving, fixed, scale_bounds=(.98, 1.02)):
    """Least-squares orientation-preserving similarity, H&E -> QPI."""
    moving, fixed = np.asarray(moving, float), np.asarray(fixed, float)
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 2 or len(moving) < 3:
        raise ValueError('At least three corresponding xy pairs required')
    if not np.isfinite(moving).all() or not np.isfinite(fixed).all():
        raise ValueError('Nonfinite landmarks')
    a, b = moving-moving.mean(0), fixed-fixed.mean(0)
    if min(np.linalg.svd(a, compute_uv=False)) < 1e-6 or min(np.linalg.svd(b, compute_uv=False)) < 1e-6:
        raise ValueError('Landmarks must span an area, rather than a line')
    u, singular, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1., np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt  # row-vector convention
    unconstrained = float(np.sum(singular*np.diag(correction))/np.sum(a*a))
    scale = float(np.clip(unconstrained, *scale_bounds))
    matrix = np.eye(3)
    matrix[:2, :2] = (scale*rotation).T
    matrix[:2, 2] = fixed.mean(0)-matrix[:2, :2]@moving.mean(0)
    return matrix, scale, unconstrained


def preview(array, qpi=False):
    if qpi:
        low, high = np.percentile(array, [1, 99])
        array = np.uint8(np.clip((array.astype(float)-low)/max(float(high-low), 1e-12), 0, 1)*255)
    image = Image.fromarray(array).convert('RGB')
    image.thumbnail((1600, 1600))
    return image


def prepare(args):
    import tifffile
    from prepare_common_crops import Slide, oriented_tile
    out = args.output_dir
    if out.exists():
        raise ValueError('Choose a new output directory')
    n = args.crop_size
    with Slide(args.qpi_file) as q, Slide(args.he_file) as h:
        qw, qh = q.width, q.height
        if args.transform in ('transpose', 'rotate_cw90'):
            qw, qh = qh, qw
        if n < 1 or n > min(qw, qh, h.width, h.height):
            raise ValueError('Crop must fit both sources without padding')
        qo, ho = [(qw-n)//2, (qh-n)//2], [(h.width-n)//2, (h.height-n)//2]
        qpi = oriented_tile(q, args.transform, *qo, n, n)
        he = h.read(*ho, n, n)
    if qpi.ndim != 2 or he.ndim != 3 or he.shape[2] != 3 or he.dtype != np.uint8:
        raise ValueError('Expected grayscale QPI and uint8 RGB H&E; refusing implicit conversions')
    if not np.isfinite(qpi).all():
        raise ValueError('QPI contains nonfinite values')
    out.mkdir(parents=True)
    tifffile.imwrite(out/'qpi_crop.tif', qpi, photometric='minisblack')
    tifffile.imwrite(out/'he_crop.tif', he, photometric='rgb')
    metadata = dict(crop_size=n, transform=args.transform, qpi_origin_xy=qo, he_origin_xy=ho,
                    qpi_file=str(args.qpi_file.resolve()), he_file=str(args.he_file.resolve()))
    (out/'crop.json').write_text(json.dumps(metadata, indent=2)+'\n')
    urls = []
    for array, is_qpi in [(qpi, True), (he, False)]:
        buffer = io.BytesIO(); preview(array, is_qpi).save(buffer, format='PNG')
        urls.append('data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode())
    html = '''<!doctype html><meta charset="utf-8"><title>Crop landmark alignment</title>
<style>body{font:16px system-ui;margin:20px;background:#eee} .pair{display:flex;gap:20px}.panel{width:48%}canvas{width:100%;cursor:crosshair}button{margin:8px;padding:8px}pre{white-space:pre-wrap}</style>
<h2>Corresponding landmarks: QPI → H&E</h2>
<p>Mark QPI, then its matching H&E location. Repeat for 6–10 distinctive turns/junctions distributed across the crop.
Use your browser zoom for closer inspection. Avoid ambiguous points. Check “evaluation only” BEFORE starting a pair to reserve it from fitting.</p>
<label><input id="held" type="checkbox">Evaluation only</label><button id="undo">Undo last click</button><button id="save">Download landmarks.json</button>
<div id="status"></div><div class="pair"><div class="panel"><h3>QPI</h3><canvas id="q"></canvas></div><div class="panel"><h3>H&E</h3><canvas id="h"></canvas></div></div><pre id="list"></pre>
<script>
const meta=__META__, urls=__URLS__, points=[], canvases=[document.querySelector('#q'),document.querySelector('#h')], images=urls.map(()=>new Image());let pending=null;
function draw(){canvases.forEach((c,i)=>{const ctx=c.getContext('2d');ctx.drawImage(images[i],0,0);points.forEach((p,j)=>mark(ctx,p[i===0?'qpi_xy':'he_xy'],j+1,p.evaluation));if(i===0&&pending)mark(ctx,pending.xy,points.length+1,pending.evaluation)});document.querySelector('#status').textContent=pending?'Select matching H&E location':'Select QPI location';document.querySelector('#list').textContent=JSON.stringify(points,null,2)}
function mark(ctx,p,label,held){let x=(p[0]+.5)*ctx.canvas.width/meta.crop_size-.5,y=(p[1]+.5)*ctx.canvas.height/meta.crop_size-.5;ctx.strokeStyle=held?'cyan':'#ff4444';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,7,0,7);ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.font='20px sans-serif';ctx.fillText(label,x+9,y-9)}
images.forEach((im,i)=>{im.onload=()=>{canvases[i].width=im.width;canvases[i].height=im.height;if(images.every(x=>x.complete&&x.naturalWidth))draw()};im.src=urls[i]});
canvases.forEach((c,i)=>c.onclick=e=>{if((i===0&&pending)||(i===1&&!pending))return;let r=c.getBoundingClientRect(),xy=[(e.clientX-r.left)/r.width*meta.crop_size-.5,(e.clientY-r.top)/r.height*meta.crop_size-.5].map(v=>Math.max(0,Math.min(meta.crop_size-1,v)));if(i===0)pending={xy,evaluation:document.querySelector('#held').checked};else{points.push({qpi_xy:pending.xy,he_xy:xy,evaluation:pending.evaluation});pending=null}draw()});
document.querySelector('#undo').onclick=()=>{if(pending)pending=null;else if(points.length){let p=points.pop();pending={xy:p.qpi_xy,evaluation:p.evaluation}}draw()};
document.querySelector('#save').onclick=()=>{if(pending){alert('Complete or undo the unfinished pair');return}if(points.filter(p=>!p.evaluation).length<3){alert('Need at least three fitting pairs');return}let blob=new Blob([JSON.stringify({crop:meta,points},null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='landmarks.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
</script>'''
    (out/'pick_landmarks.html').write_text(html.replace('__META__', json.dumps(metadata)).replace('__URLS__', json.dumps(urls)))
    print(f'Open {out / "pick_landmarks.html"} in a browser; download landmarks.json, then run apply.')


def apply(args):
    import tifffile
    from scipy import ndimage
    out = args.crop_dir
    if (out/'alignment').exists():
        raise ValueError('alignment directory exists; preserve it before rerunning')
    metadata = json.loads((out/'crop.json').read_text())
    annotations = json.loads(args.landmarks.read_text())
    if annotations['crop'] != metadata:
        raise ValueError('Landmarks belong to a different crop')
    points = annotations['points']
    q = np.array([p['qpi_xy'] for p in points], float)
    h = np.array([p['he_xy'] for p in points], float)
    n = metadata['crop_size']
    if q.shape != h.shape or q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all() or not np.isfinite(h).all() or np.any(q<0) or np.any(h<0) or np.any(q>n-1) or np.any(h>n-1):
        raise ValueError('Invalid or out-of-bounds landmarks')
    fitting = np.array([not p.get('evaluation', False) for p in points])
    matrix, scale, unconstrained = fit_similarity(h[fitting], q[fitting], (args.scale_min, args.scale_max))
    inverse = np.linalg.inv(matrix)
    error_before = np.linalg.norm(h-q, axis=1)
    error_after = np.linalg.norm(h@matrix[:2,:2].T+matrix[:2,2]-q, axis=1)
    he = tifffile.imread(out/'he_crop.tif'); qpi = tifffile.imread(out/'qpi_crop.tif')
    aligned = np.empty_like(he)
    # scipy uses y,x coordinates and an output->input transform.
    linear = inverse[:2,:2][::-1, ::-1]; offset = inverse[:2,2][::-1]
    for channel in range(3):
        aligned[:,:,channel] = ndimage.affine_transform(he[:,:,channel], linear, offset, output_shape=(n,n), order=1, mode='constant', cval=0, prefilter=False)
    # Require all bilinear source support to lie within the original crop.
    valid = ndimage.affine_transform(np.ones((n,n), np.uint8), linear, offset, output_shape=(n,n), order=1, mode='constant', cval=0, prefilter=False)
    dest = out/'alignment'; dest.mkdir()
    tifffile.imwrite(dest/'he_aligned.tif', aligned, photometric='rgb')
    tifffile.imwrite(dest/'valid_overlap.tif', valid, photometric='minisblack')
    qp = preview(qpi, True)
    for label, data in [('before', he), ('after', aligned)]:
        hp = preview(data)
        sheet = Image.new('RGB', (qp.width*3, qp.height+30), 'white')
        for i, (title, panel) in enumerate([('QPI', qp), ('H&E', hp), ('50/50 overlay', Image.blend(qp,hp,.5))]):
            sheet.paste(panel,(i*qp.width,30)); ImageDraw.Draw(sheet).text((i*qp.width+8,8),title,fill='black')
        sheet.save(dest/f'{label}.jpg',quality=95)
    report = dict(crop=metadata, HE_to_QPI=matrix.tolist(), QPI_to_HE=inverse.tolist(),
                  scale=scale, unconstrained_scale=unconstrained, scale_bounds=[args.scale_min,args.scale_max],
                  landmark_errors_before_pixels=error_before.tolist(), landmark_errors_after_pixels=error_after.tolist(),
                  fitting=fitting.tolist(), overlap_fraction=float(valid.mean()),
                  note='Manual crop-specific similarity; residuals are not proof of pixel correspondence. Exclude invalid overlap from training.')
    (dest/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    (dest/'landmarks.json').write_text(json.dumps(annotations,indent=2)+'\n')
    lines=['# Landmark alignment','',f'Scale: {scale:.6f}; unconstrained estimate: {unconstrained:.6f}.',f'Valid overlap: {valid.mean():.3%}.','']
    for label, selection in [('Fitting',fitting),('Reserved evaluation',~fitting)]:
        lines.append(f'{label}: {selection.sum()} pairs; '+(f'mean error {error_before[selection].mean():.2f} → {error_after[selection].mean():.2f} px; maximum after {error_after[selection].max():.2f} px.' if selection.any() else 'not available.'))
    lines += ['', 'Inspect after.jpg and native TIFFs. Local deformation and annotation uncertainty remain. No automatic training-quality acceptance is made. QPI crop remains numerically unchanged; H&E is bilinearly resampled once. valid_overlap.tif marks source coverage only, not tissue or alignment quality.']
    (dest/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--qpi-file',type=Path,required=True); prep.add_argument('--he-file',type=Path,required=True)
    prep.add_argument('--output-dir',type=Path,required=True); prep.add_argument('--crop-size',type=int,default=8096)
    prep.add_argument('--transform',choices=['identity','transpose','rotate_cw90','flip_lr'],default='transpose')
    run=sub.add_parser('apply'); run.add_argument('--crop-dir',type=Path,required=True); run.add_argument('--landmarks',type=Path,required=True)
    run.add_argument('--scale-min',type=float,default=.98); run.add_argument('--scale-max',type=float,default=1.02)
    args=parser.parse_args()
    if args.command=='apply' and not (0<args.scale_min<=args.scale_max): parser.error('Invalid scale bounds')
    try:
        (prepare if args.command=='prepare' else apply)(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__=='__main__': main()
