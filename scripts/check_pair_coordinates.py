#!/usr/bin/env python3
"""Inspect ORIGINAL TIFF pair coordinates, independent of registration acceptance.

Requires numpy, tifffile, zarr<3, dask, Pillow, opencv-python-headless
(available in the pinned palom environment). No fitting/warping of image pixels.
Output directory must exist. See COORDINATE_CHECK.md for the two-step workflow.
"""
import argparse
import contextlib
import csv
import io
import base64
import json
import math
from pathlib import Path
import re
import sys

import cv2
import dask.array as da
import numpy as np
from PIL import Image, ImageDraw
import tifffile
import zarr

LANDMARK_FIELDS = ['pair_id', 'landmark_id', 'qpi_x', 'qpi_y', 'he_x', 'he_y']


@contextlib.contextmanager
def open_image(path):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        store = series.aszarr()
        try:
            array = da.from_zarr(zarr.open(store, mode='r'))
            axes = series.axes
            for i in range(len(axes)-1, -1, -1):
                if axes[i] not in 'YXCS':
                    if array.shape[i] != 1:
                        raise ValueError(f'Unsupported stack: {axes}')
                    array = da.take(array, 0, axis=i)
                    axes = axes[:i]+axes[i+1:]
            array = array.transpose([i for i, a in enumerate(axes) if a in 'CS']+
                                    [axes.index('Y'), axes.index('X')])
            yield array.reshape((-1, array.shape[-2], array.shape[-1]))
        finally:
            store.close()


def qpi_display(raw, bounds=None):
    valid = np.isfinite(raw) & (raw != 0)
    if bounds is None:
        bounds = np.percentile(raw[valid], [1, 99]) if valid.any() else [0, 1]
    low, high = map(float, bounds)
    if high <= low:
        high = low+1
    scaled = (np.clip((np.nan_to_num(raw.astype('float32'), nan=low)-low)/(high-low), 0, 1)*255).astype('uint8')
    # Contrast enhancement is display-only; zeros remain identifiable as padding.
    enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(scaled)
    enhanced[~valid] = 0
    return Image.fromarray(enhanced).convert('RGB'), [low, high]


def get_thumbnail(array, mod, size):
    factor = max(1, math.ceil(max(array.shape[-2:])/size))
    thumb = da.coarsen(np.mean, array.rechunk((1, 1024, 1024)),
                       {1: factor, 2: factor}, trim_excess=True).compute(scheduler='synchronous')
    if mod == 'qpi':
        image, bounds = qpi_display(thumb[0])
    else:
        image = Image.fromarray(thumb.transpose(1, 2, 0).clip(0, 255).astype('uint8'))
        bounds = None
    return image, factor, bounds


def encode_image(image):
    stream = io.BytesIO()
    image.save(stream, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')


def crop(array, x, y, size):
    h, w = array.shape[-2:]
    if not np.isfinite([x, y]).all() or not (0 <= x < w and 0 <= y < h):
        raise ValueError(f'Center {(x,y)} outside image {w}x{h}')
    size = min(size, h, w)
    x0 = min(w-size, max(0, round(x-size/2)))
    y0 = min(h-size, max(0, round(y-size/2)))
    data = array[:, y0:y0+size, x0:x0+size].compute(scheduler='synchronous')
    return data, x0, y0


def crop_sheet(qpi, he, points, path, size, bounds):
    sheet = Image.new('RGB', (size*2, len(points)*(size+55)), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, point in enumerate(points):
        for col, (mod, array) in enumerate([('qpi', qpi), ('he', he)]):
            x, y = float(point[f'{mod}_x']), float(point[f'{mod}_y'])
            raw, x0, y0 = crop(array, x, y, size)
            if mod == 'qpi':
                image, _ = qpi_display(raw[0], bounds)
            else:
                image = Image.fromarray(raw.transpose(1, 2, 0))
            left, top = col*size, index*(size+55)
            draw.text((left+5, top+5), f'{point["landmark_id"]} {mod.upper()} x0={x0}, y0={y0}', fill='black')
            draw.text((left+5, top+22), f'center=({x:.1f},{y:.1f}); no warp, no crop resizing', fill='black')
            sheet.paste(image, (left, top+55))
            # Explicitly mark the selected point, including boundary-clamped crops.
            px, py = left+x-x0, top+55+y-y0
            draw.line((px-7, py, px+7, py), fill='red', width=1)
            draw.line((px, py-7, px, py+7), fill='red', width=1)
    sheet.save(path, quality=94)


def landmark_report(points, qshape, hshape):
    q = np.array([[float(p['qpi_x']), float(p['qpi_y'])] for p in points])
    h = np.array([[float(p['he_x']), float(p['he_y'])] for p in points])
    if not np.isfinite(q).all() or not np.isfinite(h).all():
        raise ValueError('Landmarks must be finite')
    for xy, shape in [(q, qshape), (h, hshape)]:
        if np.any(xy < 0) or np.any(xy[:, 0] >= shape[1]) or np.any(xy[:, 1] >= shape[0]):
            raise ValueError('Landmark outside original image dimensions')
    offset = np.median(q-h, axis=0)
    residual = np.linalg.norm(q-(h+offset), axis=1)
    return dict(direction='HE_xy_to_QPI_xy', landmarks=len(points),
                raw_offsets_xy=(q-h).tolist(), median_translation_xy=offset.tolist(),
                residuals_after_translation_px=residual.tolist(),
                qpi_landmark_span_xy=np.ptp(q, axis=0).tolist(),
                interpretation='Descriptive only. Click precision and spatial coverage limit conclusions. No transform applied.')


HTML = r'''<!doctype html><html><head><meta charset="utf-8"><title>Original pair coordinate check</title>
<style>body{font:16px system-ui;margin:20px;background:#f4f5f7;color:#17202b}button,select,input{font:inherit;margin:5px;padding:6px} .row{display:flex;gap:16px;align-items:flex-start}.pane{width:49%}.frame{position:relative;display:inline-block;width:100%}.frame img{display:block;width:100%;height:auto}.dot{position:absolute;width:12px;height:12px;border:2px solid red;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none;background:#ffffff70} .caption{min-height:45px}pre{white-space:pre-wrap}#notice{color:#a12800} table{border-collapse:collapse}td,th{padding:5px;border-bottom:1px solid #ccc}</style></head><body>
<h1>Original QPI / H&amp;E coordinate check</h1>
<p>No palom transforms are applied. Select the same distinctive landmark on QPI, then H&amp;E. Choose at least 4–6 well-separated landmarks per pair. Overview clicks are approximate; inspect native crops afterward.</p>
<select id="pairs" aria-label="Pair"></select><button id="undo">Undo last point</button><button id="download">Download landmarks.tsv</button><label>Reload saved TSV <input id="load" type="file" accept=".tsv"></label>
<p id="notice"></p><div class="row"><section class="pane"><h2>QPI, display contrast enhanced</h2><div id="qcap" class="caption"></div><div class="frame" id="qframe"><img id="qimg" alt="Original QPI thumbnail"></div></section><section class="pane"><h2>Original H&amp;E</h2><div id="hcap" class="caption"></div><div class="frame" id="hframe"><img id="himg" alt="Original H&E thumbnail"></div></section></div>
<p id="progress"></p><table><thead><tr><th>Pair</th><th>Point</th><th>QPI x,y</th><th>H&amp;E x,y</th></tr></thead><tbody id="points"></tbody></table>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent), select=document.getElementById('pairs');
let marks=__MARKS__, pending=null;
data.forEach((p,i)=>{let o=document.createElement('option');o.value=i;o.textContent=p.pair_id+(p.error?' — error':'');select.append(o)});
function current(){return data[Number(select.value)]}
function marker(frame,point,mod,p){const d=document.createElement('span');d.className='dot';d.style.left=((point[mod+'_x']-(p[mod+'_factor']-1)/2)/p[mod+'_factor']+.5)/p[mod+'_tw']*100+'%';d.style.top=((point[mod+'_y']-(p[mod+'_factor']-1)/2)/p[mod+'_factor']+.5)/p[mod+'_th']*100+'%';frame.append(d)}
function refresh(){let p=current();if(!p)return;document.getElementById('notice').textContent=p.error||'Download your TSV before closing. No automatic alignment or pass/fail classification.';
for(const [mod,short] of [['qpi','q'],['he','h']]){let img=document.getElementById(short+'img');if(p[mod+'_image'])img.src=p[mod+'_image'];else img.removeAttribute('src');document.getElementById(short+'cap').textContent=p.error?'':`${p[mod+'_w']} × ${p[mod+'_h']} original pixels; thumbnail mean-pool factor ${p[mod+'_factor']}`;let f=document.getElementById(short+'frame');f.querySelectorAll('.dot').forEach(e=>e.remove());marks.filter(m=>m.pair_id===p.pair_id).forEach(m=>marker(f,m,mod,p));if(pending&&mod==='qpi')marker(f,pending,mod,p)}
document.getElementById('progress').textContent=pending?'Now click the corresponding H&E landmark.':'Click QPI to start a new landmark.';let tbody=document.getElementById('points');tbody.replaceChildren();marks.forEach(m=>{let tr=document.createElement('tr');[m.pair_id,m.landmark_id,`${m.qpi_x}, ${m.qpi_y}`,`${m.he_x}, ${m.he_y}`].forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});tbody.append(tr)})}
for(const [mod,short] of [['qpi','q'],['he','h']])document.getElementById(short+'img').onclick=e=>{let p=current();if(p.error)return;if(mod==='he'&&!pending){alert('Click the QPI landmark first.');return}let r=e.target.getBoundingClientRect(),x=((e.clientX-r.left)/r.width*p[mod+'_tw']-.5)*p[mod+'_factor']+(p[mod+'_factor']-1)/2,y=((e.clientY-r.top)/r.height*p[mod+'_th']-.5)*p[mod+'_factor']+(p[mod+'_factor']-1)/2;x=Math.max(0,Math.min(p[mod+'_w']-1,x));y=Math.max(0,Math.min(p[mod+'_h']-1,y));if(mod==='qpi')pending={pair_id:p.pair_id,landmark_id:'L'+(1+Math.max(0,...marks.filter(m=>m.pair_id===p.pair_id).map(m=>Number(m.landmark_id.replace(/^L/,''))||0))),qpi_x:x.toFixed(2),qpi_y:y.toFixed(2)};else{marks.push({...pending,he_x:x.toFixed(2),he_y:y.toFixed(2)});pending=null}refresh()};
select.onchange=()=>{pending=null;refresh()};document.getElementById('undo').onclick=()=>{if(pending)pending=null;else{let p=current();for(let i=marks.length-1;i>=0;i--)if(marks[i].pair_id===p.pair_id){marks.splice(i,1);break}}refresh()};
document.getElementById('download').onclick=()=>{const fields=['pair_id','landmark_id','qpi_x','qpi_y','he_x','he_y'];let text=fields.join('\t')+'\n'+marks.map(m=>fields.map(k=>m[k]).join('\t')).join('\n')+'\n';let url=URL.createObjectURL(new Blob([text],{type:'text/tab-separated-values'}));let a=document.createElement('a');a.href=url;a.download='landmarks.tsv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
document.getElementById('load').onchange=async e=>{try{let lines=(await e.target.files[0].text()).trim().split(/\r?\n/),keys=lines.shift().split('\t');const required=['pair_id','landmark_id','qpi_x','qpi_y','he_x','he_y'];if(required.some(k=>!keys.includes(k)))throw Error('Missing columns');let loaded=lines.filter(Boolean).map(l=>Object.fromEntries(l.split('\t').map((v,i)=>[keys[i],v])));if(loaded.some(m=>!data.some(p=>p.pair_id===m.pair_id)||required.slice(2).some(k=>!Number.isFinite(Number(m[k])))))throw Error('Invalid landmark data');marks=loaded;pending=null;refresh()}catch(err){alert(err.message)}};refresh();
</script></body></html>'''


def write_tsv(path, fields, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--landmarks', type=Path, help='TSV exported by original_pairs.html')
    parser.add_argument('--pair-id', action='append')
    parser.add_argument('--thumbnail-size', type=int, default=1800)
    parser.add_argument('--crop-size', type=int, default=512)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if not args.output_dir.is_dir():
        parser.error('Create output directory with mkdir -p before running')
    if args.thumbnail_size < 256 or not 64 <= args.crop_size <= 2048:
        parser.error('thumbnail-size >=256; crop-size between 64 and 2048 required')
    with args.manifest.open() as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if not {'pair_id', 'qpi_path', 'he_path'} <= set(reader.fieldnames or []):
            parser.error('Manifest needs pair_id, qpi_path, he_path')
        rows = list(reader)
    ids = [r['pair_id'] for r in rows]
    if len(ids) != len(set(ids)):
        parser.error('Duplicate pair IDs')
    if args.pair_id:
        if set(args.pair_id)-set(ids):
            parser.error('Unknown requested pair ID')
        rows = [r for r in rows if r['pair_id'] in args.pair_id]
    points = []
    if args.landmarks:
        with args.landmarks.open() as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            if not set(LANDMARK_FIELDS) <= set(reader.fieldnames or []):
                parser.error('Landmark TSV has missing columns')
            points = [{k: r[k] for k in LANDMARK_FIELDS} for r in reader]
        if any(p['pair_id'] not in ids for p in points):
            parser.error('Landmarks contain unknown pair IDs')
        if len({(p['pair_id'], p['landmark_id']) for p in points}) != len(points):
            parser.error('Duplicate landmark IDs within pair')
    out = args.output_dir.resolve()
    if not args.overwrite and any(out.iterdir()):
        parser.error('Output directory is not empty; choose a new one or use --overwrite')
    write_tsv(out/'landmarks_template.tsv', LANDMARK_FIELDS, [])
    browser, index = [], []
    for row in rows:
        record = dict(pair_id=row['pair_id'], error='')
        result = dict(pair_id=row['pair_id'], qpi_path=row['qpi_path'], he_path=row['he_path'],
                      status='failed', identity_crops_path='', landmark_crops_path='', diagnostic_path='', message='')
        prefix = f'{ids.index(row["pair_id"])+1:03d}_'+re.sub(r'[^A-Za-z0-9_.-]', '_', row['pair_id'])
        try:
            if not all(Path(row[k]).is_absolute() for k in ['qpi_path', 'he_path']):
                raise ValueError('Manifest paths must be absolute')
            with open_image(row['qpi_path']) as q, open_image(row['he_path']) as h:
                if q.shape[0] != 1 or h.shape[0] != 3 or h.dtype != np.uint8:
                    raise ValueError('Expected 1-channel QPI and uint8 RGB H&E')
                bounds = None
                for mod, array in [('qpi', q), ('he', h)]:
                    image, factor, limits = get_thumbnail(array, mod, args.thumbnail_size)
                    image.save(out/f'{prefix}_{mod}_original.png')
                    record.update({f'{mod}_image': encode_image(image), f'{mod}_factor': factor,
                                   f'{mod}_w': array.shape[2], f'{mod}_h': array.shape[1],
                                   f'{mod}_tw': image.width, f'{mod}_th': image.height})
                    if mod == 'qpi':
                        bounds = limits
                # Identity is a hypothesis, not an assertion of alignment.
                height, width = min(q.shape[1], h.shape[1]), min(q.shape[2], h.shape[2])
                probes = [dict(pair_id=row['pair_id'], landmark_id=f'identity_probe_{i+1}',
                               qpi_x=width*fx, qpi_y=height*fy, he_x=width*fx, he_y=height*fy)
                          for i, (fy, fx) in enumerate([(.25,.25),(.25,.75),(.5,.5),(.75,.25),(.75,.75)])]
                path = out/f'{prefix}_identity_hypothesis.jpg'
                crop_sheet(q, h, probes, path, args.crop_size, bounds)
                result['identity_crops_path'] = str(path)
                selected = [p for p in points if p['pair_id'] == row['pair_id']]
                if selected:
                    report = landmark_report(selected, q.shape[-2:], h.shape[-2:])
                    report.update(qpi_display_bounds=bounds, source_images_unchanged=True)
                    path = out/f'{prefix}_coordinate_diagnostic.json'
                    path.write_text(json.dumps(report, indent=2)+'\n')
                    result['diagnostic_path'] = str(path)
                    path = out/f'{prefix}_landmark_crops.jpg'
                    crop_sheet(q, h, selected, path, args.crop_size, bounds)
                    result['landmark_crops_path'] = str(path)
                result.update(status='previewed', message='Original coordinates only; no alignment judgment')
            print(f'{row["pair_id"]}: previewed', flush=True)
        except Exception as exc:
            result['message'] = record['error'] = f'{type(exc).__name__}: {exc}'
            print(f'{row["pair_id"]}: FAILED: {exc}', file=sys.stderr, flush=True)
        browser.append(record)
        index.append(result)
        write_tsv(out/'coordinate_check_index.tsv', list(result), index)
        safe_data = json.dumps(browser).replace('<', '\\u003c')
        safe_points = json.dumps(points).replace('<', '\\u003c')
        (out/'original_pairs.html').write_text(HTML.replace('__DATA__', safe_data).replace('__MARKS__', safe_points))
    return int(not index or any(r['status']=='failed' for r in index))


if __name__ == '__main__':
    sys.exit(main())
