#!/usr/bin/env python3
"""Random native-pixel windows of a virtually aligned slide; PNG/JPG outputs only."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw
from prepare_common_crops import Slide, oriented_tile


def translation(xy):
    matrix=np.eye(3);matrix[:2,2]=xy
    return matrix


def whole_transform(report):
    """Lift saved crop coordinates to oriented-QPI whole-slide coordinates."""
    if 'HE_crop_to_QPI_crop' not in report:
        raise ValueError('Expected successful major-structure registration result.json')
    matrix=np.asarray(report['HE_crop_to_QPI_crop'],float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or not np.allclose(matrix[2],[0,0,1]):
        raise ValueError('Invalid affine matrix')
    return translation(report['qpi_origin_xy'])@matrix@translation(-np.asarray(report['he_origin_xy']))


def source_corners(inverse,x,y,n):
    corners=np.array([[x,y],[x+n-1,y],[x,y+n-1],[x+n-1,y+n-1]],float)
    return corners@inverse[:2,:2].T+inverse[:2,2]


def random_windows(width,height,he_width,he_height,inverse,n,count,seed):
    if n>min(width,height):raise ValueError('Window exceeds oriented QPI dimensions')
    rng=np.random.default_rng(seed);windows=[];seen=set()
    for _ in range(max(10000,count*2000)):
        x=int(rng.integers(0,width-n+1));y=int(rng.integers(0,height-n+1))
        if (x,y) in seen:continue
        corners=source_corners(inverse,x,y,n)
        if np.all(corners>=0) and np.all(corners[:,0]<=he_width-1) and np.all(corners[:,1]<=he_height-1):
            windows.append((x,y));seen.add((x,y))
            if len(windows)==count:return windows
    raise ValueError(f'Only found {len(windows)}/{count} fully covered windows; reduce count/window size. No partial sampling was written.')


def warp_window(slide,inverse,x,y,n,block=1024):
    """Read small H&E source rectangles and render onto the global QPI grid."""
    output=np.empty((n,n,3),np.uint8)
    for by in range(0,n,block):
        bh=min(block,n-by)
        for bx in range(0,n,block):
            bw=min(block,n-bx)
            corners=np.array([[x+bx,y+by],[x+bx+bw-1,y+by],[x+bx,y+by+bh-1],[x+bx+bw-1,y+by+bh-1]],float)
            mapped=corners@inverse[:2,:2].T+inverse[:2,2]
            start=np.maximum(0,np.floor(mapped.min(0)).astype(int)-2)
            end=np.minimum([slide.width,slide.height],np.ceil(mapped.max(0)).astype(int)+3)
            sx,sy=start;ex,ey=end
            if ex<=sx or ey<=sy:raise ValueError('Window outside H&E coverage')
            source=slide.read(int(sx),int(sy),int(ex-sx),int(ey-sy))
            offset=inverse[:2,:2]@np.array([x+bx,y+by])+inverse[:2,2]-start
            for channel in range(3):
                output[by:by+bh,bx:bx+bw,channel]=ndimage.affine_transform(
                    source[:,:,channel],inverse[:2,:2][::-1,::-1],offset[::-1],
                    output_shape=(bh,bw),order=1,mode='nearest',prefilter=False)
    return output


def comparison(qpi,he,path,label,panel_size):
    low,high=np.percentile(qpi,[1,99])
    q=np.uint8(np.clip((qpi.astype(np.float32)-low)/max(float(high-low),1e-12),0,1)*255)
    size=min(panel_size,q.shape[0]);resample=Image.Resampling.LANCZOS
    q=Image.fromarray(q).convert('RGB').resize((size,size),resample)
    h=Image.fromarray(he).resize((size,size),resample)
    overlay=Image.blend(q,h,.5)
    # Four checkerboard cells per axis, as in the center comparison.
    cells=((np.arange(size)[:,None]//max(1,size//4)+np.arange(size)[None,:]//max(1,size//4))%2).astype(bool)
    checker=Image.fromarray(np.where(cells[:,:,None],np.asarray(q),np.asarray(h)))
    sheet=Image.new('RGB',(2*size,2*(size+52)),'white');draw=ImageDraw.Draw(sheet)
    for i,(title,panel) in enumerate([('Oriented QPI',q),('Globally transformed H&E',h),('50/50 overlay',overlay),('Checkerboard',checker)]):
        px=(i%2)*size;py=(i//2)*(size+52)
        draw.text((px+8,py+5),title,fill='black');draw.text((px+8,py+23),label,fill='black')
        sheet.paste(panel,(px,py+52))
    if path.suffix=='.jpg':sheet.save(path,quality=95,subsampling=0)
    else:sheet.save(path)


def run(result_path,args):
    report=json.loads(result_path.read_text());matrix=whole_transform(report);inverse=np.linalg.inv(matrix)
    qpath=args.qpi_file or Path(report['qpi_file']);hpath=args.he_file or Path(report['he_file'])
    if args.input_dir:
        # Existing reports use <sample>/<QPI or HE>/<filename> under the input root.
        qpath=args.input_dir/Path(*Path(report['qpi_file']).parts[-3:])
        hpath=args.input_dir/Path(*Path(report['he_file']).parts[-3:])
    dest=args.output_dir/result_path.parent.name if len(args.results)>1 else args.output_dir
    if dest.exists():raise ValueError(f'Output exists: {dest}')
    with Slide(qpath) as q,Slide(hpath) as h:
        if q.channels!=1 or h.channels!=3 or h.dtype!=np.dtype('uint8'):
            raise ValueError('Expected grayscale QPI and uint8 RGB H&E')
        width,height=q.width,q.height
        if report['transform'] in ('transpose','rotate_cw90'):width,height=height,width
        windows=random_windows(width,height,h.width,h.height,inverse,args.crop_size,args.count,args.seed)
        dest.mkdir(parents=True)
        for i,(x,y) in enumerate(windows,1):
            print(f'{result_path.parent.name}: {i}/{args.count}, x={x}, y={y}',flush=True)
            raw=oriented_tile(q,report['transform'],x,y,args.crop_size,args.crop_size)
            if not np.isfinite(raw).all():raise ValueError('Nonfinite QPI window')
            aligned=warp_window(h,inverse,x,y,args.crop_size)
            label=f'x={x}, y={y}; {args.crop_size}x{args.crop_size}; seed={args.seed}'
            comparison(raw,aligned,dest/f'spot_{i:02d}_x{x}_y{y}.{args.format}',label,args.panel_size)
        # Image-only location map for reproducible spatial review.
        size=1200;factor=size/max(width,height)
        canvas=Image.new('RGB',(max(1,round(width*factor)),max(1,round(height*factor))+70),'white')
        draw=ImageDraw.Draw(canvas)
        draw.text((8,8),f'Window locations on oriented QPI: {width} x {height}; seed={args.seed}',fill='black')
        draw.text((8,28),'Center-derived transform extrapolated to whole slide; no local re-registration',fill='black')
        for i,(x,y) in enumerate(windows,1):
            box=(round(x*factor),round(y*factor)+70,round((x+args.crop_size)*factor),round((y+args.crop_size)*factor)+70)
            draw.rectangle(box,outline='red',width=2);draw.text((box[0]+3,box[1]+3),str(i),fill='black')
        canvas.save(dest/'locations.png')
    print(f'Saved PNG/JPG spot checks to {dest}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,nargs='+',required=True,help='One or more successful major-structure result.json files')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--input-dir',type=Path,help='Optional replacement input root containing sample directories')
    p.add_argument('--qpi-file',type=Path);p.add_argument('--he-file',type=Path)
    p.add_argument('--crop-size',type=int,default=8096);p.add_argument('--count',type=int,default=5)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--panel-size',type=int,default=2048)
    p.add_argument('--format',choices=['png','jpg'],default='jpg')
    args=p.parse_args()
    if min(args.crop_size,args.count,args.panel_size)<1 or args.seed<0:p.error('Sizes/count must be positive; seed nonnegative')
    if len(args.results)>1:
        if args.qpi_file or args.he_file:p.error('Explicit image overrides require one result')
        if len({r.parent.name for r in args.results})!=len(args.results):p.error('Pair output names must be unique')
    failed=False
    for path in args.results:
        try:run(path,args)
        except (OSError,ValueError,KeyError,np.linalg.LinAlgError) as exc:
            print(f'FAILED {path}: {exc}',flush=True);failed=True
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
