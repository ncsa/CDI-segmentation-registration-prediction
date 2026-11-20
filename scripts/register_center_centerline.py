#!/usr/bin/env python3
"""Register native center crops using medial axes of low-texture/open spaces."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, optimize
from skimage.morphology import skeletonize, remove_small_objects
import tifffile
from prepare_common_crops import Slide, oriented_tile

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

def structures(qpi, he):
    # QPI background is identified by low local texture, not its gray level.
    # Window support scales with the requested crop; images remain native size.
    sigma = max(1., qpi.shape[0]/512)
    a = qpi.astype(np.float32)/255
    mean = ndimage.gaussian_filter(a, sigma)
    texture = np.sqrt(np.maximum(ndimage.gaussian_filter(a*a, sigma)-mean*mean, 0))
    score = np.uint8(np.clip(texture/max(float(np.percentile(texture, 99)), 1e-12),0,1)*255)
    _, tissue_q = cv2.threshold(score,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(he,cv2.COLOR_RGB2HSV)
    _, tissue_h = cv2.threshold(hsv[:,:,1],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    masks=[]; skeletons=[]
    for tissue in [tissue_q,tissue_h]:
        opened = tissue == 0
        # Keep sizeable open-space components; no output is rejected.
        opened = remove_small_objects(opened, min_size=max(1,qpi.size//100000))
        masks.append(opened)
        skeletons.append(skeletonize(opened))
    return masks,skeletons


def matrix(parameters,center):
    angle,scale,tx,ty=parameters
    theta=np.deg2rad(angle)
    linear=scale*np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    m=np.eye(3);m[:2,:2]=linear;m[:2,2]=center+np.array([tx,ty])-linear@center
    return m


def fit(skeletons):
    points=[];distances=[]
    for skeleton in skeletons:
        y,x=np.nonzero(skeleton)
        xy=np.column_stack([x,y]).astype(float)
        # Limit fitting points only; extraction, warping and JPEGs use native pixels.
        xy=xy[np.linspace(0,len(xy)-1,min(20000,len(xy)),dtype=int)]
        points.append(xy)
        distances.append(ndimage.distance_transform_edt(~skeleton).astype(np.float32))
    n=skeletons[0].shape[0];center=np.array([(n-1)/2]*2)
    def objective(p):
        m=matrix(p,center);inv=np.linalg.inv(m)
        total=0.
        for source,target,transform in [(points[1],distances[0],m),(points[0],distances[1],inv)]:
            mapped=source@transform[:2,:2].T+transform[:2,2]
            values=ndimage.map_coordinates(target,[mapped[:,1],mapped[:,0]],order=1,mode='constant',cval=float(n))
            total+=np.mean(values)
        return total/2
    trials=[]
    q=ndimage.gaussian_filter(skeletons[0].astype(np.float32),max(1,n/512))
    for angle in np.linspace(-40,40,9):
        initial=matrix([angle,1,0,0],center)
        moving=cv2.warpAffine(skeletons[1].astype(np.float32),initial[:2],(n,n))
        moving=ndimage.gaussian_filter(moving,max(1,n/512))
        shift,response=cv2.phaseCorrelate(moving,q)
        result=optimize.minimize(objective,[angle,1,*shift],method='Powell',
            bounds=[(-40,40),(.98,1.02),(None,None),(None,None)],
            options={'maxiter':120,'xtol':.001,'ftol':1e-5})
        trials.append(result)
        print(f'initial angle={angle:g}, distance={result.fun:.3f}, parameters={result.x.tolist()}',flush=True)
    best=min(trials,key=lambda r:r.fun)
    return matrix(best.x,center),dict(rotation_degrees_image_coordinates=float(best.x[0]),scale=float(best.x[1]),
        center_translation_xy=best.x[2:].tolist(),symmetric_centerline_distance_pixels=float(best.fun),
        optimizer_success=bool(best.success),optimizer_message=str(best.message),
        centerline_pixel_counts=[int(s.sum()) for s in skeletons],
        fitting_points=[len(p) for p in points])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qpi-file',type=Path,required=True)
    p.add_argument('--he-file',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--crop-size',type=int,required=True)
    p.add_argument('--transform',choices=['identity','transpose','rotate_cw90','flip_lr'],required=True)
    args=p.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True);n=args.crop_size
    with Slide(args.qpi_file) as q,Slide(args.he_file) as h:
        qw,qh=q.width,q.height
        if args.transform in ('transpose','rotate_cw90'): qw,qh=qh,qw
        qo=[(qw-n)//2,(qh-n)//2];ho=[(h.width-n)//2,(h.height-n)//2]
        raw=oriented_tile(q,args.transform,*qo,n,n);he=h.read(*ho,n,n)
    lo,hi=np.percentile(raw,[1,99])
    qpi=np.uint8(np.clip((raw.astype(np.float32)-lo)/max(float(hi-lo),1e-12),0,1)*255)
    visible=np.uint8((qpi.astype(np.float32)/255)**.65*255)
    save_four(visible,he,out/'before.jpg','Before')
    masks,skeletons=structures(qpi,he)
    for modality,mask,skeleton in zip(['qpi','he'],masks,skeletons):
        Image.fromarray(mask.astype(np.uint8)*255).save(out/f'{modality}_open_space_mask.png')
        Image.fromarray(skeleton.astype(np.uint8)*255).save(out/f'{modality}_centerline.png')
    m,report=fit(skeletons)
    warped=cv2.warpAffine(he,m[:2],(n,n),flags=cv2.INTER_LINEAR)
    save_four(visible,warped,out/'after.jpg','After')
    overlay=np.zeros((n,n,3),dtype=np.uint8)
    overlay[:,:,1]=ndimage.binary_dilation(skeletons[0],iterations=2)*255
    shifted=cv2.warpAffine(skeletons[1].astype(np.uint8),m[:2],(n,n),flags=cv2.INTER_NEAREST)
    overlay[:,:,0]=ndimage.binary_dilation(shifted,iterations=2)*255
    Image.fromarray(overlay).save(out/'aligned_centerlines.png')
    report.update(qpi_file=str(args.qpi_file),he_file=str(args.he_file),transform=args.transform,crop_size=n,
        oriented_qpi_crop_origin_xy=qo,he_crop_origin_xy=ho,HE_crop_to_oriented_QPI_crop=m.tolist(),
        oriented_QPI_crop_to_HE_crop=np.linalg.inv(m).tolist(),
        method='Open-space medial axes; symmetric distance fit; nine rotation starts; translation unconstrained',
        note='Candidate estimate, no automatic validity decision; inspect masks and centerlines first')
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
