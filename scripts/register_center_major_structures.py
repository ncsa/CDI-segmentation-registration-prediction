#!/usr/bin/env python3
"""Automatic crop registration using coarse gradients and SIFT correspondences.

Gradient features carry no tissue/empty-space labels. Reduced search images are
used only for estimation; final H&E warping uses native crop coordinates.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from prepare_common_crops import Slide, oriented_tile


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def feature_image(image, sigma):
    a = gray(image).astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    a = (a-lo)/max(float(hi-lo), 1e-12)
    a = cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    dx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(dx, dy)
    ceiling = float(np.percentile(gradient, 99))
    return np.uint8(np.clip(gradient/max(ceiling, 1e-12), 0, 1)*255)


def estimate(qpi, he, sigmas, ratio, threshold, seed, scale_min=.98, scale_max=1.02, nfeatures=6000):
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=.02, edgeThreshold=15)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidates = []
    artifacts = []
    for sigma in sigmas:
        qf, hf = feature_image(qpi, sigma), feature_image(he, sigma)
        qk, qd = sift.detectAndCompute(qf, None)
        hk, hd = sift.detectAndCompute(hf, None)
        record = dict(sigma_search_pixels=sigma, qpi_keypoints=len(qk), he_keypoints=len(hk))
        if qd is None or hd is None or min(len(qd), len(hd)) < 2:
            record['failure'] = 'Insufficient descriptors'; candidates.append(record); continue
        def accepted(a, b):
            return {x.queryIdx:x.trainIdx for pair in matcher.knnMatch(a,b,k=2)
                    if len(pair)==2 for x,y in [pair] if x.distance < ratio*y.distance}
        forward, reverse = accepted(hd,qd), accepted(qd,hd)
        pairs = [(i,j) for i,j in forward.items() if reverse.get(j)==i]
        record['mutual_ratio_matches'] = len(pairs)
        if len(pairs)<3:
            record['failure']='Insufficient mutual matches'; candidates.append(record); continue
        source = np.float32([hk[i].pt for i,j in pairs])
        target = np.float32([qk[j].pt for i,j in pairs])
        cv2.setRNGSeed(seed)
        affine, inliers = cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
            ransacReprojThreshold=threshold,maxIters=20000,confidence=.999,refineIters=20)
        if affine is None:
            record['failure']='RANSAC failed'; candidates.append(record); continue
        inliers=inliers.ravel().astype(bool)
        matrix=np.eye(3);matrix[:2]=affine
        residual=np.linalg.norm(source@matrix[:2,:2].T+matrix[:2,2]-target,axis=1)
        scale=float(np.hypot(matrix[0,0],matrix[1,0]))
        angle=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
        # Coverage discourages fits supported by one small repeated region.
        hull=cv2.convexHull(target[inliers])
        coverage=float(cv2.contourArea(hull)/(qpi.shape[0]*qpi.shape[1])) if inliers.sum()>=3 else 0.
        record.update(scale=scale,rotation_degrees=angle,inliers=int(inliers.sum()),
                      coverage_fraction=coverage,median_inlier_error_search_pixels=float(np.median(residual[inliers])),
                      HE_to_QPI_search=matrix.tolist())
        record['within_bounds']=bool(scale_min<=scale<=scale_max and abs(angle)<=40)
        candidates.append(record)
        artifacts.append((len(candidates)-1,source,target,inliers,qf,hf))
    eligible=[a for a in artifacts if candidates[a[0]]['within_bounds'] and candidates[a[0]]['inliers']>=6 and candidates[a[0]]['coverage_fraction']>=.02]
    if not eligible:
        return candidates,None
    best=max(eligible,key=lambda a:candidates[a[0]]['inliers']*np.sqrt(candidates[a[0]]['coverage_fraction']))
    return candidates,best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qpi-file',type=Path,required=True);p.add_argument('--he-file',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--crop-size',type=int,default=8096)
    p.add_argument('--transform',choices=['identity','transpose','rotate_cw90','flip_lr'],default='transpose')
    p.add_argument('--search-size',type=int,default=2048)
    p.add_argument('--sigmas',type=float,nargs='+',default=[2.,4.,8.],help='Gaussian sigmas in search-image pixels')
    p.add_argument('--ratio',type=float,default=.8);p.add_argument('--ransac-pixels',type=float,default=5.)
    p.add_argument("--fit-crop",action="store_true",help="Shrink crop to smallest source dimension if necessary")
    p.add_argument("--scale-min",type=float,default=.98);p.add_argument("--scale-max",type=float,default=1.02)
    p.add_argument("--nfeatures",type=int,default=6000)
    args=p.parse_args()
    if not 0<args.scale_min<=args.scale_max or args.nfeatures<1:p.error("Invalid scale bounds or feature count")
    if args.output_dir.exists():p.error('Choose a new output directory')
    if min(args.crop_size,args.search_size)<32 or min(args.sigmas)<=0 or not 0<args.ratio<1 or args.ransac_pixels<=0:p.error('Invalid parameters')
    out=args.output_dir;n=args.crop_size
    with Slide(args.qpi_file) as q,Slide(args.he_file) as h:
        qw,qh=q.width,q.height
        if args.transform in ('transpose','rotate_cw90'):qw,qh=qh,qw
        source_dimensions=dict(qpi_original_wh=[q.width,q.height],qpi_oriented_wh=[qw,qh],he_wh=[h.width,h.height],
                               qpi_axes=q.axes,he_axes=h.axes,qpi_shape=list(q.array.shape),he_shape=list(h.array.shape))
        print('Source dimensions: '+json.dumps(source_dimensions),flush=True)
        available=min(qw,qh,h.width,h.height)
        if n>available:
            if not args.fit_crop:p.error(f'Crop {n} exceeds source dimensions {source_dimensions}; use --fit-crop to shrink explicitly')
            n=available
            print(f'Crop safeguard: requested {args.crop_size}, using {n} native pixels; no padding/resizing',flush=True)
        if n<32:p.error('Available common crop is smaller than 32 pixels')
        qo=[(qw-n)//2,(qh-n)//2];ho=[(h.width-n)//2,(h.height-n)//2]
        qpi=oriented_tile(q,args.transform,*qo,n,n);he=h.read(*ho,n,n)
    if qpi.ndim!=2 or he.ndim!=3 or he.shape[2]!=3 or he.dtype!=np.uint8:p.error('Expected grayscale QPI and uint8 RGB H&E')
    if not np.isfinite(qpi).all():p.error('Nonfinite QPI values')
    out.mkdir(parents=True)
    side=min(n,args.search_size)
    qs=cv2.resize(qpi.astype(np.float32),(side,side),interpolation=cv2.INTER_AREA)
    hs=cv2.resize(he,(side,side),interpolation=cv2.INTER_AREA)
    candidates,best=estimate(qs,hs,args.sigmas,args.ratio,args.ransac_pixels,0,args.scale_min,args.scale_max,args.nfeatures)
    report=dict(qpi_file=str(args.qpi_file),he_file=str(args.he_file),crop_size=n,transform=args.transform,
                qpi_origin_xy=qo,he_origin_xy=ho,search_size=side,candidates=candidates,
                requested_crop_size=args.crop_size,source_dimensions=source_dimensions,
                method='Multiscale coarse gradient magnitude; mutual SIFT ratio matching; similarity RANSAC',
                parameters=dict(sigmas=args.sigmas,ratio=args.ratio,ransac_search_pixels=args.ransac_pixels,seed=0,scale_bounds=[args.scale_min,args.scale_max],nfeatures=args.nfeatures),
                versions=dict(opencv=cv2.__version__,numpy=np.__version__),
                limitation='Coarse gradient features approximate prominent structure, not semantic tissue labels or guaranteed largest anatomical objects. Repeated shapes can mismatch. No calibration assumed.')
    if best is None:
        report['status']='No supported candidate within rotation/scale bounds; no alignment fabricated'
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(report['status']);return
    index,source,target,inliers,qf,hf=best
    small=np.array(candidates[index]['HE_to_QPI_search'])
    # OpenCV resize pixel centers: search=(native+.5)*side/n-.5.
    resize=np.array([[side/n,0,(side/n-1)/2],[0,side/n,(side/n-1)/2],[0,0,1.]])
    matrix=np.linalg.inv(resize)@small@resize
    report.update(status='Candidate requires visual review',selected_candidate=index,HE_crop_to_QPI_crop=matrix.tolist())
    for name,image in [('qpi_search_gradient',qf),('he_search_gradient',hf)]:Image.fromarray(image).save(out/f'{name}.png')
    for suffix,selection in [('all',np.ones(len(source),bool)),('inliers',inliers)]:
        canvas=np.concatenate([cv2.cvtColor(qf,cv2.COLOR_GRAY2RGB),cv2.cvtColor(hf,cv2.COLOR_GRAY2RGB)],axis=1)
        for a,b in zip(target[selection],source[selection]):
            cv2.line(canvas,tuple(np.rint(a).astype(int)),tuple(np.rint(b+[side,0]).astype(int)),(255,90,0),1)
        Image.fromarray(canvas).save(out/f'matches_{suffix}.jpg')
    np.savetxt(out/'matches.csv',np.column_stack([target,source,inliers.astype(int)]),delimiter=',',header='qpi_x_search,qpi_y_search,he_x_search,he_y_search,inlier',comments='')
    lo,hi=np.percentile(qpi,[1,99]);visible=np.uint8(np.clip((qpi.astype(np.float32)-lo)/max(float(hi-lo),1e-12),0,1)*255)
    from register_center_centerline import save_four
    save_four(visible,he,out/'before.jpg','Before automatic structure alignment')
    aligned=cv2.warpAffine(he,matrix[:2],(n,n),flags=cv2.INTER_LINEAR)
    save_four(visible,aligned,out/'after.jpg','After automatic structure alignment')
    import tifffile
    tifffile.imwrite(out/'qpi_crop.tif',qpi,photometric='minisblack')
    tifffile.imwrite(out/'he_aligned.tif',aligned,photometric='rgb')
    valid=cv2.warpAffine(np.ones((n,n),np.float32),matrix[:2],(n,n),flags=cv2.INTER_LINEAR)>=.99999
    tifffile.imwrite(out/'valid_overlap.tif',valid.astype(np.uint8))
    report['valid_overlap_fraction']=float(valid.mean())
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
