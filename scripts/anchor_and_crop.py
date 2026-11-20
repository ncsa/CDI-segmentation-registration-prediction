#!/usr/bin/env python3
"""One pair per SLURM task: GPU anchors -> global/local mapping -> paired tiles.

Run --list-pairs to enumerate zero-based task indices. Output directory must exist.
No source files are modified; every QPI grid tile receives an inventory row.
LoFTR weights were not trained on QPI/H&E: confidence is NOT biological ground truth.
See ANCHOR_PIPELINE.md for installation, arrays, output contracts and limitations.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time

import cv2
import dask.array as da
import numpy as np
from PIL import Image, ImageDraw
import tifffile
from scipy.ndimage import binary_fill_holes

from check_pair_coordinates import open_image, qpi_display
from anchor_geometry import CoordinateMap, apply, fit_mapping, local_prediction, spatial_unique, split_tile


def save_json(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def save_npz(path, **arrays):
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**arrays)
    temp.replace(path)


def save_png(path, array):
    temp=path.with_suffix('.tmp.png')
    Image.fromarray(array).save(temp)
    temp.replace(path)


def array_stats(array):
    return dict(shape=list(array.shape), dtype=str(array.dtype))


def thumbnail(array, side):
    factor = max(1, math.ceil(max(array.shape[-2:])/side))
    small = da.coarsen(np.mean, array.rechunk((1, 1024, 1024)),
                       {1: factor, 2: factor}, trim_excess=True).compute(scheduler='synchronous')
    return small, factor


def contrast(raw, mask=None):
    if mask is None:
        mask = np.isfinite(raw) & (raw != 0)
    if not mask.any():
        return np.zeros(raw.shape, 'uint8')
    lo, hi = np.percentile(raw[mask], [1, 99])
    image = (np.clip((raw.astype('float32')-lo)/max(float(hi-lo), 1e-6), 0, 1)*255).astype('uint8')
    image = cv2.createCLAHE(2., (8, 8)).apply(image)
    image[~mask] = 0
    return image


def representations(raw, mod):
    if mod == 'qpi':
        mask = np.isfinite(raw[0]) & (raw[0] != 0)
        plain = contrast(raw[0], mask)
    else:
        mask = np.any(raw != 0, axis=0)
        plain = contrast(255-raw[1], mask)
    edge = cv2.magnitude(cv2.Sobel(plain, cv2.CV_32F, 1, 0), cv2.Sobel(plain, cv2.CV_32F, 0, 1))
    return {'contrast': plain, 'edges': contrast(edge, mask)}, mask


def resized_rotated(image, factor, side, turns, flip=False):
    """Return network view and exact original->view coordinate matrix."""
    h, w = image.shape
    scale = min(1., side/max(h, w))
    nw, nh = max(8, int(w*scale)//8*8), max(8, int(h*scale)//8*8)
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    sx, sy = nw/w, nh/h
    full_to_thumb = np.array([[1/factor, 0, -(factor-1)/(2*factor)],
                              [0, 1/factor, -(factor-1)/(2*factor)], [0, 0, 1.]])
    scale_matrix = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    rotation = np.eye(3)
    if flip:
        small=np.fliplr(small)
        rotation=np.array([[-1,0,nw-1],[0,1,0],[0,0,1.]])
    for _ in range(turns):
        rotation = np.array([[0, 1, 0], [-1, 0, nw-1], [0, 0, 1.]]) @ rotation
        small = np.rot90(small)
        nw, nh = nh, nw
    return np.ascontiguousarray(small), rotation @ scale_matrix @ full_to_thumb


class Matcher:
    def __init__(self, backend, device, weights, confidence, checkpoint=None, sift_assist=True):
        self.backend, self.confidence, self.sift_assist = backend, confidence, sift_assist
        self.sift = cv2.SIFT_create(nfeatures=12000)
        if backend == 'loftr':
            import torch
            from kornia.feature import LoFTR
            self.torch = torch
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable; request a GPU or explicitly use --device cpu')
            self.device = torch.device(device)
            # Kornia 0.7.3's built-in URLs use HTTP. Use publisher HTTPS instead,
            # and cache once before submitting the array to avoid download races.
            self.model = LoFTR(pretrained=None)
            if checkpoint is None:
                state = torch.hub.load_state_dict_from_url(
                    f'https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_{weights}.ckpt',
                    file_name=f'loftr_{weights}.ckpt',map_location='cpu',weights_only=True)
            else:
                state = torch.load(checkpoint,map_location='cpu',weights_only=True)
            self.model.load_state_dict(state['state_dict'])
            self.model = self.model.eval().to(self.device)

    def match(self, q, h):
        if self.backend == 'loftr':
            torch = self.torch
            tensors = [torch.from_numpy(a.copy()).float()[None, None].to(self.device)/255 for a in [q, h]]
            with torch.inference_mode():
                output = self.model({'image0': tensors[0], 'image1': tensors[1]})
            p, r, score = [output[k].detach().cpu().numpy() for k in ['keypoints0','keypoints1','confidence']]
            keep = score >= self.confidence
            result=(p[keep], r[keep], score[keep])
            if self.sift_assist:
                other=self.sift_match(q,h)
                result=tuple(np.concatenate([a,b]) for a,b in zip(result,other))
            return result
        return self.sift_match(q,h)

    def sift_match(self,q,h):
        kq, dq = self.sift.detectAndCompute(q, None)
        kh, dh = self.sift.detectAndCompute(h, None)
        if dq is None or dh is None or len(dh) < 2:
            return np.empty((0,2)), np.empty((0,2)), np.empty(0)
        matches = cv2.BFMatcher().knnMatch(dq, dh, k=2)
        good = [pair for pair in matches if len(pair)==2 and pair[0].distance < .75*pair[1].distance]
        return (np.array([kq[a.queryIdx].pt for a,b in good]).reshape(-1,2),
                np.array([kh[a.trainIdx].pt for a,b in good]).reshape(-1,2),
                np.array([1-a.distance/max(b.distance,1e-6) for a,b in good]))


def filter_support(q, h, score, qmask, hmask, qfactor, hfactor):
    keep = np.ones(len(q), bool)
    for points, mask, factor in [(q,qmask,qfactor),(h,hmask,hfactor)]:
        xy = np.round((points-(factor-1)/2)/factor).astype(int)
        valid = (xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
        index = np.where(valid)[0]
        valid[index] &= mask[xy[index,1],xy[index,0]]>0
        keep &= valid
    return q[keep], h[keep], score[keep]


def tissue_outline(raw, mod):
    """Heuristic texture mask ONLY for proposing overlays, never for deleting data."""
    gray=raw[0] if mod=='qpi' else raw[1]
    valid=np.isfinite(gray)&np.any(raw!=0,axis=0)
    gray=gray.astype('float32')
    if valid.any():
        lo,hi=np.percentile(gray[valid],[1,99])
        gray=np.clip((gray-lo)/max(float(hi-lo),1e-6),0,1)
    mean=cv2.GaussianBlur(gray,(0,0),3)
    energy=np.sqrt(np.maximum(0,cv2.GaussianBlur(gray*gray,(0,0),3)-mean*mean))
    interior=cv2.erode(valid.astype('uint8'),np.ones((9,9),'uint8')).astype(bool)
    if not interior.any():return np.zeros(gray.shape,'uint8')
    scale=max(float(np.percentile(energy[interior],99)),1e-6)
    values=(np.clip(energy/scale,0,1)*255).astype('uint8')
    threshold,_=cv2.threshold(values[interior],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask=(values>threshold)&interior
    mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((11,11),'uint8'))
    mask=binary_fill_holes(mask).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=max(64,mask.size*.001)]
    return np.isin(labels,keep).astype('uint8')


def shape_seeds(qmask,hmask,flips=True):
    """Search moments/ECC overlays; returned matrices are proposals, not acceptance."""
    largest=max(*qmask.shape,*hmask.shape)
    if largest>600:
        resized=[];matrices=[]
        for mask in [qmask,hmask]:
            nh,nw=max(16,round(mask.shape[0]*600/largest)),max(16,round(mask.shape[1]*600/largest))
            sx,sy=nw/mask.shape[1],nh/mask.shape[0]
            resized.append(cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST))
            matrices.append(np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]]))
        return [(score,np.linalg.inv(matrices[0])@matrix@matrices[1])
                for score,matrix in shape_seeds(*resized,flips=flips)]
    if flips:
        reflection=np.array([[-1,0,hmask.shape[1]-1],[0,1,0],[0,0,1.]])
        ordinary=shape_seeds(qmask,hmask,flips=False)
        reflected=[(score,matrix@reflection) for score,matrix in shape_seeds(qmask,np.fliplr(hmask),flips=False)]
        return sorted(ordinary+reflected,key=lambda p:p[0],reverse=True)
    def moments(mask):
        yy,xx=np.nonzero(mask)
        if len(xx)<100:raise ValueError('Too little outline support')
        center=np.array([xx.mean(),yy.mean()])
        covariance=np.cov(np.column_stack([xx,yy]).T)
        angle=np.arctan2(*np.linalg.eigh(covariance)[1][:,-1][::-1])
        return center,float(angle),len(xx)
    qc,qa,qn=moments(qmask);hc,ha,hn=moments(hmask)
    ratio=np.sqrt(qn/hn);candidates=[]
    for angle in [qa-ha,qa-ha+np.pi,0,np.pi/2,np.pi,3*np.pi/2]:
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])*ratio
        matrix=np.eye(3);matrix[:2,:2]=rotation;matrix[:2,2]=qc-rotation@hc
        warped=cv2.warpAffine(hmask.astype('float32'),matrix[:2],qmask.shape[::-1])
        try:
            _,delta=cv2.findTransformECC(cv2.GaussianBlur(qmask.astype('float32'),(0,0),2),
                cv2.GaussianBlur(warped,(0,0),2),np.eye(2,3,dtype='float32'),cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-5),None,5)
            matrix=np.linalg.inv(np.vstack([delta,[0,0,1]]))@matrix
        except cv2.error:
            pass
        singular=np.linalg.svd(matrix[:2,:2],compute_uv=False)
        if np.linalg.det(matrix[:2,:2])<=0 or singular.min()<.1 or singular.max()>10:continue
        warped=cv2.warpAffine(hmask,matrix[:2],qmask.shape[::-1],flags=cv2.INTER_NEAREST)>0
        dice=2*np.count_nonzero(warped&(qmask>0))/max(1,np.count_nonzero(warped)+np.count_nonzero(qmask))
        candidates.append((float(dice),matrix))
    unique=[]
    probes=np.array([[0,0],[hmask.shape[1],0],[0,hmask.shape[0]],[hmask.shape[1],hmask.shape[0]]])
    for candidate in sorted(candidates,key=lambda p:p[0],reverse=True):
        if not any(np.linalg.norm(apply(candidate[1],probes)-apply(previous[1],probes),axis=1).mean()<.02*max(qmask.shape)
                   for previous in unique):
            unique.append(candidate)
    return unique


def shape_bootstrap(qraw,hraw,qfactor,hfactor,matcher,out,shape,args):
    """Recover distributed anchors from shape-proposed windows, then fit/check them."""
    qmask,hmask=tissue_outline(qraw,'qpi'),tissue_outline(hraw,'he')
    save_png(out/'shape_qpi_mask.png',qmask*255);save_png(out/'shape_he_mask.png',hmask*255)
    try:
        seeds=shape_seeds(qmask,hmask)[:getattr(args,'shape_seed_limit',12)]
    except ValueError as exc:
        save_json(out/'shape_seed_candidates.json',[{'error':str(exc)}]);return None
    save_json(out/'shape_seed_candidates.json',[{'outline_dice':d,'thumbnail_he_to_qpi':m.tolist(),
        'status':'proposal_only'} for d,m in seeds])
    qviews,_=representations(qraw,'qpi');hviews,_=representations(hraw,'he')
    height,width=qmask.shape;all_best=None;logs=[]
    for index,(dice,seed) in enumerate(seeds):
        inverse=np.linalg.inv(seed);qs,hs,scores=[],[],[]
        window=max(128,int(max(height,width)*.45))
        for fy in [.2,.5,.8]:
            for fx in [.2,.5,.8]:
                x0=max(0,min(width-window,int(width*fx-window/2)))
                y0=max(0,min(height-window,int(height*fy-window/2)))
                x1,y1=min(width,x0+window),min(height,y0+window)
                if qmask[y0:y1,x0:x1].mean()<.1:continue
                for rep in qviews:
                    tag=f'shape_s{index}_{rep}_x{x0}_y{y0}'
                    path=out/f'{tag}.npz'
                    try:
                        if args.resume and path.exists():
                            with np.load(path) as cached:
                                q,h,score=[cached[k] for k in ['qpi_xy','he_xy','confidence']]
                        else:
                            warped=cv2.warpAffine(hviews[rep],seed[:2],(width,height))
                            qi,qm=resized_rotated(qviews[rep][y0:y1,x0:x1],1,args.local_size,0)
                            hi,hm=resized_rotated(warped[y0:y1,x0:x1],1,args.local_size,0)
                            a,b,score=matcher.match(qi,hi)
                            qthumb=apply(np.linalg.inv(qm),a)+[x0,y0]
                            hthumb=apply(inverse,apply(np.linalg.inv(hm),b)+[x0,y0])
                            q=qthumb*qfactor+(qfactor-1)/2
                            h=hthumb*hfactor+(hfactor-1)/2
                            q,h,score=filter_support(q,h,score,qmask,hmask,qfactor,hfactor)
                            save_npz(path,qpi_xy=q,he_xy=h,confidence=score)
                        qs.extend(q);hs.extend(h);scores.extend(score)
                        logs.append(dict(candidate=tag,matches=len(q),status='saved'))
                    except Exception as exc:
                        logs.append(dict(candidate=tag,error=str(exc),status='failed'))
                        if matcher.backend=='loftr' and isinstance(exc,matcher.torch.cuda.OutOfMemoryError):matcher.torch.cuda.empty_cache()
                    save_json(out/'shape_anchor_attempts.json',logs)
        try:
            q,h,confidence=spatial_unique(np.asarray(qs).reshape(-1,2),np.asarray(hs).reshape(-1,2),scores,cell=max(qfactor,8))
            fit=fit_mapping(q,h,shape,args.global_error_px,args.min_inliers,allow_reflection=True)
            if all_best is None or fit['score']>all_best['score']:
                all_best={**fit,'q':q,'h':h,'confidence':confidence,'candidate':f'shape_seed_{index}'}
        except ValueError as exc:
            logs.append(dict(candidate=f'shape_seed_{index}',status='failed',error=str(exc)))
        save_json(out/'shape_anchor_attempts.json',logs)
    if all_best is not None:
        save_npz(out/'selected_global_anchors.npz',qpi_xy=all_best['q'],he_xy=all_best['h'],
                 confidence=all_best['confidence'],inlier=all_best['inlier'],check=all_best['holdout'])
        save_json(out/'global_mapping.json',{k:(v.tolist() if isinstance(v,np.ndarray) else v)
                  for k,v in all_best.items() if k not in ['q','h','confidence','error','inlier','holdout']})
    return all_best


def global_search(qraw, hraw, qfactor, hfactor, matcher, out, shape, args):
    qviews, qmask = representations(qraw,'qpi')
    hviews, hmask = representations(hraw,'he')
    logs, best = [], None
    for side in args.global_sizes:
        for representation in qviews:
            qimage, qmatrix = resized_rotated(qviews[representation],qfactor,side,0)
            for rotation,flip in [(r,f) for r in args.rotations for f in [False,True]]:
                tag = f'global_{side}_{representation}_r{rotation}'+('_flip' if flip else '')
                record = dict(candidate=tag, status='failed', message='')
                path = out/f'{tag}.npz'
                try:
                    himage, hmatrix = resized_rotated(hviews[representation],hfactor,side,rotation//90,flip)
                    if args.resume and path.exists():
                        with np.load(path) as cached:
                            q,h,confidence = [cached[k] for k in ['qpi_xy','he_xy','confidence']]
                    else:
                        q,h,confidence = matcher.match(qimage,himage)
                        q,h = apply(np.linalg.inv(qmatrix),q),apply(np.linalg.inv(hmatrix),h)
                        q,h,confidence = filter_support(q,h,confidence,qmask,hmask,qfactor,hfactor)
                        save_npz(path,qpi_xy=q,he_xy=h,confidence=confidence)
                    q,h,confidence = spatial_unique(q,h,confidence,cell=max(qfactor,8))
                    fit = fit_mapping(q,h,shape,args.global_error_px,args.min_inliers,allow_reflection=flip)
                    record.update(status='candidate', matches=len(q),
                                  **{k:fit[k] for k in ['score','model','check_inliers','fit_inliers','check_fraction','occupied_cells','check_median_px']})
                    record['matrix'] = fit['matrix'].tolist()
                    if best is None or fit['score'] > best['score']:
                        best = {**fit,'q':q,'h':h,'confidence':confidence,'candidate':tag}
                except Exception as exc:
                    record['message'] = f'{type(exc).__name__}: {exc}'
                    if matcher.backend=='loftr' and isinstance(exc,matcher.torch.cuda.OutOfMemoryError):
                        matcher.torch.cuda.empty_cache()
                logs.append(record)
                save_json(out/'global_candidates.json',logs)
                print(f'{tag}: {record["status"]} {record.get("check_inliers","")} {record["message"]}',flush=True)
    if best is not None:
        save_npz(out/'selected_global_anchors.npz',qpi_xy=best['q'],he_xy=best['h'],
                            confidence=best['confidence'],inlier=best['inlier'],check=best['holdout'])
        save_json(out/'global_mapping.json',{k:(v.tolist() if isinstance(v,np.ndarray) else v)
                  for k,v in best.items() if k not in ['q','h','confidence','error','inlier','holdout']})
    return best


def sample_he(he, points, shape):
    """Read only the bounding source rectangle, then sample H&E on the QPI grid."""
    xy = np.asarray(points,float).reshape(*shape,2)
    height,width = he.shape[-2:]
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite mapping coordinates')
    valid = (xy[:,:,0]>=1)&(xy[:,:,0]<width-2)&(xy[:,:,1]>=1)&(xy[:,:,1]<height-2)
    if not valid.any():
        return np.zeros((*shape,3),'uint8'),valid
    x0,y0 = np.maximum(0,np.floor(xy[valid].min(axis=0)-2)).astype(int)
    x1,y1 = np.minimum([width,height],np.ceil(xy[valid].max(axis=0)+3)).astype(int)
    if (x1-x0)*(y1-y0)>128_000_000:
        raise ValueError('Source bounding rectangle exceeds 128 million pixels; mapping may be extreme')
    raw = he[:,y0:y1,x0:x1].compute(scheduler='synchronous').transpose(1,2,0)
    mx,my = (xy[:,:,0]-x0).astype('float32'),(xy[:,:,1]-y0).astype('float32')
    output = cv2.remap(raw,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    support = np.any(raw!=0,axis=2).astype('float32')
    valid &= cv2.remap(support,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)>=.999
    return output,valid


def full_resolution_bootstrap(qpi,he,qfactor,hfactor,matcher,out,args):
    """If thumbnails cannot anchor the pair, verify shape proposals on native data."""
    seed_path=out/'shape_seed_candidates.json'
    if not seed_path.exists():return None
    proposals=json.loads(seed_path.read_text())
    def thumb_to_full(factor):
        return np.array([[factor,0,(factor-1)/2],[0,factor,(factor-1)/2],[0,0,1.]])
    height,width=qpi.shape[-2:];best=None;logs=[]
    for index,proposal in enumerate(proposals[:6]):
        if 'thumbnail_he_to_qpi' not in proposal:continue
        seed=thumb_to_full(qfactor)@np.array(proposal['thumbnail_he_to_qpi'])@np.linalg.inv(thumb_to_full(hfactor))
        inverse=np.linalg.inv(seed);qs,hs,scores=[],[],[]
        for fy in [.2,.5,.8]:
            for fx in [.2,.5,.8]:
                for span in args.local_spans:
                    x0,y0=max(0,int(width*fx-span/2)),max(0,int(height*fy-span/2))
                    x1,y1=min(width,x0+span),min(height,y0+span)
                    factor=max(1,math.ceil(max(x1-x0,y1-y0)/args.local_size))
                    window_matches=0
                    for rep in ['contrast','edges']:
                        tag=f'bootstrap_s{index}_x{x0}_y{y0}_span{span}_{rep}'
                        path=out/f'{tag}.npz';record=dict(candidate=tag,status='failed',matches=0)
                        try:
                            if args.resume and path.exists():
                                with np.load(path) as cached:q,h,score=[cached[k] for k in ['qpi_xy','he_xy','confidence']]
                            else:
                                raw=qpi[:,y0:y1,x0:x1]
                                small=da.coarsen(np.mean,raw,{1:factor,2:factor},trim_excess=True).compute(scheduler='synchronous')
                                ny,nx=small.shape[-2:];yy,xx=np.mgrid[:ny,:nx]
                                grid=np.column_stack([(xx.ravel()+.5)*factor-.5+x0,(yy.ravel()+.5)*factor-.5+y0])
                                hsmall,valid=sample_he(he,apply(inverse,grid),(ny,nx))
                                if valid.mean()<.1:raise ValueError('Little source support at proposed window')
                                qviews,qmask=representations(small,'qpi')
                                hviews,_=representations(hsmall.transpose(2,0,1),'he')
                                qi,qm=resized_rotated(qviews[rep],1,args.local_size,0)
                                hi,hm=resized_rotated(hviews[rep],1,args.local_size,0)
                                a,b,score=matcher.match(qi,hi)
                                a,b=apply(np.linalg.inv(qm),a),apply(np.linalg.inv(hm),b)
                                a,b,score=filter_support(a,b,score,qmask,valid,1,1)
                                q=(a+.5)*factor-.5+[x0,y0]
                                h=apply(inverse,(b+.5)*factor-.5+[x0,y0])
                                save_npz(path,qpi_xy=q,he_xy=h,confidence=score)
                            qs.extend(q);hs.extend(h);scores.extend(score);window_matches+=len(q)
                            record.update(status='saved',matches=len(q))
                        except Exception as exc:
                            record['message']=str(exc)
                            if matcher.backend=='loftr' and isinstance(exc,matcher.torch.cuda.OutOfMemoryError):matcher.torch.cuda.empty_cache()
                        logs.append(record);save_json(out/'bootstrap_attempts.json',logs)
                    if window_matches>=args.min_inliers*3:break
        try:
            q,h,score=spatial_unique(np.asarray(qs).reshape(-1,2),np.asarray(hs).reshape(-1,2),scores,cell=16)
            fit=fit_mapping(q,h,qpi.shape[-2:],args.global_error_px,args.min_inliers,allow_reflection=True)
            if best is None or fit['score']>best['score']:
                best={**fit,'q':q,'h':h,'confidence':score,'candidate':f'full_resolution_seed_{index}'}
            logs.append(dict(candidate=f'full_resolution_seed_{index}',status='candidate',score=fit['score']))
        except ValueError as exc:
            logs.append(dict(candidate=f'full_resolution_seed_{index}',status='failed',message=str(exc)))
        save_json(out/'bootstrap_attempts.json',logs)
        print(f'Full-resolution bootstrap seed {index} completed',flush=True)
    if best is not None:
        save_npz(out/'selected_global_anchors.npz',qpi_xy=best['q'],he_xy=best['h'],confidence=best['confidence'],
                 inlier=best['inlier'],check=best['holdout'])
        save_json(out/'global_mapping.json',{k:(v.tolist() if isinstance(v,np.ndarray) else v)
                  for k,v in best.items() if k not in ['q','h','confidence','error','inlier','holdout']})
    return best


def local_search(qpi,he,global_fit,matcher,out,args):
    inverse = np.linalg.inv(global_fit['matrix'])
    centers,residuals,logs = [],[],[]
    height,width = qpi.shape[-2:]
    for y in range(0,height,args.anchor_step):
        for x in range(0,width,args.anchor_step):
            cx,cy = min(width-1,x+args.anchor_step/2),min(height-1,y+args.anchor_step/2)
            name=f'local_x{int(cx)}_y{int(cy)}'
            path=out/f'{name}.json'
            if args.resume and path.exists():
                record=json.loads(path.read_text())
            else:
                record=dict(center_qpi_xy=[cx,cy],status='unresolved',attempts=[])
                for span in args.local_spans:
                    attempt=dict(span=span,status='failed',message='')
                    try:
                        x0,y0=max(0,int(cx-span/2)),max(0,int(cy-span/2))
                        x1,y1=min(width,x0+span),min(height,y0+span)
                        factor=max(1,math.ceil(max(x1-x0,y1-y0)/args.local_size))
                        raw=qpi[:,y0:y1,x0:x1]
                        qsmall=da.coarsen(np.mean,raw,{1:factor,2:factor},trim_excess=True).compute(scheduler='synchronous')
                        ny,nx=qsmall.shape[-2:]
                        yy,xx=np.mgrid[:ny,:nx]
                        qgrid=np.column_stack([(xx.ravel()+.5)*factor-.5+x0,(yy.ravel()+.5)*factor-.5+y0])
                        hsmall,valid=sample_he(he,apply(inverse,qgrid),(ny,nx))
                        if valid.mean()<.1:
                            raise ValueError('Little source overlap predicted at this window')
                        qviews,qmask=representations(qsmall,'qpi')
                        hviews,_=representations(hsmall.transpose(2,0,1),'he')
                        successes=[]
                        for rep in qviews:
                            qi,qm=resized_rotated(qviews[rep],1,args.local_size,0)
                            hi,hm=resized_rotated(hviews[rep],1,args.local_size,0)
                            a,b,score=matcher.match(qi,hi)
                            a,b=apply(np.linalg.inv(qm),a),apply(np.linalg.inv(hm),b)
                            # Reject anchors in zero-padding of either view.
                            a,b,score=filter_support(a,b,score,qmask,valid,1,1)
                            qxy=(a+.5)*factor-.5+[x0,y0]
                            hxy=apply(inverse,(b+.5)*factor-.5+[x0,y0])
                            expected=apply(inverse,qxy)
                            anchor_file=out/f'{name}_span{span}_{rep}.npz'
                            save_npz(anchor_file,qpi_xy=qxy,he_xy=hxy,confidence=score)
                            try:
                                qxy,hxy,score=spatial_unique(qxy,hxy,score,cell=max(factor*4,16))
                                # Separate spatial regions for estimating/checking the local residual.
                                cell=np.floor((qxy-[x0,y0])/max(span/4,1)).astype(int)
                                check=(cell[:,0]+2*cell[:,1])%3==0
                                shift,good,spread=local_prediction(qxy[~check]-[x0,y0],hxy[~check],
                                    apply(inverse,qxy[~check]),(y1-y0,x1-x0),args.min_inliers)
                                check_error=np.linalg.norm(hxy[check]-apply(inverse,qxy[check])-shift,axis=1)
                                if len(check_error)<4 or np.median(check_error)>args.local_error_px:
                                    raise ValueError('Local check-region residual too large or too few check matches')
                                if np.linalg.norm(shift)>span*.2:
                                    raise ValueError('Local correction exceeds 20% of window size')
                                successes.append(dict(residual_he_xy=shift.tolist(),check_error_px=float(np.median(check_error)),
                                                      fit_matches=int(good.sum()),check_matches=len(check_error),representation=rep))
                            except ValueError as exc:
                                attempt.setdefault('representation_errors',{})[rep]=str(exc)
                        if not successes:
                            raise ValueError('Neither local representation passed checks')
                        success=min(successes,key=lambda a:a['check_error_px'])
                        record.update(status='supported',span=span,**success)
                        attempt['status']='supported'
                    except Exception as exc:
                        attempt['message']=f'{type(exc).__name__}: {exc}'
                        if matcher.backend=='loftr' and isinstance(exc,matcher.torch.cuda.OutOfMemoryError):
                            matcher.torch.cuda.empty_cache()
                    record['attempts'].append(attempt)
                    if record['status']=='supported':
                        break
                save_json(path,record)
            logs.append(record)
            if record['status']=='supported':
                centers.append(record['center_qpi_xy']);residuals.append(record['residual_he_xy'])
            print(f'{name}: {record["status"]}',flush=True)
    save_json(out/'local_anchor_inventory.json',logs)
    return CoordinateMap(global_fit['matrix'],centers,residuals,args.anchor_step*1.5),logs


def mapping_qc(qraw,hraw,qfactor,hfactor,mapping,out):
    qimage,_=qpi_display(qraw[0]);qimage=np.asarray(qimage)
    h,w=qraw.shape[-2:]
    yy,xx=np.mgrid[:h,:w]
    points=np.column_stack([(xx.ravel()+.5)*qfactor-.5,(yy.ravel()+.5)*qfactor-.5])
    hxy,_=mapping.map(points)
    hxy=(hxy-(hfactor-1)/2)/hfactor
    rgb=hraw.transpose(1,2,0).clip(0,255).astype('uint8')
    warped=cv2.remap(rgb,hxy[:,0].reshape(h,w).astype('float32'),hxy[:,1].reshape(h,w).astype('float32'),cv2.INTER_LINEAR)
    sheet=Image.new('RGB',(w*2,(h+35)*2),'white');draw=ImageDraw.Draw(sheet)
    for i,(title,array) in enumerate([('QPI display only',qimage),('Mapped HE - candidate',warped),
            ('Overlay',cv2.addWeighted(qimage,.5,warped,.5,0)),
            ('Checkerboard',np.where((((xx//max(1,w//10)+yy//max(1,h//10))%2)>0)[:,:,None],qimage,warped))]):
        x,y=i%2*w,i//2*(h+35);draw.text((x+5,y+8),title,fill='black');sheet.paste(Image.fromarray(array),(x,y+35))
    sheet.save(out/'mapping_qc.jpg',quality=92)


TILE_FIELDS=['sample_id','roi_id','pair_id','tile_id','x','y','width','height','split',
             'qpi_path','he_path','mask_path','mapping_status','qpi_nonzero_fraction',
             'he_valid_fraction','nearest_local_anchor_px','review_status','message']


def export_tiles(row,qpi,he,mapping,out,args):
    height,width=qpi.shape[-2:];size=args.tile_size
    counts={};area=valid_area=0;examples=[]
    example_positions={(int(r),int(c)) for r in np.linspace(0,math.ceil(height/size)-1,4).astype(int)
                       for c in np.linspace(0,math.ceil(width/size)-1,3).astype(int)}
    inventory=out/'tiles.tsv'
    with inventory.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=TILE_FIELDS,delimiter='\t');writer.writeheader()
        for y in range(0,height,size):
            for x in range(0,width,size):
                bh,bw=min(size,height-y),min(size,width-x)
                tile_id=f'{row["pair_id"]}_x{x}_y{y}'
                record={k:row[k] for k in ['sample_id','roi_id','pair_id']}
                record.update(tile_id=tile_id,x=x,y=y,width=bw,height=bh,split=split_tile(x,width,bw,args.split_gap),
                    qpi_path='',he_path='',mask_path='',mapping_status='unresolved',qpi_nonzero_fraction=0,
                    he_valid_fraction=0,nearest_local_anchor_px='',review_status='unreviewed',message='')
                raw=qpi[0,y:y+bh,x:x+bw].compute(scheduler='synchronous')
                support=np.isfinite(raw)&(raw!=0)
                record['qpi_nonzero_fraction']=float(support.mean());area+=int(support.sum())
                if not support.any():
                    record['mapping_status']='zero_padding'
                else:
                    qpath=out/f'QPI_x{x}_y{y}.tif'
                    if not args.resume or not qpath.exists():
                        temp=qpath.with_suffix('.tmp.tif')
                        tifffile.imwrite(temp,raw,compression='deflate',metadata={'axes':'YX'})
                        temp.replace(qpath)
                    record['qpi_path']=str(qpath)
                    try:
                        if mapping is None:
                            raise ValueError('Global mapping unresolved; QPI retained')
                        yy,xx=np.mgrid[y:y+bh,x:x+bw]
                        xy=np.column_stack([xx.ravel(),yy.ravel()])
                        probe=xy[np.linspace(0,len(xy)-1,min(25,len(xy))).astype(int)]
                        if not mapping.valid_jacobian(probe):
                            raise ValueError('Local field folds or has excessive distortion; QPI retained')
                        hxy,distance=mapping.map(xy)
                        rgb,valid=sample_he(he,hxy,(bh,bw));valid &= support
                        fraction=float(valid.sum()/support.sum())
                        record['he_valid_fraction']=fraction;valid_area+=int(valid.sum())
                        nearest=float(distance.min())
                        record['nearest_local_anchor_px']=nearest if np.isfinite(nearest) else ''
                        if not valid.any():
                            raise ValueError('No mapped H&E support; QPI retained')
                        hpath=out/f'HE_x{x}_y{y}.png';mpath=out/f'MASK_x{x}_y{y}.png'
                        if not args.resume or not hpath.exists() or not mpath.exists():
                            save_png(hpath,rgb);save_png(mpath,valid.astype('uint8')*255)
                        record.update(he_path=str(hpath),mask_path=str(mpath),
                                      mapping_status='local_supported' if distance.max()<=mapping.radius else 'global_only')
                        # Fixed coordinate sampling, not selected for visual success.
                        if (y//size,x//size) in example_positions:
                            qi,_=qpi_display(raw)
                            examples.append((tile_id,qi,Image.fromarray(rgb)))
                    except Exception as exc:
                        record['message']=str(exc)
                counts[record['mapping_status']]=counts.get(record['mapping_status'],0)+1
                writer.writerow(record)
            handle.flush()
    # Candidate manifests include ALL mapped non-guard tiles, regardless of support tier.
    with inventory.open() as handle:
        rows=list(csv.DictReader(handle,delimiter='\t'))
    for split in ['train','validation','heldout']:
        with (out/f'{split}.tsv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=TILE_FIELDS,delimiter='\t');writer.writeheader()
            writer.writerows(r for r in rows if r['split']==split and r['he_path'])
    if examples:
        panel=256;sheet=Image.new('RGB',(2*panel,len(examples)*(panel+30)),'white');draw=ImageDraw.Draw(sheet)
        for i,(name,qi,hi) in enumerate(examples):
            top=i*(panel+30);draw.text((4,top+5),name,fill='black')
            qi.thumbnail((panel,panel));hi.thumbnail((panel,panel))
            sheet.paste(qi,(0,top+30));sheet.paste(hi,(panel,top+30))
        sheet.save(out/'tile_examples.jpg',quality=94)
    return dict(tile_counts=counts,qpi_nonzero_pixels=area,mapped_nonzero_pixels=valid_area,
                mapped_nonzero_fraction=valid_area/area if area else 0,
                candidate_split_counts={s:sum(r['split']==s and bool(r['he_path']) for r in rows)
                                        for s in ['train','validation','heldout']},
                denominator_note='Nonzero QPI support includes glass/background; this is not tissue segmentation or accuracy',
                status='candidate_dataset_unreviewed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--list-pairs',action='store_true')
    parser.add_argument('--task-index',type=int,help='Zero-based manifest row, matching SLURM_ARRAY_TASK_ID')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--matcher',choices=['loftr','sift'],default='loftr')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--weights',choices=['outdoor','indoor'],default='outdoor')
    parser.add_argument('--checkpoint',type=Path,help='Optional already-downloaded publisher LoFTR checkpoint')
    parser.add_argument('--cache-weights',action='store_true',help='Download/load matcher on CPU once, then exit')
    parser.add_argument('--confidence',type=float,default=.5)
    parser.add_argument('--no-sift-assist',action='store_true',help='Disable complementary CPU SIFT matches when using LoFTR')
    parser.add_argument('--global-sizes',type=int,nargs='+',default=[640,960])
    parser.add_argument('--rotations',type=int,nargs='+',choices=[0,90,180,270],default=[0,90,180,270])
    parser.add_argument('--global-error-px',type=float,default=96.)
    parser.add_argument('--min-inliers',type=int,default=12)
    parser.add_argument('--anchor-step',type=int,default=3072)
    parser.add_argument('--local-spans',type=int,nargs='+',default=[4096,8192])
    parser.add_argument('--local-size',type=int,default=768)
    parser.add_argument('--local-error-px',type=float,default=24.)
    parser.add_argument('--tile-size',type=int,default=512)
    parser.add_argument('--split-gap',type=int,default=512)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--anchors-only',action='store_true',help='Skip tile writing; default writes paired candidates')
    args=parser.parse_args()
    with args.manifest.open() as handle:
        reader=csv.DictReader(handle,delimiter='\t')
        if not {'sample_id','roi_id','pair_id','qpi_path','he_path'}<=set(reader.fieldnames or []):
            parser.error('Manifest is missing required pairing fields')
        rows=list(reader)
    if len({r['pair_id'] for r in rows})!=len(rows):
        parser.error('Duplicate pair IDs')
    if args.list_pairs:
        for i,row in enumerate(rows):print(f'{i}\t{row["pair_id"]}')
        return 0
    if args.cache_weights:
        Matcher(args.matcher,'cpu',args.weights,args.confidence,args.checkpoint,not args.no_sift_assist)
        print('Matcher weights cached and loaded successfully')
        return 0
    if args.task_index is None or not 0<=args.task_index<len(rows):
        parser.error('A valid --task-index is required')
    if args.output_dir is None or not args.output_dir.is_dir():
        parser.error('Create --output-dir with mkdir -p before running')
    if args.tile_size<64 or args.anchor_step<64 or args.split_gap<0 or args.min_inliers<4:
        parser.error('tile-size/anchor-step >=64, split-gap >=0 and min-inliers >=4 required')
    if min(args.global_sizes+[args.local_size]+args.local_spans)<64 or not 0<=args.confidence<=1:
        parser.error('image/search sizes >=64 and confidence between 0 and 1 required')
    row=rows[args.task_index];out=args.output_dir.resolve()
    # Prevent incompatible cache reuse; fingerprint includes source metadata and settings.
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ['resume','output_dir','anchors_only']}
    config['pair']=row
    config['implementation_sha256']=hashlib.sha256(
        Path(__file__).read_bytes()+Path(__file__).with_name('anchor_geometry.py').read_bytes()+
        Path(__file__).with_name('check_pair_coordinates.py').read_bytes()).hexdigest()
    if args.checkpoint:
        checkpoint_stat=args.checkpoint.stat()
        config['checkpoint_file']={'size':checkpoint_stat.st_size,'mtime_ns':checkpoint_stat.st_mtime_ns}
    for mod in ['qpi','he']:
        path=Path(row[f'{mod}_path'])
        if not path.is_absolute():parser.error('Image paths must be absolute')
        stat=path.stat();config[f'{mod}_file']={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    run_path=out/'run_config.json'
    if run_path.exists():
        if not args.resume:parser.error('Outputs exist; use --resume or a fresh directory')
        if json.loads(run_path.read_text())['fingerprint']!=fingerprint:
            parser.error('Settings or sources changed; use a fresh output directory')
    elif any(out.iterdir()):parser.error('Output directory is not empty')
    save_json(run_path,dict(fingerprint=fingerprint,config=config))
    start=time.time()
    try:
        matcher=Matcher(args.matcher,args.device,args.weights,args.confidence,args.checkpoint,not args.no_sift_assist)
        cv2.setRNGSeed(0)
        with open_image(row['qpi_path']) as qpi,open_image(row['he_path']) as he:
            if qpi.shape[0]!=1 or he.shape[0]!=3 or he.dtype!=np.uint8:
                raise ValueError('Expected single-channel QPI and uint8 RGB H&E')
            save_json(out/'source_metadata.json',dict(qpi=array_stats(qpi),he=array_stats(he)))
            qr,qf=thumbnail(qpi,max(args.global_sizes));hr,hf=thumbnail(he,max(args.global_sizes))
            best=global_search(qr,hr,qf,hf,matcher,out,qpi.shape[-2:],args)
            if best is None:
                print('Trying outline-proposed windows to recover distributed anchors',flush=True)
                best=shape_bootstrap(qr,hr,qf,hf,matcher,out,qpi.shape[-2:],args)
            if best is None:
                print('Trying native-resolution windows under candidate overlays',flush=True)
                best=full_resolution_bootstrap(qpi,he,qf,hf,matcher,out,args)
            if best is None:
                mapping,logs=None,[]
                status='global_unresolved'
            else:
                mapping,logs=local_search(qpi,he,best,matcher,out,args)
                save_json(out/'coordinate_map.json',dict(direction='QPI_xy_to_HE_xy',global_he_to_qpi=best['matrix'].tolist(),
                    local_centers_qpi_xy=mapping.centers.tolist(),local_residuals_he_xy=mapping.residuals.tolist(),
                    support_radius_px=mapping.radius,interpolation='inverse-distance residual; Gaussian taper outside radius',
                    status='candidate_unreviewed'))
                mapping_qc(qr,hr,qf,hf,mapping,out);status='mapping_candidate'
            coverage=export_tiles(row,qpi,he,mapping,out,args) if not args.anchors_only else {}
            summary=dict(pair_id=row['pair_id'],sample_id=row['sample_id'],
                local_supported=sum(r['status']=='supported' for r in logs),local_windows=len(logs),
                elapsed_seconds=time.time()-start,**coverage)
            # Keep model-level status separate from dataset-level status.
            summary['mapping_status']=status
            summary.setdefault('status',status)
            summary['versions']={p:importlib.metadata.version(p) for p in ['numpy','opencv-python-headless','tifffile']}
            save_json(out/'coverage.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
        return 0 if mapping is not None else 1
    except Exception as exc:
        save_json(out/'failure.json',dict(pair_id=row['pair_id'],error=f'{type(exc).__name__}: {exc}',elapsed_seconds=time.time()-start))
        raise


if __name__=='__main__':
    sys.exit(main())
