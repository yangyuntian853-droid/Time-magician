"""Mask refinement and foreground occlusion for local retiming."""
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np

from repair import Repair, bounds

MODELS = Path(__file__).resolve().parent / 'models'


@lru_cache(maxsize=1)
def depth_net():
    from setup_repair import verify
    verify('depth')
    from transformers import DepthAnythingForDepthEstimation
    return DepthAnythingForDepthEstimation.from_pretrained(
        str(MODELS/'depth-small'), local_files_only=True, use_safetensors=True).eval()


def depth_layers(frames, masks, progress):
    """Infer relative inverse depth. Threshold relative to the subject in each frame."""
    import torch
    net = depth_net()
    h, w = frames.shape[1:3]
    gray = np.max(frames[::4].mean(axis=-1),axis=0)
    ys,xs = np.nonzero((gray.mean(1)>10)[:,None] & (gray.mean(0)>10))
    if not len(ys):
        return np.zeros_like(masks), np.zeros_like(masks)
    sy,sx = slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1)
    height,width = frames[0,sy,sx].shape[:2]
    size = tuple(max(56, round(v*392/max(height,width)/14)*14) for v in (width,height))
    depths = []
    for i, frame in enumerate(frames):
        if i % 4 == 0:
            progress('深度分层', i, len(frames))
        rgb = cv.resize(frame[sy,sx], size, interpolation=cv.INTER_CUBIC)[:,:,::-1]
        values = rgb.astype(np.float32)/255
        values -= np.float32([.485,.456,.406])
        values /= np.float32([.229,.224,.225])
        with torch.inference_mode():
            x = torch.from_numpy(values.transpose(2,0,1).copy())[None]
            z = net(pixel_values=x).predicted_depth[0].numpy()
        z = cv.resize(z, (width,height), interpolation=cv.INTER_CUBIC)
        lo, hi = np.percentile(z[::4,::4], [2,98])
        depth = np.zeros((h,w),np.uint8)
        depth[sy,sx] = np.clip(255*(z-lo)/max(hi-lo,1e-5),0,255).astype(np.uint8)
        depths.append(depth)
    maps = np.stack(depths)
    levels = np.array([np.percentile(d[m>0],75) if m.any() else np.nan
                       for d,m in zip(maps,masks)])
    known = np.flatnonzero(np.isfinite(levels))
    if not len(known):
        return maps, np.zeros_like(masks)
    levels = np.interp(np.arange(len(levels)), known, levels[known])
    near = np.zeros_like(masks)
    for t,d in enumerate(maps):
        level = np.median(levels[max(t-2,0):t+3])
        # Never remove a confident target pixel solely because depth is noisy.
        layer = (d.astype(np.float32)-level-20)/15
        near[t] = np.uint8(255*np.clip(layer,0,1))
        near[t][masks[t]>0] = 0
    return maps, near


def residuals(frames, masks, protection, progress):
    """Find unmasked structures near the silhouette absent in aligned background."""
    scale = max(frames.shape[1:3])/832
    margin = max(5, round(18*scale))
    disc = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*margin+1,)*2)
    exclude = np.maximum(np.stack([cv.dilate(m,np.ones((9,9),np.uint8)) for m in masks]),
                         protection)
    geom = Repair(frames,exclude)
    added = np.zeros_like(masks)
    for t,m in enumerate(masks):
        if t % 6 == 0:
            progress('检测轮廓残影', t, len(masks))
        if not m.any() or geom.transforms[t] is None:
            continue
        ring = (cv.dilate(m,disc)>0) & (m==0) & (protection[t]<32) & geom.content
        if not ring.any():
            continue
        crop = bounds(ring,2)
        band = ring[crop]
        samples = []
        for j, h in geom.candidates(t,crop,band,10):
            size = band.shape[::-1]
            valid = cv.warpPerspective(geom.valid[j].astype(np.float32),h,size)>.999
            pix = cv.warpPerspective(frames[j],h,size)[band].astype(np.int16)
            pix[~valid[band]]=256
            samples.append(pix)
        if len(samples)<3:
            continue
        array = np.stack(samples)
        count = (array[:,:,0]<256).sum(0)
        array.sort(axis=0)
        idx = np.arange(len(count))
        med = array[count//2,idx]
        spread = (array[3*count//4,idx]-array[count//4,idx]).mean(1)
        diff = np.abs(frames[t][crop][band]-med).mean(1)
        hits = np.zeros(band.shape,np.uint8)
        hits[band] = (count>=3) & (diff>np.maximum(36,2*spread+12))
        hits = cv.morphologyEx(hits,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
        # Reject remote changes and large unrelated moving objects.
        prox = cv.dilate(m[crop],np.ones((11,11),np.uint8))>0
        n, labels, stats, _ = cv.connectedComponentsWithStats(hits)
        accepted = np.zeros(n,bool)
        accepted[np.unique(labels[prox])] = True
        accepted &= (stats[:,4] >= 4) & (stats[:,4] < max(70, .12*cv.countNonZero(m)))
        accepted[0] = False
        added[t][crop] = np.uint8(accepted[labels] & band)*255
    return added


def refine_masks(frames, masks, manual, auto_depth, progress):
    maps = near = np.zeros_like(masks)
    if auto_depth:
        maps, near = depth_layers(frames,masks,progress)
    guard = np.maximum(near,manual)
    core = masks.copy()
    core[manual>127] = 0
    extra = residuals(frames,core,guard,progress)
    target = np.maximum(core,extra)
    # Erase thin structures without widening all edges by the same large amount.
    erase = []
    for m,add,p in zip(target,extra,guard):
        radius = int(np.clip(round(np.sqrt(cv.countNonZero(m))*.035),2,6))
        elem = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
        wide = cv.dilate(m,elem)
        wide = np.maximum(wide,cv.dilate(add,np.ones((7,7),np.uint8)))
        wide[p>=128]=0
        erase.append(wide)
    return target,np.stack(erase),guard,np.stack([extra,guard,maps],axis=-1)
