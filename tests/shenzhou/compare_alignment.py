"""Measure masked-region recovery on the cached clip. No model or network needed."""
import base64
import json
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
TARGETS = [0, 8, 16, 24, 31, 36, 42, 47]
# Fixed screen region covering the sign, trees and fence, excluding pillarboxing.
X, Y, W, H = 330, 185, 390, 165
ROI = np.s_[Y:Y+H, X:X+W]
METHODS = ('identity', 'similarity', 'homography')


def decode(s):
    return cv.imdecode(np.frombuffer(base64.b64decode(s), np.uint8), cv.IMREAD_COLOR)


def load(clip):
    if clip == 'coast':
        return json.loads((HERE.parents[1] / 'sample.json').read_text())
    html = (HERE / 'preview.html').read_text()
    sample, _ = json.JSONDecoder().raw_decode(html.split(' SAMPLE=', 1)[1])
    return sample


def decode_clip(clip):
    sample = load(clip)
    frames = [decode(f) for f in sample['frames']]
    assert len(frames) == 48 and frames[0].shape == (468, 832, 3)
    # G channel is the project's feathered erase matte. Keep only unaffected pixels.
    valid = [decode(m)[:, :, 1] == 0 for m in sample['models']['edge']['masks']]
    if clip == 'station':
        for v in valid:
            v[:, :106] = False
            v[:, 726:] = False
    return frames, valid


def features(image, valid, hide=False):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    usable = valid.astype('uint8') * 255
    if hide:
        gray[ROI] = 0
        usable[ROI] = 0
    usable = cv.erode(usable, np.ones((25,25), np.uint8))
    kp, descriptors = cv.SIFT_create(nfeatures=900, contrastThreshold=.02).detectAndCompute(gray, usable)
    return np.float32([p.pt for p in kp]), descriptors


def fit(source, target):
    a, da = source
    b, db = target
    matrices = {'identity': np.eye(3)}
    if da is None or db is None or len(db) < 2:
        return matrices
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m,n in pairs if m.distance < .75*n.distance]
    if len(good) < 12:
        return matrices
    p = a[[m.queryIdx for m in good]]
    q = b[[m.trainIdx for m in good]]
    s, ins = cv.estimateAffinePartial2D(p, q, method=cv.RANSAC, ransacReprojThreshold=2.)
    h, inh = cv.findHomography(p, q, cv.RANSAC, 2.)
    if s is not None and ins.sum() >= 12:
        matrices['similarity'] = np.vstack((s,[0,0,1]))
    if h is not None and inh.sum() >= 12:
        matrices['homography'] = h
    return matrices


def recover(samples):
    # Same upper median as pack.py. Invalid contributions sort to the end.
    if not samples:
        return np.zeros((H,W,3),np.int16), np.zeros((H,W),np.int16)
    stack = np.stack(samples)
    count = (stack[..., 0] < 256).sum(axis=0)
    stack.sort(axis=0)
    rgb = np.take_along_axis(stack, (count//2)[None,:,:,None], axis=0)[0]
    return rgb, count


def evaluate(t, frames, valid, cache):
    target = features(frames[t], valid[t], hide=True)
    samples = {k: [] for k in METHODS}
    to_crop = np.array([[1,0,-X], [0,1,-Y], [0,0,1]])
    for j, source in enumerate(cache):
        if abs(t-j) < 6:
            continue
        for name, matrix in fit(source, target).items():
            transform = to_crop @ matrix
            use = cv.warpPerspective(valid[j].astype(np.float32), transform, (W,H)) >= .999
            rgb = cv.warpPerspective(frames[j], transform, (W,H)).astype(np.int16)
            rgb[~use] = 256
            samples[name].append(rgb)
    values = {k:recover(v) for k,v in samples.items()}
    visible = valid[t][ROI]
    common = visible & np.logical_and.reduce([n >= 3 for _,n in values.values()])
    assert common.any()
    hole = ~visible

    row = {'frame':t+1, 'visible':int(visible.sum()), 'hole':int(hole.sum()), 'common':int(common.sum())}
    for k, (rgb, n) in values.items():
        error = np.abs(rgb[common] - frames[t][ROI][common])
        row[k] = {'mae':round(float(error.mean()), 4),
                  'visible_coverage_pct':round(float((n[visible]>=3).mean()*100), 2),
                  'hole_supported':int((n[hole]>=3).sum()),
                  'sources':len(samples[k])}
    # Test a cap on equally spaced donors. Score full and capped on the same pixels.
    full, _ = values['homography']
    pool = samples['homography']
    for cap in (8,16):
        ids = np.linspace(0,len(pool)-1,min(cap,len(pool))).round().astype(int)
        rgb, n = recover([pool[i] for i in ids])
        shared = common & (n >= 3)
        assert shared.any()
        row[f'cap{cap}'] = {
            'mae': round(float(np.abs(rgb[shared]-frames[t][ROI][shared]).mean()),4),
            'paired_full_mae': round(float(np.abs(full[shared]-frames[t][ROI][shared]).mean()),4),
            'hole_supported': int((n[hole]>=3).sum()),
            'visible_coverage_pct': round(float((n[visible]>=3).mean()*100),2)
        }
    return row


def bench(clip):
    cv.setRNGSeed(42)
    images, usable = decode_clip(clip)
    cache = [features(a,v) for a,v in zip(images, usable)]
    rows = [evaluate(t,images,usable,cache) for t in TARGETS]
    summary = {}
    for k in (*METHODS, "cap8", "cap16"):
        summary[k] = {
            'mean_frame_mae':round(float(np.mean([r[k]['mae'] for r in rows])),3),
            'visible_coverage_pct':round(float(np.mean([r[k]['visible_coverage_pct'] for r in rows])),3),
            'hole_coverage_pct':round(100*sum(r[k]['hole_supported'] for r in rows)/sum(r['hole'] for r in rows),3)
        }
        if k.startswith('cap'):
            summary[k]['paired_full_mae'] = round(float(np.mean([r[k]['paired_full_mae'] for r in rows])),3)
    return {'summary':summary, 'frames':rows}


if __name__ == '__main__':
    cv.setNumThreads(2)
    print(json.dumps({'opencv':cv.__version__, 'numpy':np.__version__,
                      'station':bench('station'), 'coast':bench('coast')}, indent=2))
