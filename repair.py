"""CPU background repair. Geometry is shared by the two preview modes."""
import base64
from time import perf_counter

import cv2 as cv
import numpy as np


def features(frame, valid):
    mask = cv.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8))
    keys, desc = cv.SIFT_create(nfeatures=800, contrastThreshold=.02).detectAndCompute(
        cv.cvtColor(frame, cv.COLOR_BGR2GRAY), mask)
    return np.float32([p.pt for p in keys]), desc


def align(src, dst, size):
    a, da = src
    b, db = dst
    if da is None or db is None or len(db) < 2:
        return None
    pairs = cv.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < .75*n.distance]
    if len(good) < 12:
        return None
    p = a[[m.queryIdx for m in good]]
    q = b[[m.trainIdx for m in good]]
    h, keep = cv.findHomography(p, q, cv.RANSAC, 2)
    if h is None or keep.sum() < max(12, len(good)*.35):
        return None
    w, height = size
    corners = np.float32([[0, 0], [w, 0], [w, height], [0, height]])
    warped = cv.perspectiveTransform(corners[None], h)[0]
    if (not cv.isContourConvex(warped) or
            not .55 < cv.contourArea(warped, oriented=True)/(w*height) < 1.8):
        return None
    if np.max(np.linalg.norm(corners-warped, axis=1)) < .8:
        return np.eye(3)
    return h


def bounds(mask, margin=24):
    x, y, w, h = cv.boundingRect(mask.astype(np.uint8))
    return (slice(max(y-margin, 0), min(y+h+margin, mask.shape[0])),
            slice(max(x-margin, 0), min(x+w+margin, mask.shape[1])))


def refine(source, current, valid, known):
    """Extend small optical-flow residuals and exposure changes into the hole."""
    support = valid & known
    if min(valid.shape) < 20 or support.sum() < 128:
        return source, valid
    gray = cv.cvtColor(source, cv.COLOR_BGR2GRAY)
    target = cv.cvtColor(current, cv.COLOR_BGR2GRAY)
    target[~support] = gray[~support]
    # Only estimate flow on visible context, never match the train to the trees.
    flow = cv.calcOpticalFlowFarneback(target, gray, None, .5, 2, 15, 2, 5, 1.1, 0)
    quality = support & (np.max(np.abs(flow), axis=2) < 4)
    quality &= cv.absdiff(gray, target) < 35
    if quality.sum() < 96:
        return source, valid
    weights = quality.astype(np.float32)
    def smooth(a):
        return cv.blur(cv.blur(a, (41, 41)), (41, 41))
    residual = smooth(flow * weights[..., None]) / (smooth(weights)[..., None]+.04)
    y, x = np.indices(valid.shape, dtype=np.float32)
    coords = np.dstack((x, y)) + residual
    shifted = cv.remap(source, coords, None, cv.INTER_LINEAR)
    usable = cv.remap(valid.astype(np.float32), coords, None, cv.INTER_LINEAR) > .999
    ring = quality & usable
    if ring.sum() >= 96:
        delta = current[ring].astype(np.int16) - shifted[ring]
        offset = np.clip(np.median(delta, axis=0), -15, 15)
        shifted = cv.add(shifted, tuple(map(float, offset)))
    return shifted, usable


class Repair:
    def __init__(self, frames, erase, guard=None):
        self.frames = frames
        self.erase = erase
        self.valid = erase == 0
        if guard is not None:
            self.valid &= guard < 128
        self.patched = 0
        self.uncertain = np.zeros_like(erase)
        self.size = frames.shape[2], frames.shape[1]
        self.content = np.ones(frames.shape[1:3], bool)
        # Ignore persistent black bars at the edge, not dark objects in the scene.
        gray = np.stack([cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in frames[::4]])
        for axis in (1, 2):
            active = np.flatnonzero(np.max(gray.mean(axis=axis), axis=0) > 10)
            if len(active):
                ok = np.zeros(gray.shape[3-axis], bool)
                ok[max(0, active[0]):active[-1]+1] = True
                self.content &= ok if axis == 1 else ok[:, None]
        self.valid &= self.content
        desc = [features(a, v) for a, v in zip(frames, self.valid)]
        anchor = len(desc)//2
        self.transforms = [align(d, desc[anchor], self.size) if i != anchor else np.eye(3)
                           for i, d in enumerate(desc)]

    def candidates(self, t, crop, hole, limit):
        """Rank references by how many additional hole pixels they expose."""
        if self.transforms[t] is None:
            return []
        sy, sx = crop
        to_local = np.array([[1, 0, -sx.start], [0, 1, -sy.start], [0, 0, 1]])
        to_local = to_local @ np.linalg.inv(self.transforms[t])
        step = 4
        small = hole[::step, ::step]
        if not small.any():
            step, small = 1, hole
        donors = []
        for j, h in enumerate(self.transforms):
            if j == t or h is None:
                continue
            matrix = to_local @ h
            reduced = np.diag([1/step, 1/step, 1]) @ matrix
            visible = cv.warpPerspective(self.valid[j].view(np.uint8), reduced,
                                         small.shape[::-1], flags=cv.INTER_NEAREST)
            exposure = visible[small]
            if exposure.any():
                donors.append((j, matrix, exposure))
        chosen = []
        hits = np.zeros(int(small.sum()), np.float32)
        while donors and len(chosen) < limit:
            weights = 1/(1+hits*hits)
            best = max(range(len(donors)), key=lambda i:
                       np.dot(donors[i][2], weights)/(1+.004*abs(t-donors[i][0])))
            j, matrix, exposure = donors.pop(best)
            chosen.append((j, matrix))
            hits += exposure
        return chosen

    def patch(self, t, fine=False):
        hole = (self.erase[t] > 0) & self.content
        if not hole.any():
            return None
        crop = bounds(hole)
        current = self.frames[t][crop]
        region = hole[crop]
        samples = []
        for j, transform in self.candidates(t, crop, region, 16 if fine else 6):
            size = region.shape[::-1]
            valid = cv.warpPerspective(self.valid[j].astype(np.float32), transform, size) > .999
            source = cv.warpPerspective(self.frames[j], transform, size)
            if fine:
                source, valid = refine(source, current, valid, self.valid[t][crop])
            sample = source[region].astype(np.int16)
            sample[~valid[region]] = 256
            samples.append(sample)
        if not samples:
            self.uncertain[t][crop][region] = 255
            if fine and not region.all():
                from patchmatch import fill
                self.patched += int(region.sum())
                return crop, fill(current,region)
            return None
        stack = np.stack(samples)
        counts = (stack[..., 0] < 256).sum(0)
        stack.sort(axis=0)
        median = stack[counts//2, np.arange(len(counts))]
        result = current.copy()
        result[region] = np.minimum(median, 255)
        missing = np.zeros(region.shape, np.uint8)
        missing[region] = counts == 0
        if fine:
            self.uncertain[t][crop][region] = np.uint8(counts < 3)*255
        if missing.any():
            # Exclude pillarboxing and letterboxing from the inpaint boundary.
            inner = bounds(self.content[crop], margin=0)
            if fine:
                from patchmatch import fill
                self.patched += int(missing[inner].sum())
                result[inner] = fill(result[inner], missing[inner])
                return crop, result
            border = 5
            padded = cv.copyMakeBorder(result[inner], *([border]*4), cv.BORDER_REPLICATE)
            holes = cv.copyMakeBorder(missing[inner], *([border]*4), cv.BORDER_REPLICATE)
            filled = cv.inpaint(padded, holes, 4, cv.INPAINT_TELEA)
            result[inner] = filled[border:-border, border:-border]
        return crop, result


def stabilize(repair, patches, t):
    """Blend nearby aligned predictions only where both frames required repair."""
    crop, current = patches[t]
    sy, sx = crop
    to_local = np.array([[1, 0, -sx.start], [0, 1, -sy.start], [0, 0, 1]])
    if repair.transforms[t] is None:
        return current
    camera = to_local @ np.linalg.inv(repair.transforms[t])
    total = current.astype(np.float32)
    weights = np.ones(current.shape[:2], np.float32)
    for j in (t-1, t+1):
        if not 0 <= j < len(patches) or patches[j] is None or repair.transforms[j] is None:
            continue
        (y, x), other = patches[j]
        h = camera @ repair.transforms[j] @ np.array([[1,0,x.start], [0,1,y.start], [0,0,1]])
        size = weights.shape[::-1]
        aligned = cv.warpPerspective(other, h, size)
        usable = cv.warpPerspective(repair.erase[j,y,x], h, size) > 220
        diff = cv.absdiff(aligned, current).mean(axis=2)
        w = (.6 * usable / (1 + (diff/18)**2)).astype(np.float32)
        total += aligned * w[...,None]
        weights += w
    return np.rint(total/weights[...,None]).astype(np.uint8)


def encode_modes(frames, masks, progress=None, wide=None, guard=None, propainter=False):
    start = perf_counter()
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    if wide is None:
        wide = [cv.dilate(m,kernel) for m in masks]
    erase = np.stack([cv.GaussianBlur(m, (7, 7), 1.15) for m in wide])
    if guard is not None:
        erase[guard>=128] = 0
    repair = Repair(frames, erase, guard)
    setup = perf_counter()-start
    modes = {}
    guide = frames.copy() if propainter else None
    for name in ('fast', 'fine'):
        start = perf_counter()
        raw = []
        for t in range(len(frames)):
            if progress and t % 6 == 0:
                progress(name, t, len(frames))
            raw.append(repair.patch(t, name == 'fine'))
        patches = []
        for t, patch in enumerate(raw):
            if patch is None:
                patches.append(None)
                continue
            (sy, sx), rgb = patch
            if name == 'fine':
                rgb = stabilize(repair, raw, t)
                if propainter:
                    guide[t,sy,sx] = rgb
            _, jpg = cv.imencode('.jpg', rgb, [cv.IMWRITE_JPEG_QUALITY, 96])
            patches.append([sx.start, sy.start, base64.b64encode(jpg).decode('ascii')])
        modes[name] = dict(seconds=round(setup + perf_counter()-start, 3), patches=patches)
    modes['fine']['patchPixels'] = repair.patched
    if propainter:
        from video_fill import paint
        start = perf_counter()
        # Do not synthesize areas that were actually visible in multiple frames.
        uncertain = repair.uncertain
        sy,sx = bounds(repair.content,0)
        need = uncertain[:,sy,sx]
        restored = paint(guide[:,sy,sx],need,progress or (lambda *_: None)) if need.any() else guide[:,sy,sx]
        patches = []
        for t,(prediction,m) in enumerate(zip(restored,erase)):
            image = guide[t]
            alpha = cv.GaussianBlur(need[t], (5,5), .95)[:,:,None]/255.
            image[sy,sx] = np.rint(image[sy,sx]*(1-alpha)+prediction*alpha).astype(np.uint8)
            if not m.any():
                patches.append(None)
                continue
            y,x = bounds(m)
            _, jpg = cv.imencode('.jpg',image[y,x],[cv.IMWRITE_JPEG_QUALITY,96])
            patches.append([x.start,y.start,base64.b64encode(jpg).decode('ascii')])
        modes['ai'] = dict(seconds=round(modes['fine']['seconds']+perf_counter()-start,3),
                           aiPixels=int(np.count_nonzero(need)),patches=patches)
    return modes
