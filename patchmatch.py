"""Local PatchMatch inpainting with a coarse initial estimate and patch voting."""
import cv2 as cv
import numpy as np


def fill(image, missing):
    """Only write missing pixels. Donors must be fully observed 5x5 patches."""
    if not missing.any():
        return image
    seed = cv.inpaint(image, missing.astype(np.uint8), 4, cv.INPAINT_TELEA)
    h,w = missing.shape
    if min(h,w) < 7 or missing.all():
        return seed
    # Bound the number of patch centers on large holes.
    if np.count_nonzero(missing) > 6000:
        size = (w//2,h//2)
        coarse = fill(cv.resize(image,size,interpolation=cv.INTER_AREA),
                      cv.resize(missing.astype(np.float32),size,interpolation=cv.INTER_AREA)>0)
        seed[missing>0] = cv.resize(coarse,(w,h))[missing>0]
        return seed
    forbidden = cv.dilate(missing.astype(np.uint8), np.ones((5,5),np.uint8))
    forbidden[:2] = forbidden[-2:] = 1
    forbidden[:,:2] = forbidden[:,-2:] = 1
    donors = np.argwhere(forbidden==0)
    if len(donors)==0:
        return seed
    _, nearest = cv.distanceTransformWithLabels(forbidden,cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
    y,x = np.nonzero(missing)
    loc = donors[nearest[y,x]-1].copy()
    pad = cv.copyMakeBorder(seed,2,2,2,2,cv.BORDER_REFLECT)
    known = np.pad((missing==0).astype(np.float32),2,mode='reflect')
    dy,dx = np.mgrid[:5,:5].reshape(2,-1)
    def gather(a, r, c):
        return a[r[:,None]+dy,c[:,None]+dx]
    target = gather(pad,y,x).astype(np.float32)
    weight = .16+gather(known,y,x)
    cost = np.full(len(x),np.inf)
    ids = np.full((h,w),-1)
    ids[y,x] = np.arange(len(y))
    rng = np.random.default_rng(42)

    def consider(pos):
        a,b = pos.T
        ok = (a>=2)&(a<h-2)&(b>=2)&(b<w-2)
        use = np.flatnonzero(ok)
        use = use[forbidden[a[use],b[use]]==0]
        if not len(use):
            return
        diff = gather(pad,a[use],b[use])-target[use]
        err = (np.einsum('ijk,ijk->ij',diff,diff)*weight[use]).sum(axis=1)
        better = err < cost[use]
        loc[use[better]] = pos[use[better]]
        cost[use[better]] = err[better]

    consider(loc.copy())
    consider(donors[rng.integers(len(donors),size=len(y))])
    for direction in [1,-1,1]:
        for step in (8,4,2,1):
            for dr,dc in ((direction*step,0),(0,direction*step)):
                n = ids[np.clip(y-dr,0,h-1),np.clip(x-dc,0,w-1)]
                candidate = loc[n]+[dr,dc]
                candidate[n<0] = -1
                consider(candidate)
        radius = min(96,max(h,w))
        while radius:
            consider(loc+rng.integers(-radius,radius+1,loc.shape))
            radius //= 2
    # Vote from overlapping nearest patches to avoid isolated speckles.
    accum = np.zeros((len(y),3),np.float32)
    votes = np.zeros(len(y),np.float32)
    for dr,dc in zip(dy-2,dx-2):
        r,c = y-dr,x-dc
        n = ids[np.clip(r,0,h-1),np.clip(c,0,w-1)]
        use = np.flatnonzero((n>=0)&(r>=0)&(r<h)&(c>=0)&(c<w))
        idx = n[use]
        a,b = loc[idx].T
        confidence = 1/(1+cost[idx]/20000)
        accum[use] += image[a+dr,b+dc]*confidence[:,None]
        votes[use] += confidence
    seed[y,x] = np.rint(accum/votes[:,None]).clip(0,255)
    return seed
