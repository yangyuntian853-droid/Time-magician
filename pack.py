"""Prepare a compact browser-editable set of true prediction masks and a clean plate."""
import cv2, numpy as np, base64

def b64(data):
    return base64.b64encode(data).decode('ascii')

def package(frames,masks,elapsed,erase=None,guard=None):
    # Pixels covered by the object are not allowed to contribute to the background.
    wide=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    small=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    if erase is None: erase=np.stack([cv2.dilate(m,wide) for m in masks])
    bg=frames[0].copy()
    valid=np.sum(erase==0,axis=0)
    for i in range(0,len(bg),32):
        end=i+32
        a=frames[:,i:end].copy()
        a[erase[:,i:end]>0]=255
        a.sort(axis=0)
        bg[i:end]=np.take_along_axis(a,(valid[i:end]//2)[None,:,:,None].astype(np.intp),axis=0)[0]
    missing=(valid==0).astype(np.uint8)*255
    if missing.any():bg=cv2.inpaint(bg,missing,4,cv2.INPAINT_TELEA)
    result=[]
    for t,(m,d) in enumerate(zip(masks,erase)):
        # R: raw mask. G: remove original object. B: foreground with a feathered edge.
        fg=cv2.GaussianBlur(cv2.dilate(m,small),(5,5),.95)
        remove=cv2.GaussianBlur(d,(7,7),1.15)
        if guard is not None:
            fg[guard[t]>=128]=0
            remove[guard[t]>=128]=0
        result.append(b64(cv2.imencode('.png',cv2.merge([fg,remove,m]),[cv2.IMWRITE_PNG_COMPRESSION,5])[1]))
    return dict(masks=result,plate=b64(cv2.imencode('.jpg',bg,[1,96])[1]),elapsed=elapsed,
                found=int(np.any(masks>0,axis=(1,2)).sum()),missing=round(float((missing>0).mean()*100),2))
