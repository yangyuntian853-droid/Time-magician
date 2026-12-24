"""CPU adapter for the optional, non-commercial sczhou/ProPainter models."""
from functools import lru_cache
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent/'models'


@lru_cache(maxsize=1)
def networks():
    from setup_repair import verify
    verify('pp')
    sys.path.insert(0,str(ROOT/'ProPainter'))
    try:
        from model.modules.flow_comp_raft import RAFT_bi
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet
        from model.propainter import InpaintGenerator
    finally:
        sys.path.pop(0)
    w = ROOT/'pp-weights'
    return (RAFT_bi(str(w/'raft-things.pth'),device='cpu').eval(),
            RecurrentFlowCompleteNet(str(w/'recurrent_flow_completion.pth')).eval(),
            InpaintGenerator(model_path=str(w/'ProPainter.pth')).eval())


def paint(frames, erase, progress):
    """Run overlapping windows, accepting only the central frames of each window."""
    import torch
    n,h,w = frames.shape[:3]
    if n < 2:
        raise ValueError('ProPainter 至少需要两帧')
    progress('载入 ProPainter',0,n)
    raft,completion,net = networks()
    size = tuple(max(128,round(x*320/max(w,h)/8)*8) for x in (w,h))
    # RGB input in [-1,1]. Preserve tiny mask structures during downsampling.
    clip = np.stack([cv.resize(a,size,interpolation=cv.INTER_AREA) for a in frames])
    holes = np.stack([cv.resize(m,size,interpolation=cv.INTER_AREA)>0 for m in erase])
    video = torch.from_numpy(clip[:,:,:,::-1].copy()).permute(0,3,1,2).float()/127.5-1
    mask = torch.from_numpy(holes[:,None]).float()
    output = []
    with torch.inference_mode():
        for start in range(0,n,6):
            stop = min(n,start+6)
            progress('ProPainter 视频补全',start,n)
            if not holes[start:stop].any():
                output.extend(frames[start:stop])
                continue
            a,b = max(0,start-2),min(n,stop+2)
            x,m = video[None,a:b],mask[None,a:b]
            flow = raft(x,iters=8)
            predicted,_ = completion.forward_bidirect_flow(flow,m)
            flow = completion.combine_flow(flow,predicted,m)
            known = x*(1-m)
            prop,remaining = net.img_propagation(known,flow,m,'nearest')
            result = net(known+prop.reshape_as(x)*m,flow,m,remaining.reshape_as(m),b-a)
            rgb = result.reshape_as(x)[0,start-a:stop-a].permute(0,2,3,1)
            if not torch.isfinite(rgb).all():
                raise RuntimeError('ProPainter 输出异常')
            pixels = ((rgb+1)*127.5).round().clamp(0,255).byte().numpy()
            output.extend(cv.resize(p[:,:,::-1],(w,h),interpolation=cv.INTER_CUBIC) for p in pixels)
    return output
