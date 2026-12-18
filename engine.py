"""One click/box seed, propagate forward and backward using Meta's video predictors."""
from pathlib import Path
import os, time, gc
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

BASE=Path(__file__).resolve().parent
SPECS={'edge':('configs/edgetam.yaml','edgetam.pt'),'sam':('configs/sam2.1/sam2.1_hiera_t.yaml','sam2.1_hiera_tiny.pt')}
torch.set_num_threads(min(os.cpu_count() or 4,4))
cv2.setNumThreads(2)
cache={}
@torch.inference_mode()
def track(folder,key,seed,box=None,points=None,labels=None,progress=lambda a,b:None,device="cpu"):
    start=time.perf_counter()
    cfg,f=SPECS[key]
    if (key,device) not in cache:
        cache[key,device]=build_sam2_video_predictor(cfg,str(BASE/'models'/f),device=device,apply_postprocessing=False)
    net=cache[key,device]
    state=net.init_state(video_path=str(folder),offload_video_to_cpu=True)
    n=state['num_frames']
    ids=np.array(points,np.float32) if points else None
    labs=np.array(labels,np.int32) if points else None
    net.add_new_points_or_box(inference_state=state,frame_idx=seed,obj_id=1,box=None if not box else np.array(box,np.float32),points=ids,labels=labs)
    out=[None]*n
    done=0
    for rev in ([False,True] if seed>0 else [False]):
        for idx,_,mask in net.propagate_in_video(state,start_frame_idx=seed,reverse=rev):
            if out[idx] is not None: continue
            out[idx]=(mask[0,0].float().cpu().numpy()>0).astype(np.uint8)*255
            done+=1
            progress(done,n)
    secs=time.perf_counter()-start
    del state
    gc.collect()
    return np.stack(out),round(secs,2)
