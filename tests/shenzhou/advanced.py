"""Exercise all enhancement paths on the 48-frame station clip."""
import base64
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(HERE)]
from compare_alignment import decode, load
from test_modes import render
from engine import track
from enhance import enhance

PROMPT = dict(seed=36, box=[315,249,392,369], points=[[354,303],[352,339]], labels=[1,1])


def run():
    sample = load('station')
    frames = np.stack([decode(z) for z in sample['frames']])
    report = {}
    with tempfile.TemporaryDirectory() as temp:
        for i,s in enumerate(sample['frames']):
            (Path(temp)/f'{i:05d}.jpg').write_bytes(base64.b64decode(s))
        for key,old in sample['models'].items():
            start = time.monotonic()
            manual,_ = track(temp,key,**PROMPT)
            masks = np.stack([decode(m)[:,:,2] for m in old['masks']])
            def progress(name,i,total):
                print(key,name,i,total,round(time.monotonic()-start,2),flush=True)
            out = enhance(frames,masks,old['elapsed'],manual,True,True,progress)
            assert all(len(v['patches'])==48 for v in out['repairs'].values())
            layers = np.stack([decode(m) for m in out['layers']])
            mats = np.stack([decode(m) for m in out['masks']])
            assert not mats[:,:,:,1][manual>0].any()
            assert np.all(layers[:,:,:,1][manual>0]==255)
            assert layers[:,:,:,0].any() and layers[:,:,:,2].any()
            assert out['repairs']['fine']['patchPixels']>0
            roi = np.s_[36,224:229,475:535]
            stats = dict(total_s=round(time.monotonic()-start,2),
                         protected_frames=int(np.any(manual,axis=(1,2)).sum()),
                         added_pixels=int(np.count_nonzero(layers[:,:,:,2])),
                         patchmatch_pixels=out['repairs']['fine']['patchPixels'],
                         ai_pixels=out['repairs']['ai']['aiPixels'],
                         times={k:v['seconds'] for k,v in out['repairs'].items()},
                         dark_pixels_original=int((frames[roi].mean(2)<170).sum()))
            for mode in ('fast','fine','ai'):
                clean = render(frames,out,mats,mode)
                stats[mode+'_dark_pixels']=int((clean[roi].mean(2)<170).sum())
            print(key,stats,flush=True)
            report[key]=stats
            (HERE/f'.{key}.cache').write_text(json.dumps(out,separators=(',',':')))
            (HERE/'advanced.json').write_text(json.dumps(report,indent=2)+'\n')


def build():
    sample = load('station')
    for key in sample['models']:
        sample['models'][key]=json.loads((HERE/f'.{key}.cache').read_text())
    sample['compareCrop']=[91,202,640,120]
    sample['protect']=PROMPT
    ui = (ROOT/'ui.html').read_text().replace('__TOKEN__','').replace('海岸列车','神州站高铁')
    original = (HERE/'preview.html').read_text()
    start='<p><strong>示例来源'
    ui=ui[:ui.index(start)]+original[original.index(start):original.index('</p>',original.index(start))]+ui[ui.index('</p>',ui.index(start)):]
    ui=ui.replace('播放预计算的真实模型输出 · 点击画面暂停，左右键逐帧查看 · 导出无声视频','视频 © Anna Frodesiak · CC BY-SA 3.0 · 分层与修复试验 · 详见使用说明')
    (HERE/'advanced.html').write_text(ui.replace('/*SAMPLE*/null',json.dumps(sample,separators=(',',':'))))


if __name__ == '__main__':
    if '--build-only' not in sys.argv:
        run()
    build()
