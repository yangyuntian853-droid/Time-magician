"""Build a self-contained comparison from original, unchanged segmentation caches."""
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from repair import encode_modes, align, features
from compare_alignment import decode, load


def render(frames, model, masks, mode):
    plate = decode(model['plate'])
    output = []
    for t, source in enumerate(frames):
        bg = plate
        if mode != 'base':
            patch = model['repairs'][mode]['patches'][t]
            if patch:
                x, y, data = patch
                image = decode(data)
                bg = plate.copy()
                bg[y:y+len(image), x:x+image.shape[1]] = image
        r = masks[t,:,:,1:2] / 255.
        output.append(np.rint((1-r)*source+r*bg).astype(np.uint8))
    return np.stack(output)


def compare(frames, model, masks):
    modes = ('base','fast','fine')
    videos = {k:render(frames,model,masks,k) for k in modes}
    errors = {k:[] for k in modes}
    valid = masks[:,:,:,1] == 0
    valid[:, :, :106] = False
    valid[:, :, 726:] = False
    keys = [features(f,v) for f,v in zip(frames, valid)]
    for t in range(1,len(frames)):
        h = align(keys[t-1], keys[t], (832,468))
        if h is None:
            continue
        def warp(a):
            return cv.warpPerspective(a,h,(832,468))
        shared = (masks[t,:,:,1] > 240) & (warp(masks[t-1,:,:,1]) > 240)
        shared[:, :106] = shared[:, 726:] = False
        if shared.sum() < 1000:
            continue
        for k,v in videos.items():
            errors[k].append(float(cv.absdiff(warp(v[t-1]),v[t])[shared].mean()))
    return {'pairs':len(errors['base']), 'warped_mae':{k:round(float(np.mean(v)),3) for k,v in errors.items()}}


def run():
    cv.setNumThreads(2)
    cv.setRNGSeed(42)
    sample = load('station')
    sample['compareCrop'] = [91,202,640,120]
    frames = np.stack([decode(x) for x in sample['frames']])
    metrics = {}
    for k,m in sample['models'].items():
        masks = np.stack([decode(x) for x in m['masks']])
        m['repairs'] = encode_modes(frames, masks[:,:,:,2])
        metrics[k] = compare(frames,m,masks)
        metrics[k]['seconds'] = {name:q['seconds'] for name,q in m['repairs'].items()}
        metrics[k]['fallbacks'] = {name:q['patches'].count(None) for name,q in m['repairs'].items()}
        print(k, metrics[k], flush=True)
    (HERE/'modes.json').write_text(json.dumps(metrics,indent=2)+'\n')
    write_page(sample)


def write_page(sample):
    ui = (ROOT/'ui.html').read_text().replace('__TOKEN__','').replace('海岸列车','神州站高铁')
    original = (HERE/'preview.html').read_text()
    start = '<p><strong>示例来源'
    ui = ui[:ui.index(start)] + original[original.index(start):original.index('</p>',original.index(start))] + ui[ui.index('</p>',ui.index(start)):]
    ui = ui.replace('播放预计算的真实模型输出 · 点击画面暂停，左右键逐帧查看 · 导出无声视频','视频 © Anna Frodesiak · CC BY-SA 3.0 · 改编说明见帮助 · 左右键逐帧查看')
    (HERE/'modes.html').write_text(ui.replace('/*SAMPLE*/null',json.dumps(sample,separators=(',',':'))))


if __name__ == '__main__':
    run()
