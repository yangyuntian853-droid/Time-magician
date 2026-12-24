"""Run from project root with .venv/bin/python tests/shenzhou/run.py."""
import base64
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from engine import track
from pack import package

def run():
    video = cv2.VideoCapture(str(HERE / 'train.mp4'))
    assert video.isOpened() and video.get(cv2.CAP_PROP_FPS) == 12
    sample = dict(fps=12, frames=[], models={}, seed=36, box=[330,213,730,322],
                  points=[[638,253],[526,272],[584,330],[406,219]], labels=[1,1,0,0])
    frames = []
    with tempfile.TemporaryDirectory() as folder:
        for i in range(48):
            ok, frame = video.read()
            assert ok and frame.shape == (468,832,3)
            jpg = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,91])[1]
            (Path(folder) / f'{i:05d}.jpg').write_bytes(jpg.tobytes())
            sample['frames'].append(base64.b64encode(jpg).decode())
            frames.append(cv2.imdecode(jpg,cv2.IMREAD_COLOR))
        video.release()
        for key in ('edge','sam'):
            masks, seconds = track(folder,key,sample['seed'],sample['box'],sample['points'],sample['labels'])
            sample['models'][key] = result = package(np.stack(frames),masks,seconds)
            print(key,seconds,result['found'],result['missing'],np.count_nonzero(masks,axis=(1,2)),flush=True)
    ui = (ROOT / 'ui.html').read_text().replace('__TOKEN__','').replace('海岸列车','神州站高铁')
    ui = ui.replace('上一版原创动画导出的 MP4，截取 4 秒。两套模型使用第 25 帧的同一个框和三个前景点，各自向前、向后追踪。模型只读取视频帧，没有访问动画图层。',
                    '<a style="color:#77e8c3" href="https://commons.wikimedia.org/wiki/File:China_Railway_High-speed_train_passing_through_station.webm">Anna Frodesiak · 神州站高铁过站</a>，前 4 秒，裁时、缩放、静音、分割及变速。视频及其改编素材按 <a style="color:#77e8c3" href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a> 分享。两模型均用第 37 帧的同一个框、两个前景点与两个排除点。')
    ui = ui.replace('双击项目文件夹内的「启动双模型.command」','在项目目录执行 zsh 启动双模型.command')
    ui = ui.replace('播放预计算的真实模型输出 · 点击画面暂停，左右键逐帧查看 · 导出无声视频','视频 © Anna Frodesiak · CC BY-SA 3.0 · 改编说明见帮助 · 左右键逐帧查看')
    ui = ui.replace('/*SAMPLE*/null',json.dumps(sample,separators=(',',':')))
    (HERE / 'preview.html').write_text(ui)

if __name__ == '__main__':
    run()
