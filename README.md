# 时间魔术师 · Time Magician

让画面里的列车停下、倒退或变速，海浪和云层继续向前。用同一组点或框，对比 EdgeTAM 和 SAM 2.1 Tiny 的视频分割结果，再单独调整目标的时间。

[分割实测视频](demo.mp4) · [海岸列车原片](source.mp4) · [操作说明与模型来源](使用说明.md)

## 神州站实拍 · 背景修复与前景保护

[打开交互实测](tests/shenzhou/advanced.html) · [对比视频](tests/shenzhou/advanced.mp4) · [实测数据](tests/shenzhou/advanced.json)

交互页默认停在第 37 帧。切换「残影与保护」「相对深度」查看图层，切回「背景修复」比较精细模式与 ProPainter。自动补选和 PatchMatch 随主程序提供，深度估计及 ProPainter 需另装可选模型，见[使用说明](使用说明.md)。ProPainter 仅限非商业使用。

## 直接体验

在 GitHub 选择 **Code → Download ZIP**，解压后用浏览器打开 **index.html**。示例内置两个模型在 48 帧上的推理结果，无需安装或联网。选择「蒙版对比」查看轮廓，切到「变速成片」体验定格、倒放或变速。

## 导入自己的视频

推荐 Python 3.12。macOS 用户在项目目录打开终端，运行 `zsh 启动双模型.command`。首次运行会创建虚拟环境、安装依赖，并下载和校验两个模型权重（合计约 212 MB）。已校验的权重可以重复使用。

也可以手动运行以下命令。Windows 下把激活命令换成 `.venv\Scripts\activate.bat`（命令提示符）。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
python server.py
```

浏览器会打开本机页面。导入固定机位视频，在「原片」中选一帧，拖框圈住目标，再分别运行两个模型。按 Ctrl+C 关闭服务。若模型下载失败，可按[说明](使用说明.md)中的官方链接下载到项目下的 `models/` 目录，再运行下载脚本校验。

## 实验范围

- 本地 CPU 推理，单个目标，截取前 4 秒，每秒 12 帧，最长边 832 像素。导出为无声视频。
- `engine.py` 从提示帧双向追踪，`pack.py` 用未被遮挡的帧重建背景，`ui.html` 在浏览器里按两条时间线合成。
- 目标长时间静止、遮挡或镜头运动时可能出现重影。建议先用随附的原片试验。
- `sam2/` 采用 Meta 的 [EdgeTAM 源码](https://github.com/facebookresearch/EdgeTAM/tree/7711e012a30a2402c4eaab637bdb00a521302c91/sam2)，改动和模型校验值见操作说明，许可见 [LICENSE-Meta](LICENSE-Meta)。
