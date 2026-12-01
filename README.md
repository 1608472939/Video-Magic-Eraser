# Video Magic Eraser

《智能计算系统》课程项目，研究视频目标及关联阴影的联合移除。

第一阶段从用户点击开始，用 SAM 2.1 Tiny 传播目标掩码，以 OpenCV 先打通修复与 MP4 导出，再接入 ProPainter。

- 成员 A 负责分割与关联阴影，入口目录为 src/segmentation 和 src/shadow_detection。
- 成员 B 负责修复与时序，入口目录为 src/inpainting、src/optical_flow 和 src/temporal_consistency。
- 视频预处理、管线、接口与 Demo 联合完成。
- 环境盘点见 [第一阶段环境记录](docs/progress/phase1-environment.md)。

## 成员 A 与成员 B 联调

联调从 A 的编号 JPEG、人物二值掩码和阴影二值掩码开始。三个目录帧号均从 `00000` 连续编号，掩码为同尺寸单通道 PNG，0 保留、255 修复。左向长影样片可解压 [联调包](tests/fixtures/left-shadow-integration.zip)。商铺样片使用人工核对后冻结的 65 帧基线，详见 [阴影实验记录](docs/progress/shadow-trials.md)。

在项目根目录使用含 NumPy 和 OpenCV 的 Python 环境。第一条命令复用成员 B 的 Telea、Farnebäck 和融合实现。第二条命令还需要 CUDA PyTorch、ProPainter 推理依赖、上游仓库和该仓库 `weights/` 下的官方推理权重。

```bash
input=outputs/ab-fixture
python -m zipfile -e tests/fixtures/left-shadow-integration.zip "$input"
python -m scripts.integrate_repair "$input/frames" "$input/person_masks" \
  "$input/shadow_masks" outputs/ab-run/left --fps 12 --temporal
python -m scripts.integrate_propainter "$input/frames" outputs/ab-run/left/masks \
  third_party/ProPainter outputs/ab-run/left/propainter --fps 12
```

`person.mp4` 使用人物掩码，`joint.mp4` 使用人物与阴影的并集。命令中的 `--temporal` 另外输出固定权重和置信度自适应两种联合掩码及相应 OpenCV 视频。当前时序输入把 A 的二值阴影映射到 0/1。对阴影为空的帧检查了重置，联合结果回到人物掩码。

ProPainter 联调沿用 B 的 [性能入口](scripts/benchmark_propainter.py) 和上游提交 `326782529a63d997cab80ab21439b92ed422b3d3`。配置为 FP16、分段 24、掩码膨胀 0。输入边缘补齐至 8 的倍数，来自模型的 PNG 修复帧裁回原尺寸，然后仅合成掩码内像素并重新编码。此方式保持人物组和联合组的输入尺寸及掩码范围一致。

### 首轮实测

| 样片 | 输出规格 | 阴影新增覆盖帧数 | ProPainter 人物组 / 联合组耗时 | 峰值已分配显存 |
| --- | --- | ---: | ---: | ---: |
| 左向长影 | 112 帧，180 × 320，12 FPS | 104 | 48.94 / 42.27 秒 | 0.96 GiB |
| 商铺街道 | 65 帧，320 × 180，12 FPS | 26 | 26.87 / 26.60 秒 | 0.82 GiB |

每组运行一次。ProPainter 计时含模型加载、推理及上游输出写入。两段样片的 OpenCV 四组与 ProPainter 两组均做了全量解码检查，三栏视频按原片、仅人物、人物与阴影并集排列。实测产物位于 `outputs/ab-integration/{left,shop}`，其中 `comparison.mp4` 为 OpenCV 对照，`propainter-gpu/comparison.mp4` 为 ProPainter 对照，日志与统计保存在同目录。

定性抽查中，左向长影的联合组减少了脚边暗影，商铺第 10 帧的掩码内仍可见背包色残影，平台轮廓也有局部模糊。时序融合方面，和原二值阴影相比，左向长影固定权重增加/移除 730/1161 个像素，自适应增加/移除 69/103 个。商铺固定权重为 973/1012，自适应为 366/392。这些数字说明掩码改动幅度，质量仍需通过同步成片和参考数据核对。
