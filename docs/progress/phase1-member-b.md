# 成员 B 第一阶段修复验证

## OpenCV 联调结果

在仓库根目录执行 `python -m scripts.opencv_fixture`。脚本读取仓库的左向长影联调包，按五位编号读取原帧、SAM 2.1 Tiny 人物掩码和阴影掩码。两组均使用 Telea 和 3 像素半径，联合组逐帧取两个掩码的并集。

| 输入掩码 | 帧数 | 空掩码帧 | 适配器累计耗时 | 输出 |
| --- | ---: | ---: | ---: | --- |
| 人物 | 112 | 71 | 48.21 ms | `artifacts/left-shadow/person.mp4` |
| 人物与阴影并集 | 112 | 8 | 92.49 ms | `artifacts/left-shadow/person-shadow.mp4` |

计时为单次运行的逐帧 CPU 适配器调用之和，不含解码、编码和外部验证。编码前逐帧检查保留区的像素一致性，空掩码对应整帧一致。FFprobe 实际解码确认两组均为 180×320、12 FPS、112 帧。

## ProPainter 验证状态

对照上游提交 `326782529a63d997cab80ab21439b92ed422b3d3`。输入相邻帧经过 RAFT 估计双向光流，循环流补全网络补齐掩码区域内的光流。模型先双向传播可见像素，再传播对齐后的特征，最后由时序 Transformer 使用邻帧和参考帧补充剩余区域。

官方对象移除示例使用 `inputs/object_removal/bmx-trees` 与 `inputs/object_removal/bmx-trees_mask`。权重来自上游 v0.1.0，包括 RAFT、循环流补全网络和 ProPainter，实际校验值需在下载后记录。

当前机器的 NVIDIA 驱动识别 RTX 4060 Laptop，系统 Python 的 PyTorch 为 CPU 构建，CUDA 张量测试失败。隔离环境中 pip 访问 PyTorch 包索引时出现 TLS EOF。随后使用官方直链下载 Windows CUDA wheel，120 秒后超时，已收到 408,720,917 / 3,273,064,440 字节，尚未安装。官方示例、同片人工掩码对照和 ProPainter 峰值显存尚无实测记录。仓库联调包提供模型生成的掩码，当前工作区未找到同片人工掩码。

## 后续复现结果

续传安装包后，隔离环境的 CUDA 张量运算通过。官方 BMX 样例成功导出 80 帧。另对仓库实拍第 0 至 11 帧逐帧绘制人物矩形遮罩，坐标保存在 `scripts/manual_mask_fixture.py`。该遮罩用于粗粒度移除对照。先运行 `python -m scripts.temporal_fixture --binary-proxy` 准备原帧，再运行 `python -m scripts.manual_mask_fixture` 导出 OpenCV 视频和配对的帧、掩码。使用 CUDA 环境的 ProPainter 对同一输入以 FP16、分段 24 运行，实测 5.595 秒，峰值已分配 628322816 字节。两个视频均验证为 12 帧、12 FPS。产物和日志位于 `artifacts/manual-mask`。
