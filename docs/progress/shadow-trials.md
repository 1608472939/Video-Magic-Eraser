# 关联阴影候选对照

## 阶段总结

研究目标是用户只点一次人物，系统自动找到该人物的投影，并在人物出画后继续追踪仍可见的投影。SAM 2.1 Tiny 提供人物分割和阴影种子的传播能力。自行实现的部分包括脚部接触带、局部亮度与主方向扩展，以及用于复杂平台场景的变暗证据校验、重检测和单帧补偿。

| 样片 | 实验角色 | 已观察到的结果 |
| --- | --- | --- |
| sample.mp4，24 帧 | 人物分割复现 | 单次点击传播全段人物掩码，首、中、末帧抽查跟住目标 |
| sample_shadow.mp4，24 帧 | 多人和推车开发样片 | 从宽几何种子改为脚部接触带，首帧两个参考点仍覆盖，第 0、12、23 帧与受保护前景的重叠由 701、760、853 降至 4、0、0 像素 |
| sample_shadow_generalization.mp4，112 帧 | 左向长影，参与后续规则设计 | 单侧扩展改善早期标注帧的 IoU。人物掩码消失后仍覆盖第 48 和 100 帧标注，且第 104 帧起持续为空，与人工确认一致 |
| sample_shadow_direction_test.mp4，112 帧 | 左右方向复测 | 自动选右，目视保留长影并减少左侧暗区。场景疑似前一片镜像，缺少独立轮廓和消失时刻标注 |
| sample_shadow_cross_scene.mp4，65 帧 | 延迟落影与多表面误追踪诊断 | 近平台分支在第 19 帧起保持为空。黄色墙面经复核约第 20 帧才出现投影，早期墙面候选计为误检，现有墙面分支未覆盖重新确认的出现时段 |

### 左向长影消融

三组共享同一次人物点击和 SAM 2.1 配置，仅改变自动阴影种子。IoU 使用四帧人工圈线转换出的近似参考区域。

| 帧 | 脚部接触带 | 双侧连通扩展 | 主方向单侧扩展 |
| --- | ---: | ---: | ---: |
| 0 | 0.028 | 0.286 | 0.424 |
| 24 | 0.046 | 0.615 | 0.627 |
| 48 | 0.531 | 0.529 | 0.554 |
| 100 | 0.358 | 0.349 | 0.349 |

第 0 帧，双侧和单侧均覆盖参考区域的约 96%。单侧将参考区外像素从 405 减至 217。第 24 帧单侧少覆盖 3 个参考像素，同时少选 24 个参考区外像素。前景重叠、参考点命中、近似轮廓 IoU 和停止帧是不同证据，不能合并解释为总体准确率。

### 当前结论与验收缺口

- 单次点人、自动阴影种子及独立传播已在接地投影样片上实际运行。脚部几何易把相连的固定暗边当成阴影，单侧扩展依赖明显的水平主方向。
- 复杂平台分支的逐帧校验和停止结果以人工确认的第 12 帧种子为前提。首帧无阴影时保持空输出有部分证据，约第 10 帧首次出现时的自动初始化仍未通过。第 18 帧补回 19 个候选像素，缺轮廓真值，停止偏差为 0 仅针对该样片及该设置。
- 目前保留单侧扩展作为接地长影的候选方案，保留双参考和单帧补偿作为复杂场景的传播对照。现有输出包括掩码、预览、CSV 和复现脚本。跟成员 B 对接时，应连同起始帧、标注性质和已知误选一起交接。背景修复效果需另行验证。

## 算法与代码改动索引

### 两条实验链路

**接地投影自动链路。** 编号 JPEG 与首帧人物点击 → SAM 2.1 人物掩码 → 脚部接触带种子 → 可选双侧或单侧扩展 → SAM 2.1 独立传播阴影。人物点击使用处理后帧的像素坐标。两套掩码以帧名对齐，导出为同尺寸 PNG，0 为背景、255 为前景。

**远处平台诊断链路。** 人物掩码与视频帧 → 局部背景对齐得到逐帧变暗候选 → 人工确认第 12 帧种子 → SAM 2.1 向后传播 → 用逐帧变暗候选校验，按需启用重检测、双参考与单帧补偿。这条链路用于分开诊断候选生成和追踪停止，当前仍依赖人工确认种子。

| 文件 | 改动与职责 | 输入和输出 |
| --- | --- | --- |
| [sam2_smoke.py](../../scripts/sam2_smoke.py) | 将实验入口从首帧正点扩展到二值种子与指定提示帧。点与掩码互斥，提示前帧导出为空 | 帧目录、Tiny 权重、`--point X Y` 或 `--mask PNG`，可选 `--prompt-frame` → 掩码、预览及运行统计 |
| [geometry_trial.py](../../src/shadow_detection/geometry_trial.py) | 用人物下缘估计脚部，以脚部距离和局部亮度差筛选暗区。也是接触带的底层候选生成器 | 帧与人物掩码 → 逐帧候选及统计 |
| [chroma_trial.py](../../src/shadow_detection/chroma_trial.py) 和 [temporal_trial.py](../../src/shadow_detection/temporal_trial.py) | 分别验证局部色度一致性及跨帧背景亮度参考，保留为独立基线 | 帧与人物掩码 → 候选、参数和预览 |
| [protected_trial.py](../../src/shadow_detection/protected_trial.py) | 额外使用乘车者和推车掩码排除前景，并用边缘接触和可见高度检测人物裁切。属于人工辅助对照 | 几何候选、人物及保护掩码 → 保护前后对照和裁切统计 |
| [contact_seed.py](../../src/shadow_detection/contact_seed.py) | 从几何候选中只保留双脚附近的区域，减少衣服和推车进种子 | 首帧、首帧人物掩码 → 单张接触带种子 |
| [extend_contact_seed.py](../../src/shadow_detection/extend_contact_seed.py) | 沿四邻接暗像素扩展。默认双侧，`--dominant-side` 比较种子两侧的扩展像素数，保留优势侧及原种子 | 首帧、人物掩码、接触带种子 → 扩展种子 |
| [delayed_trial.py](../../src/shadow_detection/delayed_trial.py) | 背景对齐后找新出现的暗区。`--near-edge` 缩小人物排除边距并降低亮度门槛，`--local-reference` 用前四帧和局部分块对齐 | 帧目录和人物掩码 → 编号候选掩码、部分预览与像素统计 |
| [gated_platform_trial.py](../../src/shadow_detection/gated_platform_trial.py) | 用当前变暗证据校验 SAM。按顺序可加入 `--person-masks` 短时重检测、`--support-masks` 双参考和 `--one-frame-bridge` 单帧补偿 | 帧目录、SAM 阴影掩码、局部候选、开始帧及可选辅助掩码 → 逐帧输出、对比图、CSV |
| [compare_shadow_trials.py](../../scripts/compare_shadow_trials.py) | 三种早期基线的对照工具，核查掩码编号、尺寸、二值性与人物重叠 | 帧目录、三组候选目录、人物掩码 → 对照图和控制台统计 |

### 改动顺序与原因

1. **宽范围候选 → 接触带种子。** 宽几何候选覆盖更多暗区，也会把推车和衣物交给 SAM。收紧到脚部附近后，接触带成为自动链路的初始化基础。
2. **接触带 → 双侧连通扩展 → 单侧扩展。** 双侧补到长影，也扩大了另一侧误选。单侧根据候选本身选方向，长影结果通过相同人物输入和传播配置比较。
3. **首帧就传播 → 延迟候选与指定帧启动。** 平台视频首帧无可见投影，且后续投影与脚部不相连。局部参考在第 11、12 帧出现近标注区的候选，但第 10 帧仍漏检。指定第 12 帧用于独立验证传播过程。
4. **直接传播 → 亮度校验 → 有约束的重检测。** 亮度校验抑制平台表面锁定。仅靠人物位移与两帧重合会误重启，加入双参考后第 23 帧保持为空。
5. **严格清空 → 单帧补偿。** 首次失去证据时，只输出当前 SAM 区域与上一可信掩码的交集。补偿帧不会更新追踪位置，也不会把无证据计数清零。

### 复现与交接约定

SAM 推理沿用现有 GPU 环境。规则与对照脚本主要依赖 Pillow 和 NumPy。复现时应保留人物点击、处理后尺寸和帧率、提示起始帧、输出目录及开关。提示前的空掩码由设置产生，评估自动拒检时应使用候选检测输出。交给 B 的阴影掩码要注明来源和是否经过人工确认，避免将诊断输出当作全自动结果。实验脚本保持可分别运行，统一应用入口仍待集成。

## 商铺街道跨场景复测

### 黄色墙面标注更正

用户重新确认黄色高墙上的目标投影约在第 20 帧才出现，此前没有该处投影。第 9 帧的较低远处投影后来通过橙色诊断候选单独确认，归入另一个分支。把第 9–14 帧的远处低位选区归为黄色高墙，以及据此延续到第 15、16 帧，属于错误归属。历史近平台分支从第 19 帧起为空，后来另行检验平台是否再次出现投影。

对第 18–24 帧另做局部放大对照。第 20 帧在旧墙面标记的屏幕坐标邻域内，一像素细化的早期背景候选为 0 像素，最近三帧背景中至少两帧支持的变暗候选为 11 像素。对照中仍存在墙沿和纹理边界的杂点，旧坐标邻域不视为第 20 帧真值。结果位于 `outputs/shadow-cross-scene/wall-onset-recheck/candidate-review.png`。第 20 帧附近需要新的位置标记，才能区分实际投影与边缘配准误差。

收到第 20 帧红色点标后，核对实际位置约为 (138, 68)。当帧人物框纵向为 40–154，旧候选搜索从 y=80.25 起，排除了此位置。诊断以第 16–19 帧为参照做局部精细对齐，暂时移除人物相对高度下限，并在至少两张参考图中满足绝对和相对亮度差时投票。第 20 帧候选与红色点标相交 17 像素，但周边纹理也有显著响应。此实验使用已知的无影参考时段，只用于检查位置和亮度，不能作为自动起始检测的成绩。更新后的放大图在 `outputs/shadow-cross-scene/wall-onset-recheck/marked-location-review.png`。

#### 高处墙面自动分支与视频预览

高处试验使用 `--recent-local` 对齐最近四帧，将搜索上界设为人物框高度的 10%，再在 10%–35% 的高度带挑选连续两帧重叠的分量。人工红点不参与选择，参考帧随时间滚动。保留开运算时，第 21 帧确认 30 像素种子；去掉开运算时，在第 9 帧误选了另一处较细的背景边缘。后续保留开运算。

以第 21 帧种子运行 SAM，按局部变暗证据校验传播。默认回填两帧会在第 19 帧额外输出 9 像素；高处支路改用 `--backfill-frames 1`，只回填到两帧确认中的首帧。65 张二值掩码对比确认只改变第 19 帧。第 20 帧输出 30 像素，其中 15 个与红色点标重合。第 20–29 帧有候选，其余高处墙面掩码为空；停止时刻和完整轮廓仍待人工核对。近平台掩码保持原样，两个分支逐帧无重叠。该高度带仍是此样片的配置，并未自动发现所有可能落影面。

在项目根目录激活已有 SAM 环境。以下沿用人物掩码，生成候选、传播结果和人工核对预览。

```bash
frames=datasets/processed/shadow-cross-scene/frames
base=outputs/shadow-cross-scene
people=$base/person/masks
wall=$base/upper-opened-seed
python src/shadow_detection/delayed_trial.py "$frames" "$people" "$base/delayed-upper-opened" \
  --near-edge --recent-local --fine-align --min-relative-row 0.10
python src/shadow_detection/delayed_trial.py "$frames" "$people" "$base/delayed-upper-raw" \
  --near-edge --recent-local --fine-align --min-relative-row 0.10 --preserve-thin
python src/shadow_detection/select_delayed_seed.py "$base/delayed-upper-opened" "$people" "$wall" \
  --height-range 0.10 0.35
start=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt_frame"])' "$wall/selection.json")
python scripts/sam2_smoke.py "$frames" weights/sam2.1_hiera_tiny.pt "$wall/sam" \
  --mask "$wall/seed.png" --prompt-frame "$start"
python src/shadow_detection/gated_platform_trial.py "$frames" "$wall/sam/masks" \
  "$base/delayed-upper-opened" "$wall/gated-confirmed-pair" --start "$start" \
  --backfill-evidence "$base/delayed-upper-raw" --backfill-frames 1
python scripts/export_mask_preview.py "$frames" "$base/review-preview/high-wall-review.mp4" \
  --fps 12 --layer Platform "$base/platform-auto-backfill/masks" lime \
  --layer Upper-wall "$wall/gated-confirmed-pair/masks" magenta
```

MP4 左侧是原画面，右侧以半透明颜色叠加候选，绿色为近平台、紫色为高处墙面。导出脚本逐帧直接送入 FFmpeg。成片经全量解码验证，共 65 帧、12 FPS、约 5.42 秒、189482 字节。确认后可只删除 MP4，需要时用原掩码重新生成。

#### 前段远处与后段近处漏标核对

用户在视频预览中指出前段远处和后段近处都有漏标。紫色高处黄色墙面分支的当前输出只在第 20–29 帧，绿色平台分支只在第 10–18 帧。先保留它们的既有时间范围，同时独立展示两个待确认区域。橙色为早期远处旧候选，第 9–14 帧有输出，需确认是否对应黄色高墙之外的另一表面。青色为后段近处的诊断候选，从早期局部和近期局部变暗的近邻交集中筛选人物高度 45%–85% 内连续出现的分量，在第 23–35 帧和第 56–61 帧非空。第 23、26、32 帧可见靠近人物的浅色台面有候选，其他背景边缘也有响应。待用户提供归属确认或位置后，再决定是否启用第二次初始化。诊断候选不进入联调掩码。

诊断预览和分镜分别位于 `outputs/shadow-cross-scene/gap-review/gap-review.mp4` 和 `gap-contact-sheet.jpg`。视频仍为原画面与候选并排，两种新增颜色仅用于核对。

#### 确认分支合并与近平台首次重检

用户确认诊断视频所展示的前段较低远处位置和后段近平台位置正确。保留两次由不同搜索条件得到的远处输出，各自为第 9–14 帧的较低远处区域和第 20–29 帧的黄色高墙区域。两段独立存在，不使用此前在第 15、16 帧得到的弱证据延续。

新增 [recover_shadow_episode.py](../../src/shadow_detection/recover_shadow_episode.py)，用早期局部变暗掩码与扩张 2 像素的近期局部掩码的交集生成候选。再保留合适相对高度、面积足够且与上帧候选近邻相交的区域。原平台输出结束后，脚本只接纳第一段连续得到证据支持的候选。该策略保持第 10–18 帧原结果、第 19–22 帧为空、第 23–35 帧重新输出。第 56–61 帧仍有诊断响应，但未在这轮预览确认，未并入。此对照只确认了代表性位置，尚无逐帧边界或准确消失帧标注。

```bash
base=outputs/shadow-cross-scene
frames=datasets/processed/shadow-cross-scene/frames
python src/shadow_detection/recover_shadow_episode.py "$base/delayed-local" \
  "$base/delayed-upper-opened" "$base/person/masks" "$base/platform-auto-backfill/masks" \
  "$base/platform-first-return"
python scripts/export_mask_preview.py "$frames" "$base/review-preview/confirmed-branches.mp4" --fps 12 \
  --layer Platform "$base/platform-first-return/masks" lime \
  --layer Early-far "$base/wall-height/gated/masks" magenta \
  --layer Upper-wall "$base/upper-opened-seed/gated-confirmed-pair/masks" magenta
```

对平台、较低远处、高墙三组同名掩码取逐像素最大值，得到 `confirmed-branches/masks` 内的联合阴影掩码及 `confirmed-branches/stats.csv`。65 帧均检查为 320 × 180 的 0/255 掩码。第 19 帧为空，第 20–22 帧只有高墙分支，直到第 23 帧近平台确有重复候选才恢复。视频保存在本地，确认后可按需清理并用掩码重建。

#### 剔除远处地面误选与重叠轮廓核对

用户在预览中发现靠近 3 秒的远处地面误标，以及重叠阴影中人物轮廓不准。第 29、30 帧（约 2.42、2.50 秒）实查有一块远离此前平台候选的路沿暗区，分别 27 和 66 像素。原规则使用上一帧的全部候选来判持续性，未接纳为输出的暗区也可能让新区域通过。

新增 `--follow-radius 12`，近平台重检启动后只接纳上一帧已接受区域的 12 像素邻域。此样片的空间约束仅改动第 29、30 帧，恰好剔除上述两片，共 93 像素。再用 `--split-confidence` 把后段候选按同像素亮度证据分开：早期和近期参考都支持同一像素时保留为核心，只有临近像素支持时存入不确定掩码。空间限制和核心筛选是两项独立改动。正常支路与前段近平台输出沿用原结果。

| 帧 | 空间约束后的候选 | 同像素支持的核心 | 待确认像素 |
| --- | ---: | ---: | ---: |
| 26 | 68 | 34 | 34 |
| 29 | 116 | 75 | 41 |
| 30 | 115 | 82 | 33 |
| 32 | 112 | 66 | 46 |

核心掩码会更保守，可能遗漏真实投影边缘。同时变暗只能提供像素证据，无法直接确定重叠区域内阴影属于谁。暂无轮廓标注，不能用面积下降推断轮廓准确率提升。65 帧核心与待确认区逐像素互斥，二者并集均在原候选内。预览中绿色为平台核心，橙色为待确认边界，紫色为原远处投影。

```bash
base=outputs/shadow-cross-scene
frames=datasets/processed/shadow-cross-scene/frames
review=$base/platform-contour-review
python src/shadow_detection/recover_shadow_episode.py "$base/delayed-local" \
  "$base/delayed-upper-opened" "$base/person/masks" "$base/platform-auto-backfill/masks" "$review" \
  --follow-radius 12 --split-confidence
python scripts/export_mask_preview.py "$frames" "$base/review-preview/contour-confidence.mp4" --fps 12 \
  --layer Platform-core "$review/masks" lime --layer Uncertain "$review/uncertain" orange \
  --layer Early-far "$base/wall-height/gated/masks" magenta \
  --layer Upper-wall "$base/upper-opened-seed/gated-confirmed-pair/masks" magenta
```

对比分镜在 `platform-contour-review/comparison.jpg`，逐帧数据在同目录的 `stats.csv`。预览 MP4 约 187 KiB，全部 65 帧通过解码。

#### 第 27 帧重叠区标注与带帧号预览

用户在 `00027_标注.png` 中用红色标记确定属于目标的投影，用黄色标记归属或边界模糊的区域。对照原帧按颜色提取后，红色有 83 像素，黄色有 185 像素。黄色按不确定区记录，不计为误检。

| 第 27 帧候选 | 命中红色确定区 | 命中黄色模糊区 |
| --- | ---: | ---: |
| 空间连续性约束后的平台候选 | 5 | 10 |
| 同像素支持的核心 | 4 | 2 |
| 邻近支持的不确定区域 | 1 | 8 |
| 早期背景的局部亮度候选 | 54 | 47 |
| 近期背景的局部亮度候选 | 11 | 3 |

确定区与人物掩码没有交叠。近期比较的支持范围小于早期比较，直接要求双参考同像素支持导致确定区大量漏选。一次离线诊断将早期背景候选限制在第 26、27、28 帧核心区域各自的 4 像素膨胀交集中，仅作补边对照。该试验命中 17 个红像素和 5 个黄像素，尚未切换成正式掩码。局部对照保存在 `platform-contour-review/frame-27-annotation-review.png`。

[预览导出脚本](../../scripts/export_mask_preview.py) 更新为在左右两边显示醒目的五位源帧号，左边同时显示播放时刻。保持当前掩码重新导出 65 帧、12 FPS 的 `review-preview/contour-numbered.mp4`。已做全量解码，并抽出第 27 帧确认两侧均显示 FRAME 00027，左侧为 2.25 秒。

#### 平台上身和腿部投影的补全

用户指出二十余帧至三十余帧的平台上身投影未覆盖，腿部也只覆盖一部分，前段腿部同样偏小。对照显示早期背景在中段已经支持较多像素，但会误选平台边缘。近期参考同像素筛选过严。采用离线参考，在目标帧之后 4–8 帧寻找可见的同一表面，与当前帧做局部精细对齐，避开人物及不可用参考。在至少两帧支持时接受变暗证据。用对齐参考的 3 × 3 最暗邻居做保守比较，减少错位边缘带来的新增像素。新增区域只能在既有平台核心或不确定区附近，原平台核心保留。

[expand_platform_coverage.py](../../src/shadow_detection/expand_platform_coverage.py) 分别保存最终试验掩码、仅新增部分和统计。对照先用半径 8 的位置范围与 1 像素的早晚证据容差，再用半径 10 和容差 3，最后增加 `--recover-thin`。这个选项仅在原锚点 2 像素内接纳至少两个后续参考支持的细边，仍在人物排除区域之外。临时诊断也尝试让疑似落影区域不参与配准，第 27 帧未改善，未纳入脚本。人工标注用于事后核对像素，未输入扩展。

| 方案 | 第 10 帧标记外接框内输出 | 第 27 帧红色确定区命中（共 83） | 第 27 帧黄色不确定区交叠 |
| --- | ---: | ---: | ---: |
| 原核心 | 9 | 4 | 2 |
| 窄范围 | 14 | 40 | 28 |
| 较宽范围 | 14 | 55 | 52 |
| 较宽范围加细边 | 20 | 60 | 53 |

65 帧均验证为同尺寸二值掩码，新分支没有改变有输出的帧范围，也没有恢复第 29、30 帧远处路面上的旧误选。第 27 帧仍漏掉部分红区，未对黄色或标记之外的区域作真值假设。中段可见选区扩展到了平台上部和腿部附近，但完整上身边界缺少确定区轮廓。当前用扩展版作为待核对的预览，保留原核心与窄范围输出以便比较。此方法使用未来帧，适合离线成片。

```bash
base=outputs/shadow-cross-scene
frames=datasets/processed/shadow-cross-scene/frames
core=$base/platform-contour-review
python src/shadow_detection/expand_platform_coverage.py "$frames" "$base/person/masks" \
  "$base/delayed-local" "$core/masks" "$core/uncertain" "$base/platform-expanded-thin" --recover-thin
python scripts/export_mask_preview.py "$frames" "$base/review-preview/platform-coverage.mp4" --fps 12 \
  --layer Base "$core/masks" lime --layer Added "$base/platform-expanded-thin/added" cyan \
  --layer Early-far "$base/wall-height/gated/masks" magenta \
  --layer Upper-wall "$base/upper-opened-seed/gated-confirmed-pair/masks" magenta
```

窄范围对照用 `--anchor-radius 8 --support-radius 1`，较宽对照沿用默认半径并省略 `--recover-thin`。放大版分镜与核对表在 `coverage-iteration/coverage-comparison.jpg` 和 `coverage-iteration/annotation-check.csv`。带帧号的预览全量解码通过，约 205 KiB。

#### 第 32 帧标注与平台轮廓闭合

用户将第 32 帧可确认的平台投影标红。提取到 526 个红色参考像素，位于 x=180–202、y=84–118。补全版命中 341 个，漏选集中在上身投影左侧及中间断口。比较扩大锚点邻域和闭合断口，保留半径 10 的搜索范围以减少无约束扩张。

`expand_platform_coverage.py --close-gaps` 在现有候选上执行一次闭运算。按候选面积的平方根估计尺度，半径为 `max(1, min(3, floor(sqrt(area)/6)))`，最终新增像素仍限在原平台搜索范围内且排除人物。标注仅用于事后核对，代码未指定第 32 帧或标注坐标。可以在上一段的补全命令中同时指定 `--recover-thin --close-gaps`，输出使用新目录。关闭选项沿用原补全策略。

| 方案 | 第 32 帧红区命中 | 第 32 帧标记外像素 | 第 27 帧红区命中（共 83） |
| --- | ---: | ---: | ---: |
| 原补全版 | 341 | 58 | 60 |
| 半径 10 加断口闭合 | 423 | 81 | 65 |
| 半径 14 加断口闭合（诊断） | 484 | 126 | 65 |

采用半径 10 的方案供核对。第 32 帧红区覆盖率由 64.8% 增至 80.4%，与红色参考区域的 IoU 由 0.584 增至 0.697。第 27 帧黄色不确定区交叠也从 53 增至 70，说明补缝也可能纳入归属待确认的像素。标记之外不能全部判为误选，这组数字不代表整段的总体准确率。65 帧检查均为标准二值输出，原有活动帧范围未变，第 29、30 帧的远路误选未重新出现。

结果保存于 `platform-gap-closure`，其中 `gap-only` 是新版与原补全掩码的差集，`annotated-review.jpg` 对照第 10、27、32 帧，`annotation-check.csv` 保存量化记录。带帧号 MP4 为 `review-preview/platform-gap-check.mp4`，绿色表示上一版、青色表示这轮补缝、紫色表示远处，65 帧全量解码通过。

#### 尾段上身候选保留

用户在近平台投影即将消失时观察到上身区域先丢失。第 35 帧的基础平台候选只剩 y=109–113 一带，候选上边缘的 10% 分位数比前两帧低至少 11 像素，连带限制了扩展搜索的上界。测试了三种继续向上找回证据的方案：只用保守后续亮度证据得到 41 像素，使用早期与后续同像素变暗或保守亮度证据得到 65，允许后续证据近邻时得到 143。选用 65 像素的严格方案供核对。

在补全脚本中增加 `--retain-upper`。仅针对有不确定区的重检分支，如果当前锚点上边缘较前两帧均下落至少 6 像素，则在前两帧锚点的近邻交集内开一个限定区域。新增位置须高于常规搜索带、避开人物，同时有同像素早期与后续亮度支持，或保守的后续亮度证据。每轮记录的仍是原始锚点，新增像素不回传，当前锚点清空时也不恢复。

真实运行沿用 `--recover-thin --close-gaps`，另加 `--retain-upper`。65 帧逐像素对照只改了第 35 帧，新增 65 像素，外接框为 x=190–206、y=87–98（含边界）。前段及第 36 帧后的输出逐像素一致，第 29、30 帧的远处误选未出现。第 35 帧仍无上身轮廓标注，本轮是尾段补回候选的诊断，未替换已冻结的修复联调掩码。

输出在 `platform-upper-tail`，含掩码、`upper-only` 前后差集、逐帧统计和第 33–36 帧放大对比 `comparison.jpg`。带帧号的 MP4 保存为 `review-preview/platform-upper-tail.mp4`。绿色表示原平台输出，青色表示补回候选，远处仍用紫色。

#### 人工核对后的联调基线

用户观看补缝版后反馈商铺样片已基本准确。以提交 `d64e21f` 的实验参数冻结这段样片用于首次修复联调。先合并 `platform-gap-closure/masks` 的近平台结果、`wall-height/gated/masks` 的早期远处结果，以及 `upper-opened-seed/gated-confirmed-pair/masks` 的高墙结果。再取整段人物掩码与合并阴影掩码的并集。

已验证 65 个帧编号和同尺寸 320 × 180、0/255 二值掩码。联合掩码在第 9–18、20–35 帧共 26 帧增加了人物掩码之外的像素。原处理帧为 12 FPS。交接产物在 `outputs/shadow-cross-scene/member-b-baseline`，含 `shadow-masks`、`joint-masks` 和 `manifest.json`。成员 B 可用已有的 `person/masks` 和新联合掩码进行相同修复后端的两组对照。此人工确认针对当前样片的整体观感，仍保留第 27、32 帧轮廓误差记录。

### 远墙与近平台的分支对照

此历史对照按当时的第 9 帧远墙位置和第 10 帧近平台位置分别搜索。把候选高度范围开放为 `--height-range LOW HIGH`，设定远墙分支为 30%–45%，沿用近平台的 45%–85%。百分比是候选中心在人物框内相对顶部的图像高度，用作搜索先验。两个分支复用同一个人物点击与局部亮度对齐，独立确认并传播，最后逐帧取并集。墙面归属以最新更正为准。

| 分支 | 程序确认帧和种子面积 | 离线输出范围 | 首次输出和标记框交叠 |
| --- | --- | --- | --- |
| 远墙 | 第 11 帧，22 像素 | 第 9–14 帧 | 第 9 帧输出 9 像素，均位于标记外接框内 |
| 近平台 | 第 12 帧，100 像素 | 第 10–18 帧 | 第 10 帧输出 11 像素，其中 9 个位于标记外接框内 |

对两组首个输出像素，在前四帧局部对齐后排除无效参考，远墙共有 18 个有效像素与参考帧配对，亮度差中位数为 40.5；近平台有 41 个配对，中位数为 21。亮度用 0–255 灰度值，统计只针对已选像素。黄色墙面的更正表明明显变暗也可能是误检。65 帧两分支掩码没有互相覆盖，第 0–8 帧、第 19–64 帧并集保持空。本实验依赖配置两段搜索高度，尚未实现自动发现表面数量或搜索高度。

复用既有近平台回填结果和背景候选。远墙分支的复现命令如下。

```bash
frames=datasets/processed/shadow-cross-scene/frames
base=outputs/shadow-cross-scene
wall=$base/wall-height-repro
python src/shadow_detection/select_delayed_seed.py "$base/delayed-local" "$base/person/masks" "$wall" \
  --height-range 0.30 0.45
start=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt_frame"])' "$wall/selection.json")
python scripts/sam2_smoke.py "$frames" weights/sam2.1_hiera_tiny.pt "$wall/sam" \
  --mask "$wall/seed.png" --prompt-frame "$start"
python src/shadow_detection/gated_platform_trial.py "$frames" "$wall/sam/masks" "$base/delayed-local" "$wall/gated" \
  --start "$start" --person-masks "$base/person/masks" --support-masks "$base/delayed-near-edge" \
  --one-frame-bridge --backfill-evidence "$base/delayed-thin"
```

实测远墙输出在 `wall-height/gated/masks`，近平台在 `platform-auto-backfill/masks`。对同名二值 PNG 取像素最大值即可得到并集。本次在 `two-surfaces` 中保存并集、逐帧 CSV 和放大对照 `onset-comparison.png`，紫色为远墙，绿色为近平台。

#### 黄色墙面弱证据延续

按当时的判断运行了第 15 帧延续对照。该帧 SAM 掩码为空，原局部变暗候选也未覆盖上一墙面区域。改用一像素对齐细化且保留开运算前的候选，在这块区域内得到少量变暗证据。

新增可选 `--weak-tail-evidence`。SAM 失去掩码且常规亮度校验未留下结果时，最多连续两帧输出弱证据和上一可信掩码的交集。交集至少 5 像素，且不更新可信位置或重置缺失计数。当前样片只在远墙分支启用，近平台分支复用原输出。可将上一段远墙复现的最终命令加上 `--weak-tail-evidence "$base/delayed-fine-thin"`，其中该证据目录由 delayed_trial.py 使用 `--near-edge --local-reference --fine-align --preserve-thin` 得到。

65 帧回归核对显示，远墙只在第 15、16 帧改变，分别增加 8 和 5 个候选像素，第 17 帧起为空。依据最新标注，新增像素是误检，这项延续对照不能作为黄色墙面的改进结果。局部放大对照和两个分支的并集在 `two-surfaces-weak-tail`。

### 自动选择延迟种子

在既有局部变暗候选上使用 [select_delayed_seed.py](../../src/shadow_detection/select_delayed_seed.py)。按四邻域拆分候选，移除人物像素，筛选达到最小面积且中心位于人物高度 45%–85% 的区域。候选需与前一帧区域在 3 像素容差内重叠至少较小区域的 30%，才使用当前帧初始化。该策略面向可见投影落在较高表面的样片，参数使用本段视频已有结果确定。

第 0–10 帧没有通过筛选，第 11 帧出现单个候选，第 12 帧自动确认并输出 100 像素种子。选择过程只读人物掩码和背景变暗候选。事后检查，100 像素覆盖原人工辅助种子的全部 55 像素，另外 45 像素缺少轮廓标注。第 10 帧已有人工标记，算法仍未覆盖该帧，因此自动启动约晚 2 帧。

从自动种子运行 SAM 2.1，并沿用双参考和单帧补偿，完整输出 65 张掩码。第 12–18 帧非空，第 18 帧为 24 像素，第 19–64 帧为空，第 23 帧无误重启。停止时机与人工确认吻合，像素级真值和独立样片验证仍待补充。SAM 阴影推理含加载与导出用时 16.48 秒，PyTorch 峰值已分配显存 1446.3 MiB。

在项目根目录用现有 SAM 环境复现。下列命令复用已生成的人物掩码和两种背景候选。

```bash
frames=datasets/processed/shadow-cross-scene/frames
base=outputs/shadow-cross-scene
out=$base/platform-auto-repro
python src/shadow_detection/select_delayed_seed.py "$base/delayed-local" "$base/person/masks" "$out"
start=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt_frame"])' "$out/selection.json")
python scripts/sam2_smoke.py "$frames" weights/sam2.1_hiera_tiny.pt "$out/sam" \
  --mask "$out/seed.png" --prompt-frame "$start"
python src/shadow_detection/gated_platform_trial.py "$frames" "$out/sam/masks" "$base/delayed-local" "$out/gated" \
  --start "$start" --person-masks "$base/person/masks" --support-masks "$base/delayed-near-edge" --one-frame-bridge
```

本次产物位于 `outputs/shadow-cross-scene/platform-auto`，含选择日志、SAM 原始结果、最终掩码、逐帧 CSV 和 `manual-vs-auto.jpg`。

### 细投影恢复与离线回填

用第 10 帧人工圈画的外接框作事后诊断。下表只统计候选与框的交叠，框中包含背景，不能作为像素级 IoU 或真实召回率。

| 局部候选设置 | 第 10 帧全图候选像素 | 标记框内像素 | 自动种子确认帧 |
| --- | ---: | ---: | ---: |
| 原局部对齐与开运算 | 111 | 0 | 12 |
| 一像素对齐细化 | 111 | 0 | 12 |
| 保留开运算前的细候选 | 214 | 9 | 12 |
| 对齐细化与保留细候选 | 213 | 9 | 12 |

单独关闭开运算找回了标记框内少量证据，同时增加了全图杂点。折中方案用原候选确认种子，第 12 帧确认后最多向前回看两帧。先在最近可信位置的 3 像素邻域找经开运算的候选，至少 5 像素才能作为下一次回填位置。若证据不足，在同一邻域使用开运算前的候选，满足最小面积才输出并结束回看。向前传播状态、自动确认帧和停用规则沿用原版。实时输出仍在第 12 帧才确认，提前出现在成片中的候选属于离线回填。

| 帧 | 原自动方案 | 加离线回填 |
| --- | ---: | ---: |
| 0–9 | 0 | 0 |
| 10 | 0 | 11，9 个位于标记框内 |
| 11 | 0 | 44 |
| 12–18 | 有输出 | 逐像素一致 |
| 19–64 | 0 | 0 |

本轮复核了 65 张同尺寸二值掩码，只改变第 10、11 帧。第 23 帧维持拒绝误重启。放大预览中第 10 帧候选仍较零碎，第 11 帧还有邻近亮面上的零散选区。这两帧需要针对本次输出做精确轮廓核对，当前结果支持找回部分早期候选。

在上文变量基础上复现下列对照。此处使用原局部参考结果和已有自动种子的 SAM 输出。

```bash
python src/shadow_detection/delayed_trial.py "$frames" "$base/person/masks" "$base/delayed-thin" \
  --near-edge --local-reference --preserve-thin
python src/shadow_detection/gated_platform_trial.py "$frames" "$base/platform-auto/sam/masks" \
  "$base/delayed-local" "$base/platform-auto-backfill" \
  --start 12 --person-masks "$base/person/masks" --support-masks "$base/delayed-near-edge" \
  --one-frame-bridge --backfill-evidence "$base/delayed-thin"
```

`--fine-align` 用于第一组诊断对照，本样片的回填沿用原对齐参数。`platform-auto-backfill` 保存完整掩码、逐帧数据及人工圈画与回填的局部放大对照 `onset-review.png`。

在双参考重检测对照上增加 gated_platform_trial.py 的 --one-frame-bridge。首次证据缺失时，只输出原始 SAM 掩码与上一可信掩码的交集，不更新可信位置。第 12–17 帧输出与双参考版一致，第 18 帧由 0 恢复到 19 像素，第 19–64 帧持续为空，且第 23 帧未重启。与人工确认的停止时刻一致，停止偏差由提前 1 帧变为 0 帧。第 18 帧未标像素级轮廓，无法评估这 19 像素的覆盖率。规则在当前样片上设计和验证，换片仍可能在阴影突然消失时多输出一帧。输出在 outputs/shadow-cross-scene/platform-bridge。

用户确认近平台第 18 帧为最后可见帧。以第 19 帧为首个不可见帧，保守停止版和双参考版均从第 18 帧起持续为空，提前 1 帧（12 FPS 下约 83 毫秒），漏掉最后一帧可见投影。双参考版同时避免了第 23 帧的近平台误重启。这项判断来自人工可见性确认，未评估第 18 帧的像素级覆盖或黄色墙面的时间范围。

双参考重检测对照在 gated_platform_trial.py 增加 --support-masks，指向 delayed-near-edge。重启和重启后的输出要求固定早期背景的局部变暗候选与近期参考候选相距不超过 2 像素。原始追踪第 12–17 帧保持 55、70、55、139、157、119 像素。第 23 帧原重检测在近平台恢复 53 像素，双参考版未恢复。近平台的真实投影在这帧已消失，因此双参考版正确拒绝这次近平台重启。第 32、64 帧双参考版均为 0。输出于 outputs/shadow-cross-scene/platform-reacquire-supported，保存完整 65 帧、统计和预览。

重检测对照在 gated_platform_trial.py 中增加 --person-masks。用人物中心位移预测短时搜索窗，要求相邻两帧局部变暗候选重合至少 12 像素，最多等待 6 个无输出帧。仍从人工确认的第 12 帧种子开始。第 18–22 帧为空，第 23 帧恢复 53 像素。随后候选沿平台扩散，第 32、64 帧达 663、1476 像素，后段出现平台立面和路面误选，因此不能把重新启动当作恢复目标阴影，也未替换保守停止版本。对照图、逐帧掩码和 CSV 保存在 outputs/shadow-cross-scene/platform-reacquire。

逐帧亮度校验见 gated_platform_trial.py。沿用人工确认的第 12 帧种子，后续输出必须有局部变暗候选且靠近最近可信位置。连续三帧无证据即关闭本次追踪，未加入重新初始化。65 帧中仅第 12–17 帧非空。第 32、64 帧原传播分别在平台上选了 392、543 像素，校验后均为空。第 16 帧仍可能扩到相邻块面的亮度变化，且尚无第 18 帧后的逐帧真值，无法确认是否过早停止。掩码、对比图与统计位于 outputs/shadow-cross-scene/platform-gated。

用户确认第 12 帧背包下方的平台候选属于目标。仅作传播诊断，从 delayed-local/00012.png 裁取第 10 帧标记框内的 55 像素作为种子，用 sam2_smoke.py --prompt-frame 12 从第 12 帧向后传播。第 0–11 帧为空由实验设置决定。输出 65 张掩码，耗时 7.65 秒。第 32、64 帧选区扩大并贴着原平台块面，未随人物继续右移。现有证据支持发生表面锁定，需用后续逐帧明暗证据约束传播。输出在 outputs/shadow-cross-scene/platform-track。

局部对齐试验在 delayed_trial.py 增加 --local-reference。用前四帧作为参考，在带边缘缓冲的 48 像素分块内估计平移，配合 --near-edge 对完整 65 帧输出。第 0 帧为空，第 8 帧首次出候选。第 10 帧共有 111 像素，但黄色标记框内为 0。第 11、12 帧在同一图像坐标框内分别有 32、55 像素，预览中出现了背包下方的平台候选，也有脚边和背景误选。该框来自第 10 帧，后两帧无独立标注，交叠不能当作确认检测或计算延迟。未启动阴影传播。结果位于 outputs/shadow-cross-scene/delayed-local。

用户补充确认投影约在第 10 帧出现，并提供 00010_标注.png。黄色标记位于背包下方的平台区域，在 320 × 180 处理帧中的外接框为 x=141–154、y=109–119（含边界）。两版第 10 帧输出在此框内均为 0 像素。该标记只作为大致位置及出现时刻的验证参考，不能作为精确 IoU 真值，也不用于自动初始化。

延迟初始化候选实验使用 delayed_trial.py，逐帧平移对齐最近四帧，排除人物区域，以至少两帧亮度差投票。65 帧默认版第 0–15 帧为空，第 16 帧首次输出 15 像素。--near-edge 变体缩小人物排除边距并降低亮度门槛，第 8 帧已有候选，第 10 帧有 73 像素。两者在第 10 帧标记框内仍均为 0。标记框 154 像素中，人物掩码覆盖 37，默认膨胀后覆盖 120。尚未获得可信传播起点，因此本轮没有启动 SAM 阴影传播。输出分别位于 outputs/shadow-cross-scene/delayed 与 delayed-near-edge。

sample_shadow_cross_scene.mp4 约 5.44 秒，12 FPS 提取 65 帧，320 × 180。使用首帧人物正点 (108, 86)，沿用固定参数。接触种子为 36 像素，双侧为 149，单侧为 139。种子边界外左右分别为 103 和 0 像素，单侧规则选左。目视第 16、32、64 帧，两版均持续选中木平台与道路之间的固定暗边。

经用户核对，第 0 帧没有可见的目标投影。后续投影出现在远处凹凸不平的平台上，人物脚下处于阴凉区域，无法依靠脚边连通暗像素初始化。首帧的 36 像素属于错误初始化。将此片用于检验无阴影时的拒检、后续首次出现时的初始化和跨表面归属。后续可在背景对齐后检查远处平台新出现的时变暗区，利用与人物运动的对应关系建立候选，拿到可靠种子后再传播。精确出现帧和落影范围尚未标注。人物在末帧仍可见。结果和对照图保存在 outputs/shadow-cross-scene。

## 右向投影复测

sample_shadow_direction_test.mp4 以 12 FPS 提取 112 帧，180 × 320。首帧仅给人物正点 (101, 75)，固定参数运行双侧和主方向扩展。接触种子边界外左右候选分别有 109、220 像素，主方向自动选右。双侧与单侧首帧输出分别为 437 和 311 像素；目视右侧长影保留，左侧附带暗区变少。第 24 帧输出 996 和 989 像素，两版均从第 105 帧起持续为空。此片人物、场景与前一片看起来呈镜像关系，作为左右方向复测记录，未使用独立标注计算 IoU 或停止偏差。对比图及 112 帧掩码存于 outputs/shadow-direction。

## 第二段视频固定参数验证

样片 sample_shadow_generalization.mp4，约 9.36 秒，以 12 FPS 提取 112 帧，尺寸 180 × 320。只在首帧点人物 (80, 75)，沿用脚部接触带与 SAM 2.1 掩码传播。自动种子 92 像素。输出于 outputs/shadow-generalization，review.jpg 中蓝色为人物、绿色为候选阴影。

首帧主要覆盖脚边，漏掉向左延伸的长影。第 48 帧抽查时人物掩码已空，地面候选仍持续。中后段有行人、自行车及树影，无法仅凭非空掩码确认归属。第 100 帧仍有 106 个候选像素，第 111 帧为空。未标注目标投影消失帧，停止时机尚无法判定。人物与阴影两次运行分别用时 19.98 秒和 20.25 秒，阴影运行峰值已分配显存 2054.6 MiB。

### 接触带连通扩展

使用 src/shadow_detection/extend_contact_seed.py，在脚部高度附近沿四邻接局部暗像素生长，排除目标人物。输入依次为首帧、首帧人物掩码和接触带种子，输出 extended-seed.png。随后用 scripts/sam2_smoke.py 的 --mask 传播扩展种子。沿用人物点击 (80, 75)，未增加阴影提示。

新视频初始种子从 92 扩至 567 像素。第 0、24 帧输出从 87、122 增至 570、980 像素，目视补到左侧长影的一部分，仍有遗漏和脚外侧可疑暗区。第 48、72、100、111 帧两方案面积分别为 356/357、730/730、106/109、0/0，未改善后段归属和停止时机的可验证性。扩展版耗时 19.88 秒，峰值已分配显存 2054.6 MiB。对比图为 outputs/shadow-generalization/extension-comparison.jpg。

旧样片只复查种子生成，同参数使种子从 95 增至 127 像素，与保护掩码的重叠从 6 增至 8。未重跑旧样片传播。

### 四帧人工轮廓对照

将 00000、00024、00048、00100 的红色轮廓转成近似内部区域。提取红色线条，膨胀一像素封闭细缝，从图像外部洪泛后保留未填的线内像素。描边本身未计入参考区。结果在 outputs/shadow-generalization/annotation-review，包含近似掩码、叠图和 CSV。

| 帧 | 旧版 IoU | 扩展版 IoU | 旧版召回 | 扩展版召回 |
| --- | ---: | ---: | ---: | ---: |
| 00000 | 0.028 | 0.286 | 0.041 | 0.959 |
| 00024 | 0.046 | 0.615 | 0.052 | 0.992 |
| 00048 | 0.531 | 0.529 | 1.000 | 1.000 |
| 00100 | 0.358 | 0.349 | 1.000 | 1.000 |

扩展明显补回早期长影，同时超出参考区。后两帧两版均覆盖人工圈出的可见区域，且均选到轮廓外。第 100 帧仍有标注的可见影子，停止时机需用第 100 至 111 帧的额外标注核实。这是四帧抽查，轮廓外像素可包含描边误差或未圈区域。

随后人工确认第 104 帧为首个无目标阴影帧。旧版和扩展版在第 103 帧分别输出 53 和 57 个像素，第 104–111 帧均为空。本样片两版的停止帧都与人工判断一致，停止偏差为 0 帧。

### 主方向单侧扩展

给 extend_contact_seed.py 加上 `--dominant-side`。统计原候选在接触种子左右边界外的像素数，保留较大一侧的扩张与全部接触种子。本片自动选左侧，种子从 567 降至 383 像素。保存为 dominant-seed.png 后，以相同的 SAM 2.1 配置传播，输出 dominant/。112 帧用时 25.01 秒，峰值已分配显存 2054.6 MiB。

双侧到单侧的 IoU 在第 0、24、48、100 帧分别为 0.286→0.424、0.615→0.627、0.529→0.554、0.349→0.349。第 0 帧参考区外像素从 405 降至 217，参考区内仍命中 165 个。第 24 帧少命中 3 个参考像素。第 104–111 帧保持为空。逐帧对比和 CSV 在 annotation-review/dominant-comparison.png 与 dominant-metrics.csv。本样片参与设计和验证，需要在独立样片复测。

三种方法使用 sample_shadow.mp4 的前 24 张处理帧和相同的 SAM 2.1 人物掩码。目标是左侧站立者。三个手选点仅用于检查候选覆盖，未用于生成候选。没有逐像素真值，因此只比较实测点覆盖及目视误选。

| 方法 | 每帧候选像素范围 | 参考点覆盖 | 抽查发现 |
| --- | ---: | ---: | --- |
| 脚部几何与局部亮度 | 687–1224 | 3/3 | 覆盖脚部外侧，同时选中坐着的人及推车边缘 |
| 局部色度与亮度 | 957–2148 | 2/3 | 覆盖外侧点，漏掉首帧脚边点，三者中选区最宽 |
| 跨帧背景参考 | 155–1128 | 3/3 | 首帧和中间帧仍选中衣服和推车，后段背景对齐出现累积漂移 |

第 23 帧站立者的脚部已出画。依赖人物轮廓最低点的方法会把搜索区抬高，误选扶手、头部或灌木。三种结果应作为候选实验保留。下一轮可统一加入非目标前景排除和脚部不可见判断，再以相同样本做对照。

## 复现

在项目根目录使用含 Pillow 与 NumPy 的 Python 环境。

```bash
frames=datasets/processed/sam2-shadow/frames
people=outputs/sam2-shadow-31-109/masks
trials=outputs/shadow-trials
for method in geometry chroma temporal; do
  python "src/shadow_detection/${method}_trial.py" "$frames" "$people" "$trials/$method"
done
python scripts/compare_shadow_trials.py "$frames" "$trials" --person-masks "$people"
```

各方法子目录保存参数、掩码和预览。总览为 comparison.png，展示第 0、6、12、23 帧，青色表示候选。对比脚本验证各方法均生成了与输入帧一一对应、同尺寸的二值掩码，且没有与目标人物掩码重叠。

## 前景保护与出画检查

分别以首帧 (62, 145) 和 (57, 201) 为正点，用 scripts/sam2_smoke.py 生成乘车者和推车掩码，输出到 outputs/shadow-trials/protect-rider 和 protect-cart。对几何候选扣除两者并集及一像素边缘。该实验依赖额外人工点，保护的是前景实体，车下投影可能残留在候选中。

运行 `python src/shadow_detection/protected_trial.py "$frames" "$people" "$trials"` 生成 protected 子目录。两种改动各输出 24 张掩码、逐帧统计和对比图。第 0 帧候选像素从 847 降到 79，第 12 帧从 1152 降到 304。三个手选参考点仍在候选内。

首版与第 0 帧人物高度比较，未检测出末段裁切。改为与近八次未标裁切的高度最大值比较，触及画面左边缘且高度低于参考值的 75% 时清空候选，在第 20–23 帧触发。该规则针对本片调试，换场景需要验证，也可能丢失仍在画面内的有效投影。

## 用 SAM 2.1 独立追踪阴影

脚部接触带初始化仅用目标人物首帧掩码。保留原几何暗区中靠近脚部下缘、横向覆盖双脚并留少量外侧余量的候选。保护掩码只用于事后检查，无需额外点击。运行如下。

```bash
python src/shadow_detection/contact_seed.py "$frames/00000.jpg" "$people/00000.png" "$trials/contact-seed.png"
python scripts/sam2_smoke.py "$frames" weights/sam2.1_hiera_tiny.pt "$trials/contact-track" --mask "$trials/contact-seed.png"
```

初始候选为 95 像素，跑完 24 帧。首帧两脚间 (25, 180) 和外侧 (45, 178) 都在输出掩码内。第 0、12、23 帧与乘车者和推车保护掩码交叠像素从 701、760、853 降至 4、0、0。末帧仍保留车左地面候选。参数在当前样片试验，保护掩码只衡量前景误选，尚无完整阴影标注。

仅人物点击对照使用第 0 帧几何候选作为自动掩码提示，不使用阴影点、乘车者点或推车点。命令为 `python scripts/sam2_smoke.py "$frames" weights/sam2.1_hiera_tiny.pt "$trials/person-only-track" --mask "$trials/geometry/masks/00000.png"`。跑完 24 帧，耗时 13.36 秒，峰值已分配 931.6 MiB。首帧更广的候选把坐着的人和推车一起带入记忆，第 12 和第 23 帧仍明显追踪这些区域。应在传播前提高种子掩码的归属可靠性。

运行 `python scripts/sam2_smoke.py "$frames" weights/sam2.1_hiera_tiny.pt "$trials/shadow-track-45-178" --point 45 178`。只在首帧给一个阴影正点，追踪无需站立者掩码，并输出 24 帧，耗时 13.64 秒，峰值已分配显存 928.5 MiB。

第 0 帧选区只有 36 像素，第 12 帧扩展至脚边地面的 169 像素。脚部出画后的第 20–23 帧仍有 462、388、339、318 个选中像素。第 23 帧预览显示选区仍在推车左侧地面。第 0、12、20–23 帧均与乘车者和推车保护掩码零重叠。这只验证单点追踪能够在脚部出画后保持地面候选，阴影完整性和归属仍缺逐像素标注。
