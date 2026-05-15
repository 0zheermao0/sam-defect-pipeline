# SAM3.1 电力线路无人机缺陷检测 — 改进建议

> 基于当前 `batch_sam31_text_segment.py` 运行结果与 SAM 3.1 multiplex 模型特性整理。
> 技术术语保留英文，说明文字使用中文。

---

## 1. 提示词工程改进 (Prompt Engineering Improvements)

### 1.1 现状问题

当前 `DEFAULT_PROMPTS` 使用通用组件名称（"insulator"、"power line"、"utility pole"），这些提示词描述的是正常组件，而非缺陷状态。SAM 3 使用类 CLIP 的文本编码器，对描述视觉外观变化的词语更敏感，因此缺陷专项提示词能显著提升缺陷区域的激活概率。

### 1.2 提示词集成策略 (Prompt Ensembling)

对同一图像依次运行多个提示词变体，通过 mask IoU 合并结果，保留最高置信度的去重实例：

```
多提示词运行 → 合并所有 instances → mask IoU NMS 去重 → 最终检测结果
```

`prompt_optimizer.py` 的 `merge_prompt_results()` 函数实现了此逻辑。

### 1.3 双语提示词策略

SAM 3 文本编码器对中英文均有响应。建议对每类缺陷同时使用中英文提示，利用语言多样性覆盖模型对不同语言表征的激活差异。

### 1.4 各缺陷类型专项提示词候选

#### 绝缘子裂缝 (Insulator Crack)
| 语言 | 提示词 |
|------|--------|
| EN | "cracked insulator" |
| EN | "insulator crack" |
| EN | "fractured insulator disc" |
| EN | "insulator with surface crack" |
| EN | "hairline crack on insulator" |
| ZH | "绝缘子裂缝" |
| ZH | "绝缘子表面裂纹" |

#### 绝缘子缺角 (Chipped Insulator)
| 语言 | 提示词 |
|------|--------|
| EN | "chipped insulator" |
| EN | "missing corner insulator" |
| EN | "broken insulator edge" |
| EN | "insulator with chip" |
| EN | "damaged insulator corner" |
| ZH | "绝缘子缺角" |
| ZH | "绝缘子破损边缘" |

#### 绝缘子破损 (Damaged Insulator)
| 语言 | 提示词 |
|------|--------|
| EN | "damaged insulator" |
| EN | "broken insulator" |
| EN | "shattered insulator disc" |
| EN | "insulator with damage" |
| EN | "deteriorated insulator" |
| ZH | "绝缘子破损" |
| ZH | "破碎绝缘子" |

#### 断股 (Broken Wire Strand)
| 语言 | 提示词 |
|------|--------|
| EN | "broken wire strand" |
| EN | "broken conductor strand" |
| EN | "snapped wire" |
| EN | "broken cable strand" |
| EN | "wire break" |
| ZH | "断股" |
| ZH | "导线断裂" |

#### 散股 (Scattered Strands)
| 语言 | 提示词 |
|------|--------|
| EN | "frayed wire" |
| EN | "scattered strands" |
| EN | "loose wire strands" |
| EN | "unraveled cable" |
| EN | "wire strand separation" |
| ZH | "散股" |
| ZH | "导线松散" |

#### 电线杆破损 / 断裂 / 裂缝 (Pole Damage/Fracture/Crack)
| 语言 | 提示词 |
|------|--------|
| EN | "cracked pole" |
| EN | "fractured utility pole" |
| EN | "broken power pole" |
| EN | "pole with crack" |
| EN | "damaged pole surface" |
| ZH | "电线杆破损" |
| ZH | "电线杆裂缝" |
| ZH | "电线杆断裂" |

#### 支撑杆滑脱 (Support Rod Slip)
| 语言 | 提示词 |
|------|--------|
| EN | "slipped support" |
| EN | "displaced crossarm" |
| EN | "loose pole fitting" |
| EN | "misaligned support rod" |
| EN | "detached crossarm support" |
| ZH | "支撑杆滑脱" |
| ZH | "横担脱落" |

---

## 2. 两阶段检测流程 (Two-Stage Detection)

### 2.1 为何需要两阶段

无人机 4K 图像中，绝缘子缺角、导线断股等缺陷在全图尺度下像素占比极小（通常 < 0.1%）。单阶段以 `imgsz=640` 直接检测时，缺陷细节被降采样消除。两阶段流程先定位组件，再在组件裁剪区域内检测缺陷，可将目标像素密度提升 10–50 倍。

### 2.2 推荐置信度阈值

| 阶段 | 目标 | 推荐 conf | 说明 |
|------|------|-----------|------|
| 第一阶段 | 组件定位 | 0.30 | 当前运行值，合适 |
| 第二阶段 | 缺陷检测 | 0.15–0.20 | 低阈值宁可多报，后处理过滤 |

### 2.3 4K 图像分块策略 (Tiling)

```
4K 原图 (3840×2160)
  └── 分块: tile_size=640, overlap=128px
       ├── 每块独立运行 SAM3.1 text prompt
       ├── 将 tile-local 坐标还原到全图坐标
       └── 全局 NMS 合并跨块重叠检测
```

- 重叠 128px 确保跨块边界的目标不被截断
- `prompt_optimizer.py` 的 `tile_image()` 和 `untile_instances()` 实现此逻辑
- 建议在组件 mask bbox 基础上再扩展 64px padding 后裁剪，送入第二阶段

---

## 3. 后处理改进 (Post-processing)

### 3.1 现状

当前流程：形态学 open/close（`mask_open_radius=1`, `mask_close_radius=2`）→ mask IoU NMS（`mask_iou_nms=0.70`）

### 3.2 建议新增过滤器

#### 尺寸比例过滤 (Size-Ratio Filter)
缺陷 mask 面积不应超过对应组件 mask 面积的 30%。超过此比例的大区域很可能是误检（将整个组件识别为缺陷）：

```python
defect_area / component_mask_area < 0.30
```

#### 长宽比过滤 (Aspect-Ratio Filter)
导线断股、散股缺陷在图像中呈细长形状，bbox 长宽比应大于 3:1。对绝缘子缺陷则相反，应排除极端细长的 bbox：

```python
# 断股 / 散股
bbox_aspect_ratio = max(w, h) / max(min(w, h), 1)
is_wire_defect = bbox_aspect_ratio > 3.0
```

#### 空间包含过滤 (Spatial Containment Filter)
缺陷质心应位于对应组件 bbox 内部。跨越多个组件或位于组件外的检测结果通常是背景噪声：

```python
defect_cx = (x1 + x2) / 2
defect_cy = (y1 + y2) / 2
inside = (comp_x1 <= defect_cx <= comp_x2) and (comp_y1 <= defect_cy <= comp_y2)
```

#### 独立缺陷置信度阈值
缺陷检测 score 阈值应独立于组件 score 阈值配置，建议 CLI 新增 `--defect-conf` 参数，默认 0.15，区别于组件的 `--conf=0.30`。

---

## 4. 评估与标注流程 (Evaluation & Labeling)

### 4.1 现状

当前输出：二值 mask PNG + `review_manifest.csv`（`defect_status`、`defect_type`、`severity` 字段已预留但为空）。无 ground truth，无法计算精确率/召回率。

### 4.2 轻量级标注循环

利用 `prepare_defect_review.py` 生成的 contact sheet 进行快速人工标注：

```
contact_sheets/ → 人工查看 → 填写 review_manifest.csv
  ├── defect_status: confirmed / false_positive / uncertain
  ├── defect_type: crack / chip / damage / broken_strand / scattered_strand / pole_crack / slip
  └── severity: minor / moderate / severe
```

contact sheet 每格显示 `asset_id` 和 `suggested_review_priority`，标注者只需在 CSV 中对应行填写 3 个字段，无需专业标注工具。

### 4.3 新增 CSV 字段建议

在 `MANIFEST_FIELDS` 中追加（`prepare_defect_review.py` 已预留 `defect_type` 和 `severity`，可直接使用）：

| 字段 | 说明 | 取值示例 |
|------|------|---------|
| `defect_status` | 标注状态 | `confirmed` / `false_positive` / `uncertain` |
| `defect_type` | 缺陷类型 | `crack` / `chip` / `broken_strand` / `slip` 等 |
| `severity` | 严重程度 | `minor` / `moderate` / `severe` |

### 4.4 无需重训练的精确率/召回率计算

标注完成后，对每个 category 统计：

```
precision = confirmed / (confirmed + false_positive)
recall = confirmed / (confirmed + missed_in_zero_detection_images)
```

`zero_detection_image_count` 中标记的图像（insulator: 8 张）是 recall 计算的重要来源——这些图像对应的 `zero_detections` 行应优先标注，判断是真负例（无缺陷）还是漏检。

---

## 5. 架构扩展建议 (Architecture Extensions)

### 5.1 Exemplar 引导提示 (Exemplar-Guided Prompting)

`batch_sam31_text_segment.py` 已支持 `--exemplars-json` 参数。流程：

1. 从已确认的缺陷实例中选取 3–5 个典型样本，记录其 bbox 坐标
2. 构造 exemplars JSON：`{"image_name": {"category": [[x1,y1,x2,y2], ...]}}`
3. 以 bbox prompt 替代 text prompt，利用 SAM3 的视觉引导能力

这是当前代码框架内改进效果最快的方法，无需修改模型。

### 5.2 多尺度推理 (Multi-Scale Inference)

对同一图像分别以 `imgsz=640` 和 `imgsz=1280` 推理，合并结果后 NMS：

- `imgsz=640`：整体结构感知强，适合大型组件（电线杆、整串绝缘子）
- `imgsz=1280`：细节保留好，适合小缺陷（断股、裂缝）

内存代价约 2×，建议仅对高优先级图像启用。

### 5.3 批量 GPU 优化

当前流程对每张图像逐一调用 `predictor.set_image()`，GPU 利用率低。建议：

```python
# 将同一批次的多个组件 crop 打包为 batch
predictor(source=[crop1, crop2, ..., cropN], text=defect_prompts)
```

SAM 3.1 Object Multiplex 的 shared-memory 架构专为多对象并行设计，批处理可充分利用此优势。

### 5.4 SAM 3.1 Object Multiplex 优势说明

当前已使用 `sam3.1_multiplex.pt`。根据官方 README，Object Multiplex 在单张 H100 GPU 上对 128 个对象的推理速度约为标准模型的 7 倍。对于图像中包含大量绝缘子（如 `DJI_20250604104326_0071_V.JPG` 检测到 55 个 box）的场景，multiplex 模型的优势尤为显著。

### 5.5 未来方向：轻量级缺陷分类头

在 SAM3 特征之上添加小型分类器（MLP 或小型 CNN），将"有缺陷/无缺陷"二分类扩展为多类缺陷识别：

- 半监督训练：仅需数百个已标注 mask crop
- 输入：SAM3 输出的 mask ROI 特征 + 原图 crop
- 输出：缺陷类型概率分布
- 不修改 SAM3 权重，训练成本极低

---

## 6. 当前运行结果分析 (Analysis of Current Results)

### 6.1 各类别汇总

| 类别 | 总实例数 | 处理图像数 | 零检测图像数 | 平均实例/图 |
|------|---------|-----------|-------------|------------|
| insulator | 299 | 41 | **8** | 9.1 |
| power_line | 642 | 41 | **0** | 15.7 |
| support_pole | 322 | 41 | **2** | 8.3 |

### 6.2 Insulator — 8 张零检测图像分析

零检测图像占比 19.5%（8/41），是三类中最高的。可能原因：

1. **视角过远或过近**：部分无人机拍摄角度使绝缘子占图面积极小或被遮挡，文本提示无法激活
2. **光照/反光**：瓷质/玻璃绝缘子在强光下反射明显，视觉特征偏离预训练分布
3. **提示词覆盖不足**：当前 6 个提示词（insulator, electrical insulator 等）均为正常状态描述，对异常绝缘子的激活不足

建议：对这 8 张图像优先做人工 review，区分真负例（图中确无绝缘子）与漏检（图中有绝缘子但未检出）。

### 6.3 Power Line — 零漏检但可能过分割

power_line 是唯一零检测图像数为 0 的类别，说明召回率高。但 642 实例 / 41 图 = 15.7 实例/图，部分图像实例数异常高（最高 48 实例，如 `DJI_20250609093110_0008_V.JPG`），可能存在过分割：

- 一条完整导线被分割为多个 mask 片段
- 背景中的电线杆轮廓被误检为 power line

**NMS 过滤过激问题**：以 `DJI_20250530094306_0061_V.JPG` 为例，boxes=100 → masks=40，保留率仅 40%。`mask_iou_nms=0.70` 阈值过高（两个 mask 重叠 70% 才去重），导致大量真实导线分段被合并。建议针对 power_line 类别将 `mask_iou_nms` 降至 0.50，保留更多独立导线段，再通过长宽比和尺寸过滤器剔除噪声。

### 6.4 Support Pole — NMS 激进性分析

support_pole 的 boxes→masks 平均保留率约 55%（322 masks / ~590 total boxes）。结合 insulator 类别部分图像的高比例（如 `DJI_20250604104326_0071_V.JPG`: 55 boxes → 26 masks，保留率 47%），NMS 整体偏激进：

- 当多个提示词（"support pole", "support rod", "pole support", "crossarm support"）对同一对象激活时，产生高度重叠的冗余 box，被 NMS 合并
- 解决方案：在 prompt ensemble 阶段内部做 per-prompt 合并，降低同一组件被多提示词重复计数的概率

### 6.5 Flagged Instance 异常

- insulator: `flagged_instance_count=0`（299 实例全部通过）
- power_line: `flagged_instance_count=9`（主要为 `small_mask` 或 `large_mask` flag）
- support_pole: `flagged_instance_count=0`

当前 flag 阈值（`min_mask_area=25px`, `max_mask_area_ratio=0.80`）对于缺陷检测可能过于宽松。建议针对缺陷检测第二阶段将 `min_mask_area` 提升至 100px，`max_mask_area_ratio` 降低至 0.30。

---

## 附：关键参数调优速查

| 参数 | 当前值 | 建议值（缺陷检测） | 说明 |
|------|--------|------------------|------|
| `--conf` | 0.30 | 0.15–0.20 | 第二阶段缺陷检测用低阈值 |
| `--mask-iou-nms` | 0.70 | 0.50 (power_line) | 减少导线过度合并 |
| `--min-mask-area` | 25 | 100 | 缺陷 mask 面积下限 |
| `--max-mask-area-ratio` | 0.80 | 0.30 | 缺陷不应占图过大比例 |
| `--imgsz` | 644 | 640 + 1280 | 多尺度推理 |
| `--text` | 通用组件名 | 缺陷专项提示词 | 见第 1.4 节 |
