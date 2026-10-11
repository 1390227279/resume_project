# 简历智能筛选系统基线对比实验完整总结

更新日期：2026-10-11

## 1. 实验目标

本轮实验验证三件事：

1. DeepSeek-OCR 经 LoRA 微调后，能否稳定地把完整英文简历长图转换为规定 Schema 的结构化 JSON。
2. 结构化 JSON 是否比 Raw Text 更适合 Qwen 评分，以及 Qwen 微调是否真正提升候选人排序。
3. 完整系统 `V3 OCR + 容错链路 + 微调 Qwen` 是否优于传统的 `OCR + BM25/BGE` 简历筛选路线。

最终系统路线为：

```text
PDF/简历图片
  → 渲染为一张完整长图
  → DeepSeek-OCR V3 LoRA 输出结构化 JSON
  → JSON 校验、末尾修复、安全规范化、短 Prompt 重试
  → 仍失败时使用 OCR 原文兜底
  → 微调 Qwen 输出六维评分、overall_score、优缺点与建议
  → 按 overall_score 及六维分数排序
```

## 2. 统一测试集与实验约束

所有正式对比使用冻结后的 Matching Benchmark V2：

| 项目 | 数量或规则 |
|---|---|
| JD 数量 | 20 |
| 每个 JD 的候选人 | 15 |
| 总配对数 | 300 |
| 独立候选简历 | 300 |
| 每个 JD 的等级分布 | 1～5 级各 3 份 |
| 简历语言 | 英文 |
| 简历资产 | 完整长图、Raw Text、GT JSON |
| 排名标签 | 独立保存在私有标签文件中 |

控制原则：

- 模型推理时不接触人工等级或目标分数。
- OCR 实验与完整系统实验使用相同的 300 张冻结简历图片。
- Qwen 消融使用同一批 300 个 JD—简历配对，只改变输入形式和是否加载 Adapter。
- GT Raw Text 和 GT JSON 只用于隔离 Qwen 评分能力，不作为完整系统的输入。
- 完整系统仅使用从图片产生的 JSON 或 OCR 原文，避免标签及 GT 内容泄漏。

冻结图片集合 SHA-256：

```text
ef0dc4bd65c6d4abd069f09eca702f6655facb066eb65928b08699525b6a24df
```

## 3. 评价指标

### 3.1 OCR 结构化提取指标

- JSON 解析率：输出能否解析为 JSON。
- Schema 合格率：JSON 是否满足规定字段和类型约束。
- 完全成功率：整份输出是否达到严格的完整复现条件。
- 字段 F1：工作、教育、项目和技能条目的字段匹配质量。
- BERTScore：评价工作总结、项目描述、职位、专业等语义字段。
- 幻觉率、截断率、重复率：衡量生成稳定性。

“完全成功率”是最严格的整份指标。完全成功率不高不代表只有相同比例的简历可用；字段 F1、Schema 合格率和 BERTScore用于反映可解析样本的实际内容质量。

### 3.2 排序指标

- NDCG@5：最关注每个 JD 排名前 5 的候选人是否正确。
- Spearman：评价完整候选排序与标注排序的相关性。
- Pairwise Accuracy：评价任意两个不同等级候选人的相对顺序是否正确。

三个指标均按 JD 计算后取宏平均，避免某个 JD 的样本主导总结果。

## 4. 实验一：OCR 微调有效性

### 4.1 实验设计

输入固定为 Benchmark V2 的 300 张完整英文简历长图，对比：

- 零微调 DeepSeek-OCR；
- DeepSeek-OCR + V3 LoRA Adapter。

两条路线使用相同 Prompt、图像和生成上限，唯一主要变量是是否加载 V3 Adapter。

### 4.2 核心结果

| 路线 | JSON 解析率 | 原始 Schema 合格率 | 安全规范化后 Schema 合格率 | 完全成功率 | 截断率 |
|---|---:|---:|---:|---:|---:|
| 零微调 DeepSeek-OCR | 0.33% | 0.00% | 0.33% | 0.00% | 1.67% |
| V3 LoRA | **99.00%** | **98.33%** | **99.00%** | **70.33%** | **0.00%** |

V3 LoRA 条件字段质量：

| 指标 | 结果 |
|---|---:|
| Basics 字段准确率 | 98.98% |
| Work F1 | 95.15% |
| Education F1 | 99.84% |
| Projects F1 | 100.00% |
| Skills F1 | 99.83% |
| 幻觉率 | 0.00% |
| 平均推理时间 | 20.93 秒/份 |

BERTScore 语义评价：

| 字段 | BERTScore F1 |
|---|---:|
| work.summary | 99.94% |
| projects.description | 99.94% |
| work.position | 99.79% |
| education.area | 99.43% |
| education.studyType | 99.64% |
| 语义评价覆盖率 | 98.33% |

### 4.3 结论

V3 LoRA 将基础模型从几乎不能稳定输出 Schema，提升到 99% JSON 解析率和 98.33% 原始 Schema 合格率。该结果直接证明 OCR 微调有效，而不是仅靠后端修复得到可用 JSON。

## 5. 实验二：Qwen 输入形式 × 微调 2×2 消融

### 5.1 实验设计

固定相同的 300 个配对，构成严格的 2×2 实验：

| 简历表示 | Base Qwen | 微调 Qwen |
|---|---|---|
| GT Raw Text | 测试 | 测试 |
| GT JSON | 测试 | 测试 |

使用 GT 表示是为了排除 OCR 误差，只回答“输入形式”和“Qwen 微调”的作用。

### 5.2 结果

| 条件 | NDCG@5 | Spearman | Pairwise Accuracy | Qwen 输出 Schema 合格率 |
|---|---:|---:|---:|---:|
| GT Raw Text + Base Qwen | 94.15% | 94.20% | 91.67% | 99.00% |
| GT Raw Text + 微调 Qwen | 92.89% | 91.22% | 89.17% | 100.00% |
| GT JSON + Base Qwen | 95.73% | 94.19% | 91.50% | 99.33% |
| GT JSON + 微调 Qwen | **97.75%** | **94.56%** | **94.28%** | 99.33% |

单变量变化：

| 对比 | NDCG@5 | Spearman | Pairwise Accuracy |
|---|---:|---:|---:|
| Raw Text 条件下加载微调 Adapter | -1.26 个百分点 | -2.98 个百分点 | -2.50 个百分点 |
| JSON 条件下加载微调 Adapter | **+2.03 个百分点** | **+0.37 个百分点** | **+2.78 个百分点** |
| Base Qwen：JSON 相对 Raw Text | +1.58 个百分点 | -0.01 个百分点 | -0.17 个百分点 |
| 微调 Qwen：JSON 相对 Raw Text | **+4.87 个百分点** | **+3.34 个百分点** | **+5.11 个百分点** |

### 5.3 结论

- `GT JSON + 微调 Qwen` 综合表现最好。
- 微调收益主要出现在与训练格式一致的 JSON 输入上。
- Adapter 主要使用结构化 JSON 训练，因此 `Raw Text + 微调 Qwen` 还测量了跨格式泛化；其下降不能解释为“微调普遍无效”。
- Raw Text 可作为完整系统的紧急兜底，但不应被描述为与 JSON 主路线等价。

## 6. 实验三：完整系统与传统基线

### 6.1 对比路线

完整系统：

```text
简历长图
  → V3 OCR
  → JSON 修复/安全规范化/短 Prompt 重试/原文兜底
  → 微调 Qwen
  → 候选排序
```

传统基线：

- GT Raw Text + BM25/BGE：文本检索上界参考；
- Tesseract + BM25/BGE：传统 OCR 路线；
- PaddleOCR 分页或纵向切片 + BM25/BGE：修复完整长图压缩露页后的公平 OCR 基线。

PaddleOCR 路线采用固定高度切片、少量重叠、按纵坐标拼接和重叠行去重，不再把整张长图直接压缩到 960 像素。

### 6.2 结果

| 路线 | NDCG@5 | Spearman | Pairwise Accuracy |
|---|---:|---:|---:|
| **V3 完整容错链路 + 微调 Qwen** | **96.47%** | **94.16%** | **93.94%** |
| GT Raw Text + BM25 | 83.30% | 81.50% | 86.89% |
| GT Raw Text + BGE-base-en-v1.5 | 82.39% | 85.38% | 89.11% |
| Tesseract + BM25 | 83.24% | 81.40% | 86.78% |
| Tesseract + BGE-base-en-v1.5 | 84.39% | 85.38% | 89.44% |
| PaddleOCR 切片 + BM25 | 82.90% | 80.25% | 86.11% |
| PaddleOCR 切片 + BGE-base-en-v1.5 | 85.92% | 86.47% | 90.17% |

完整容错链路的 300 份输入来源：

| 来源 | 数量 |
|---|---:|
| V3 首次直接得到可用 JSON | 297 |
| 短 Prompt 重试恢复 JSON | 1 |
| OCR Raw Text 兜底 | 2 |
| 最终失败 | 0 |

完整链路的 Qwen 输出：JSON 解析率 99.67%，Schema 合格率 99.33%，可用评分率 99.67%。

### 6.3 相对最强传统基线

传统路线中综合最强的是 `PaddleOCR 切片 + BGE`。完整系统相对它提升：

| 指标 | 提升 |
|---|---:|
| NDCG@5 | **+10.55 个百分点** |
| Spearman | **+7.69 个百分点** |
| Pairwise Accuracy | **+3.78 个百分点** |

完整系统 NDCG@5 为 96.47%，相比理想输入条件 `GT JSON + 微调 Qwen` 的 97.75% 仅低 1.28 个百分点，说明 OCR 与容错链路造成的排名损失已较小。

## 7. 总结性结论

1. V3 LoRA 显著提升了 DeepSeek-OCR 的结构化输出能力。
2. JSON 与微调 Qwen 的组合优于其他 Qwen 输入/模型组合。
3. 完整系统在三项排序指标上均明显优于 BM25、BGE、Tesseract 和 PaddleOCR 基线。
4. 后端容错链路覆盖了全部 300 份简历，但主流程仍由 V3 直接 JSON 驱动，只有 2 份使用 Raw Text 兜底。
5. 当前结果足以支撑大创结项中的“方法有效性”和“系统优于传统基线”两项论证。

建议汇报表述：

> 在冻结的 300 份英文简历、20 个岗位和 300 个岗位—候选人配对上，V3 OCR 达到 99.00% JSON 解析率；完整系统的 NDCG@5、Spearman 和 Pairwise Accuracy 分别达到 96.47%、94.16% 和 93.94%，三项指标均优于传统 OCR + BM25/BGE 基线。

## 8. 适用范围与限制

- Benchmark V2 是英文、AI 合成、同分布测试集，结果证明当前任务设定下的有效性，不等同于真实招聘环境的无条件泛化能力。
- 完全成功率是严格整份复现指标，不能替代字段级 F1 和语义质量指标。
- BERTScore 只评价语义相似度，不能掩盖 JSON 无法解析或 Schema 不合格。
- 微调 Qwen 针对 JSON 输入训练，Raw Text 路线不是独立训练后的公平最优模型，而是跨格式泛化测试。
- 系统暂以英文简历为目标；中文能力不在本轮结论范围内。

## 9. 复现实验与原始证据

服务器项目根目录：

```text
/root/resume
```

正式总结与夜间实验：

```text
/root/resume/training/tasks/resume_jd_scoring/reports/matching_benchmark_v2/nightly_20261011_overnight_v1/
```

Qwen 2×2 消融：

```text
/root/resume/training/tasks/resume_jd_scoring/reports/matching_benchmark_v2/qwen_input_ablation_v1/
```

主要程序：

```text
training/tasks/resume_jd_scoring/scripts/run_matching_benchmark_v2_overnight.sh
training/tasks/resume_jd_scoring/scripts/run_paddle_segmented_ocr.py
training/tasks/resume_jd_scoring/scripts/qwen_matching_benchmark_v2_eval.py
training/tasks/resume_jd_scoring/scripts/run_qwen_input_ablation.py
training/tasks/resume_jd_scoring/scripts/build_matching_benchmark_v2_nightly_report.py
```

模型与 Adapter：

```text
DeepSeek-OCR base: /root/resume/models/deepseek_vl
V3 OCR Adapter: /root/resume/training/tasks/resume_json_extraction/outputs/v3_final/extraction_v3_3000_replay_v1_20260830_122017/checkpoint-epoch-2
Qwen base: /root/resume/models/qwen-7b-chat
Qwen scoring Adapter: /root/resume/training/tasks/resume_jd_scoring/runs/qwen_matching_v3_2500_continue_epoch2_v1_20261009_113224/best_adapter
BGE: /root/resume/models/bge-base-en-v1.5
```

## 10. 实验实施步骤回顾

1. 重新设计并冻结 Benchmark V2 的图片、文本、JSON 和私有标签。
2. 在同一图片集合上运行零微调 OCR 与 V3 OCR 对比。
3. 对 V3 输出执行 Schema 校验、字段指标和 BERTScore 语义评价。
4. 建立 Raw Text/JSON × Base/微调 Qwen 的 2×2 消融。
5. 修复 PaddleOCR 长图压缩露页问题，改为分页或纵向重叠切片。
6. 运行 BM25、英文 BGE、Tesseract 和 PaddleOCR 传统基线。
7. 运行 V3 完整容错链路与微调 Qwen 排序。
8. 使用统一的 NDCG@5、Spearman 和 Pairwise Accuracy 汇总所有路线。
