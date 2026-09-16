# DeepSeek-OCR 训练工程

训练工程按能力拆成三个任务，按顺序推进，避免识别、结构化和评分问题混在一起。

## 目录

```text
training/
└── tasks/
    ├── resume_json_extraction/  # 阶段一：简历图片 -> 结构化简历 JSON
    ├── resume_jd_scoring/       # 阶段二：简历 + JD -> 匹配与评分 JSON
    └── resume_joint/            # 阶段三：抽取 + 评分联合训练
```

每个任务统一使用以下子目录：

```text
configs/        可复现的训练、评估配置
schemas/        输出 JSON Schema
scripts/        数据准备、训练、评估脚本
prepared_data/  由脚本生成的训练输入，不提交版本库
outputs/        LoRA Adapter 和 checkpoint，不提交版本库
runs/           日志、预测和指标报告，不提交版本库
```

## 推进顺序

1. 完成 `resume_json_extraction`，产出可加载的抽取 Adapter v1。
2. 冻结抽取任务的 test 集和正式指标。
3. 在 `resume_jd_scoring` 中建立评分 Schema、数据和 Adapter。
4. 在 `resume_joint` 中混合两类样本，降低联合训练后的能力遗忘。
5. 最终 Adapter 通过真实 PDF 端到端验证后再接入后端。

## 约束

- `test` 只用于阶段最终验收，日常开发只用 train/validation。
- 运行模型前先检查 GPU，不终止或占用其他成员的任务。
- 原始数据不在任务目录间复制；各任务通过配置引用统一数据源。
- checkpoint、运行日志和准备数据不进入 Git。
- 每个正式实验必须固定样本清单、配置、随机种子和指标报告。
