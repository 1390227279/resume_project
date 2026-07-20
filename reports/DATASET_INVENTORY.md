# 数据清单

数据版本：`resume_jd_match_standard_20260720`

本报告只记录统计结果和路径说明，不包含任何真实简历内容。

## 本地数据包路径

```text
E:/ocRresume/dataset_baselines/deepseek_v4pro_training_dataset/resume_jd_match_standard_package
```

## 可迁移压缩包路径

```text
E:/ocRresume/dataset_baselines/deepseek_v4pro_training_dataset/packages/resume_jd_match_standard_20260720.zip
```

## 数据规模

| 项目 | 数量 |
|---|---:|
| 简历图片 | 3,396 |
| 简历组 | 3,396 |
| 总样本数 | 10,188 |
| 训练集样本 | 8,151 |
| 验证集样本 | 1,020 |
| 测试集样本 | 1,017 |
| 渲染主题 | 50 |

## 数据组成

```text
resume_jd_match_dataset/
  README.md
  data/
    images/
    annotations/all.jsonl
    splits/train.jsonl
    splits/validation.jsonl
    splits/test.jsonl
    reports/
```

其中每条样本包含输入图片路径、JD、结构化简历 JSON、匹配评价和评分。
