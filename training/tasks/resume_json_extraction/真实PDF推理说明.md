# 使用抽取 Adapter 测试真实 PDF

该工具读取一份真实 PDF 或图片，将 PDF 每页完整渲染成一张临时图片，再调用已选定的 DeepSeek-OCR LoRA Adapter。

它不会读取 train、validation 或 test 标注，也不会复制输入文件。临时页面图片在进程结束后自动删除；JSON报告包含识别内容，应按隐私数据管理。

## 运行前

```bash
cd /root/resume
conda activate resume_train

nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader
```

GPU列表为空时才运行。

## PDF示例

```bash
python -u \
  training/tasks/resume_json_extraction/scripts/infer_real_document.py \
  /root/resume/data/raw_resumes/example.pdf \
  --device 0 \
  --show
```

## 指定输出报告

```bash
python -u \
  training/tasks/resume_json_extraction/scripts/infer_real_document.py \
  /path/to/resume.pdf \
  --device 0 \
  --output training/tasks/resume_json_extraction/runs/my_real_resume_report.json
```

## 输出含义

- `raw_output`：模型实际生成的文本；
- `parsed_output`：能够解析时的原始JSON对象；
- `safe_normalized_output`：只补空字段、删除额外字段后的安全结果；
- `normalization_actions`：执行过的安全结构操作；
- `truncated`：是否达到生成上限；
- `summary`：成功解析页数、Schema通过页数和峰值显存。

默认Adapter是当前抽取v1候选：

```text
/root/resume/training/tasks/resume_json_extraction/outputs/extraction2659_long_v1_20260816_015433/checkpoint-epoch-2
```
