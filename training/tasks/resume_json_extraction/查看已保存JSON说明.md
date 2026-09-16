# 按图片编号查看已保存 JSON

这个工具用于直观看同一张简历图片的：

1. 标准答案（Gold JSON）；
2. 旧版短 Prompt 的模型输出；
3. 新版显式 Schema Prompt 的模型输出；
4. 可解析输出经过“安全规范化”后的 JSON。

它只读取已有文件，不重新推理，不占用 GPU，也不会修改训练结果。

## 最常用：在终端查看

```bash
cd /root/resume
conda activate resume_train

python -u \
  training/tasks/resume_json_extraction/scripts/view_saved_json.py \
  0041
```

编号可以写成下面三种形式，效果相同：

```text
41
0041
OCRJSON_deepseek_resume_0041
```

## 保存成便于阅读的 Markdown

```bash
python -u \
  training/tasks/resume_json_extraction/scripts/view_saved_json.py \
  0041 \
  --output training/tasks/resume_json_extraction/runs/sample_0041_comparison.md
```

然后在 VS Code 中打开：

```text
/root/resume/training/tasks/resume_json_extraction/runs/sample_0041_comparison.md
```

按 `Ctrl+Shift+V` 可以查看排版后的 Markdown 预览。

## 只比较指定实验

`--run` 可以重复使用，格式为“显示名称=运行目录”：

```bash
python -u \
  training/tasks/resume_json_extraction/scripts/view_saved_json.py \
  0041 \
  --run '短Prompt=training/tasks/resume_json_extraction/runs/pilot512_1024_v1_epoch2_validation20' \
  --run '显式Schema=training/tasks/resume_json_extraction/runs/pilot512_schema_prompt_epoch2_validation20_v1'
```

## 被其他 Python 脚本自动调用

```python
from pathlib import Path
import sys

scripts_dir = Path(
    "/root/resume/training/tasks/resume_json_extraction/scripts"
)
sys.path.insert(0, str(scripts_dir))

from view_saved_json import build_comparison

markdown_text = build_comparison("0041")
print(markdown_text)
```

这里的“自动调用”仍然只是读取已保存结果，不会自动启动 DeepSeek-OCR。

## 输出怎么看

- `原始模型输出（格式化后）`：模型当时真正生成的内容；只要它是可解析 JSON，就会自动缩进显示。
- `安全规范化结果`：只补缺失字段的空值、删除多余字段，不修改识别出的事实。
- 如果原始 JSON 已损坏，工具会原样显示，并明确写“无法规范化”。
- 默认读取 validation 数据，不会接触封存的 test 集。
