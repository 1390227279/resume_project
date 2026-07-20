# 占位图片说明

`synthetic_example.jsonl` 中引用了以下相对图片路径：

- `data_examples/images/SYN_000001_page_01.png`
- `data_examples/images/SYN_000002_page_01.png`
- `data_examples/images/SYN_000003_page_01.png`

这些图片是极小的合成占位 PNG，只用于让校验脚本确认图片路径存在，不包含任何真实简历内容。

如需重新生成合成样例和占位图片，可运行：

```powershell
python scripts\generate_synthetic_resumes.py --output-dir data_examples --count 3 --overwrite
```
