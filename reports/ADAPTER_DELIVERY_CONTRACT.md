# OCR Adapter 交付契约

当前生产推理使用 Ollama 模型标签。训练成员需要先将 LoRA/adapter 合并或注册成
Ollama 可调用模型，再交付 `adapter_manifest.json`。后端通过以下任一环境变量选择：

- `RESUME_OCR_MODEL=deepseek-ocr-adapter:v1`
- `RESUME_OCR_ADAPTER_MANIFEST=/安全路径/adapter_manifest.json`

manifest 必须记录：基础模型、运行时模型标签、训练数据授权范围、至少一次反向传播、
可训练参数数量、初始/最终 loss、生成时间，以及所有交付文件的相对路径、大小和 SHA256。

训练数据范围只允许：

- `synthetic`：纯合成数据；
- `authorized_anonymized`：已取得训练许可并完成匿名化的数据。

交付后执行：

```bash
python scripts/validate_adapter_manifest.py /交付目录/adapter_manifest.json
```

通过标准：输出 `ADAPTER_MANIFEST_OK`，且 manifest 中的 `runtime_model` 已能通过
Ollama `/api/tags` 查询和调用。权重、训练数据和真实简历不得提交到 Git。
