# 部署与迁移

真实推理使用 Linux、NVIDIA 驱动、CUDA 兼容的 PyTorch，以及 bash、curl、ss、flock、nvidia-smi。无需 Ollama。单卡环境设 RESUME_GPU=0；实验室默认选择物理卡 1。

1. 恢复 OCR 与应用两套独立环境。现有 requirements.txt 是历史环境记录，不应直接当作可移植锁文件。优先使用项目私有交付备份中的环境快照，核对 Python、PyTorch/CUDA、Transformers、PEFT 和 FAISS 后安装；不要混装 GPU FAISS 和 CPU FAISS。
2. 从私有备份恢复正式 OCR 基座（实际修改版）、V3 epoch-2 LoRA、Qwen2.5-7B-Instruct 基座、评分 best_adapter 和 BGE-small-zh-v1.5。随机替换基座或 LoRA 不属于可复现部署。备份不随 GitHub 提供；无权重时可使用前端 Mock。
3. 复制 .env.example 为 .env，指定两个 Python 入口、三个基座/召回路径、两个 Adapter 路径和物理 GPU。服务器原有路径仍作为默认。保持仓库中的 training 推理依赖与代码一起迁移。
4. 确认目标卡空闲、8000–8002 未占用，再执行 bash scripts/start_all.sh。以 SYSTEM_INTEGRATION_READY 和网关健康检查为准。只需连接网关，不对外暴露模型端口。停止用 bash scripts/stop_engines.sh。

安装测试依赖后运行 python -m pytest tests -q。CPU 回归不证明模型加载或 GPU 端到端表现。接口、生命周期及故障处理见 [开发手册](../DEVELOPMENT.md)。

## 新环境安装

使用 Linux x86_64 Python 3.10，分别创建应用与 OCR 环境。在每个环境先执行：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121'
```

应用环境安装 `python -m pip install -r requirements/backend.txt`，OCR 环境安装 `python -m pip install -r requirements/vision.txt`，应用环境需跑测试时改用 `requirements/dev.txt`。安装后执行 `python -m pip check`。这些是按在线环境整理的直接依赖版本，不是完整传递依赖锁，也不替代私有环境备份；基座附带的自定义代码仍随模型资产恢复。

可分别用对应环境的 Python 执行 `python scripts/check_runtime_dependencies.py backend` 和 `python scripts/check_runtime_dependencies.py vision` 核对直接依赖版本，不会加载模型。
