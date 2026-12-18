# Nexus Core · 英文简历结构化解析与岗位筛选

南京大学大学生创新训练项目。将多栏简历、扫描件和带文字层的 PDF 整理为可复核的候选人列表。系统用于辅助初筛，最终判断由人完成。

[公开演示（模拟评分）](https://resume.demo.chingl.top/) · [前端仓库](https://github.com/1390227279/resume-screening-frontend) · [部署与模型](docs/deployment.md) · [接口与运维](DEVELOPMENT.md) · [完整实验](docs/experiments.md) · [交付验收](docs/handoff.md)

## 从文件到排名

1. 网关接收 PDF、图片和 ZIP。CPU 上的 BGE-small-zh-v1.5 与 FAISS 召回文字层 Top 25，无文字层文件另走旁路。召回数与最终展示人数不同。
2. DeepSeek-OCR + 抽取 LoRA 将完整长图转换为基本信息、工作、教育、项目和技能五区 JSON。V3 指项目内部第三版权重。校验失败时尝试修复、规范化、短提示重试及原文回退。
3. Qwen2.5-7B-Instruct + 评分 LoRA 结合英文岗位描述生成总分、六维评分及英文依据。网页通过 SSE 显示进度，支持原件复核和 CSV 导出。失败不按零分处理。

## 实验结果

抽取数据集含 3,000 份合成英文简历，评分数据集含 2,500 条岗位配对。下表比较固定候选池上的前五名排序，不包含线上粗召回效果。

|候选池|最强传统路线（按 NDCG@5）|基线|完整模型|
|---|---|---:|---:|
|Core300|切片 PaddleOCR + BGE|0.8592|**0.9647**|
|Expanded500|Tesseract + BGE|0.7797|**0.9101**|

Expanded500 中 V3 的结构合格率为 98.20%，整份完全成功率为 67.60%。固定参考 JSON，评分微调使相对教师标签的 MAE 从 24.77 降至 9.95。两个候选池有重叠，结果不是实际录用准确率。

## 开始使用

仅查看界面可用前端 Mock。真实推理需要 Linux、两套 Python 环境、单张空闲 NVIDIA GPU 及另行准备的权重，**不需要 Ollama**。先按部署指南准备资源，再从仓库根目录运行：

```bash
bash scripts/start_all.sh --help
# 核对 .env 和物理卡空闲情况后
bash scripts/start_all.sh
curl http://127.0.0.1:8000/api/v1/system/health
bash scripts/stop_engines.sh
```

## 代码导航

- src：网关、召回、视觉抽取与决策服务。training 同时包含正式服务使用的提示词和恢复逻辑，部署时不可省略。
- scripts：启停与工具（scripts/legacy 仅存放历史 Ollama 工具）；tests：CPU 回归；artifacts/openapi.json 为 Mock 导出，实际业务接口需会话。
- reports 与 docs/audit-* 为历史实验和修复记录，当前指标以完整实验为准。

实验室后端仅供授权的本地联调，不接入公网。临时会话不等于账号认证，请勿直接公开网关或提交简历、密钥、模型及运行快照。
