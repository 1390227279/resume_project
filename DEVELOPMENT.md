# 🛠️ Nexus Core 团队开发手册

> 本文档面向 Nexus Core 智能简历筛选系统的所有开发者。  
> 涵盖环境搭建、项目架构、日常开发流程、调试技巧和常见问题。

---

## 目录

1. [项目架构速览](#一项目架构速览)
2. [环境搭建 (WSL/Docker)](#二环境搭建)
3. [日常开发流程](#三日常开发流程)
4. [脚本使用说明](#四脚本使用说明)
5. [API 接口速查](#五api-接口速查)
6. [日志与调试](#六日志与调试)
7. [测试指南](#七测试指南)
8. [常见问题 (FAQ)](#八常见问题)
9. [编码规范](#九编码规范)

---

## 一、项目架构速览

```
resume_project/
├── configs/
│   ├── system_config.yaml       # GPU 分配、阈值配置
│   └── prompt_templates.yaml    # Prompt 模板库（待重新启用）
├── scripts/
│   ├── start_all.sh             # 一键启动（支持 --dev 开发模式）
│   ├── stop_engines.sh          # 一键停止（支持 --force 强制模式）
│   ├── check_gpu.py             # GPU 探测脚本
│   ├── debug_ocr.py             # OCR 质量诊断工具
│   ├── download_models.py       # BGE 向量模型下载
│   └── download_qwen.py         # Qwen 决策模型下载
├── src/
│   ├── api/                     # 主网关 (端口 8000)
│   │   ├── main.py              # FastAPI 应用 + 流水线调度
│   │   ├── schemas.py           # Pydantic 数据契约
│   │   └── services/
│   │       └── ocr_client.py    # S2/S3 微服务 HTTP 客户端
│   ├── stage1_recall/           # 向量检索层
│   │   ├── extractor.py         # PDF 文本提取 (PyMuPDF)
│   │   ├── vectorizer.py        # BGE 向量化 + 分块编码
│   │   ├── faiss_engine.py      # FAISS 索引 + Max-Pooling 去重
│   │   ├── pipeline_demo.py     # S1 端到端交互测试
│   │   └── contrastive_sft.py   # [待实现] 对比学习微调
│   ├── stage2_vision/           # 视觉 OCR 引擎 (端口 8002)
│   │   ├── router.py            # FastAPI 路由 + Base64 转发
│   │   ├── vlm_inference.py     # Ollama DeepSeek-OCR 推理核心
│   │   ├── vlm_server.py        # Uvicorn 启动入口
│   │   └── lora_sft.py          # [待实现] LoRA 微调
│   ├── stage3_decision/         # 决策大脑 (端口 8001)
│   │   ├── decision_agent.py    # Qwen 联合抽取+打分服务
│   │   └── dpo_alignment.py     # [待实现] DPO 去歧视对齐
│   └── utils/
│       ├── logger.py            # 日志系统 (RotatingFileHandler)
│       └── gpu_monitor.py       # VRAM 监控与自动回收
└── DEVELOPMENT.md               # 本文档
```

### 三阶段流水线

```
HR 提交 JD
    │
    ▼
┌──────────────────────┐
│ S1 主网关 (8000)      │  BGE + FAISS 向量召回 Top-K 简历
│ GPU-0                │
└──────┬───────────────┘
       │ 简历 ID 列表
       ▼
┌──────────────────────┐
│ S2 视觉引擎 (8002)    │  Ollama Docker (deepseek-ocr)
│ CPU (Docker)         │  PDF → 图片条带 → OCR 纯文本
└──────┬───────────────┘
       │ 简历纯文本
       ▼
┌──────────────────────┐
│ S3 决策大脑 (8001)    │  Qwen-7B 本地推理
│ GPU-1                │  信息抽取 + 六维评估 → JSON
└──────┬───────────────┘
       │
       ▼
   排序后的候选人列表 (SSE 流式推送到前端)
```

### 关键技术决策

| 决定 | 原因 |
|------|------|
| S2 用 Ollama Docker 而非本地 GPU | 简化部署，deepseek-ocr 模型经 Ollama 优化 |
| S2 只做 OCR，不做结构化 | 职责单一，结构化交给更强的 S3 |
| S3 同时做抽取+评估 | 一次推理完成两项任务，减少网络开销 |
| 简历分块+Max-Pooling | 长简历截断问题，一简历多块只取最高分 |

---

## 二、环境搭建

### 2.1 硬件要求

| 最低 | 推荐 |
|------|------|
| Python 3.10+ | Python 3.10+ |
| 16GB 系统内存 | 32GB+ |
| NVIDIA GPU 16GB 显存 ×1 | 双卡 V100 32GB / RTX 4090 24GB ×2 |
| Docker (仅 S2 OCR) | Docker |

### 2.2 WSL2 环境初始化

```bash
# 1. 克隆项目
cd ~
git clone <仓库地址> resume_project
cd resume_project

# 2. 创建并激活 Conda 环境
conda create -n resume_backend python=3.10 -y
conda activate resume_backend

# 3. 安装 Python 依赖
pip install -r requirements.txt

# 4. 创建数据目录
mkdir -p data/raw_resumes data/vector_db logs run

# 5. 下载模型权重
python scripts/download_models.py     # BGE 向量模型 (~400MB)
python scripts/download_qwen.py       # Qwen2.5-7B (~15GB)

# 6. 启动 Ollama Docker（S2 视觉引擎）
docker pull ollama/ollama
docker run -d --name ollama_s2 -p 11434:11434 ollama/ollama
docker exec ollama_s2 ollama pull deepseek-ocr

# 7. 验证 GPU 可用
python scripts/check_gpu.py
```

### 2.3 模型版本对照

| 组件 | 模型 | 实际权重 | 大小 |
|------|------|----------|------|
| S1 向量化 | BGE-small-zh-v1.5 | models/bge-small-zh-v1.5/ | ~400MB |
| S2 OCR | DeepSeek-OCR (Ollama) | Docker 容器内 | ~3GB |
| S3 决策 | Qwen2.5-7B-Instruct | models/qwen-7b-chat/ | ~15GB |

---

## 三、日常开发流程

### 3.1 推荐的开发工作流

```bash
# 1. 激活环境
conda activate resume_backend

# 2. 开发模式启动（前台运行 + 热重载）
bash scripts/start_all.sh --dev

# 此时：
#   - S2/S3 在后台运行，日志写入 logs/，可通过 tail -f 查看
#   - 主网关在前台运行，修改 src/api/ 代码自动重载
#   - 按 Ctrl+C 一键停止所有服务
```

### 3.2 修改代码后

| 改动位置 | 是否需要重启 |
|-----------|-------------|
| `src/api/main.py` | 不需要（Uvicorn --reload 自动） |
| `src/api/schemas.py` | 不需要 |
| `src/stage2_vision/` | 需要重启 S2 |
| `src/stage3_decision/` | 需要重启 S3 |
| `src/stage1_recall/` | 被主网关加载，需要重启主网关 |
| `configs/` | 需要重启相应服务 |

### 3.3 只改某个引擎时

```bash
# 只重启 S2
fuser -k 8002/tcp
nohup python src/stage2_vision/vlm_server.py > logs/s2_restart.log 2>&1 &

# 只重启 S3
fuser -k 8001/tcp
nohup python src/stage3_decision/decision_agent.py > logs/s3_restart.log 2>&1 &
```

---

## 四、脚本使用说明

### OpenAPI 与无模型 Mock

不启动 FAISS、OCR 和 Qwen 也可与前端联调：

```bash
# 启动契约 Mock（端口 8000）
python -m uvicorn src.api.mock_app:app --host 127.0.0.1 --port 8000

# 重新生成固定 OpenAPI
python scripts/export_openapi.py
```

固定文件位于 `artifacts/openapi.json`。Mock 内置任务 `TASK_MOCK_FAILED`，
前端可用它验证失败状态和手动重试。Mock 只使用合成候选人，不读取本地简历和模型文件。

### `start_all.sh` — 一键启动

```bash
bash scripts/start_all.sh           # 生产模式：后台运行，日志落盘
bash scripts/start_all.sh --dev     # 开发模式：前台运行，热重载，Ctrl+C 停止
bash scripts/start_all.sh --force   # 强制模式：跳过端口检查，先杀旧进程
bash scripts/start_all.sh --help    # 查看帮助
```

**开发模式 vs 生产模式对比**：

| | 开发模式 `--dev` | 生产模式（默认） |
|---|---|---|
| 主网关 | 前台 + `--reload` 热重载 | 后台 `nohup` |
| S2 / S3 | 后台运行 | 后台运行 |
| 日志 | 终端直接看 + 落盘 | 落盘 `logs/`，带时间戳软链接 |
| 停止 | `Ctrl+C` 一键全停 | `bash scripts/stop_engines.sh` |
| PID 文件 | 不生成 | 生成到 `run/` |

### `stop_engines.sh` — 一键停止

```bash
bash scripts/stop_engines.sh           # 优雅关停（SIGTERM，等待 5 秒）
bash scripts/stop_engines.sh --force   # 强制关停（SIGKILL，含 Docker）
```

### `debug_ocr.py` — OCR 诊断工具

```bash
# 对单份简历做完整诊断（嵌入文本检测 + 整页 OCR + 局部裁剪对比）
python scripts/debug_ocr.py data/raw_resumes/程序员.pdf

# 只诊断第 2 页
python scripts/debug_ocr.py ~/resume.pdf --pages 2

# 跳过裁剪对比（只做整页 OCR）
python scripts/debug_ocr.py test.pdf --no-crop
```

输出示例：
```
════════════════════════════════════════════════════
  🔍 Nexus Core OCR 诊断工具
  PDF: 程序员.pdf | 模型: deepseek-ocr
════════════════════════════════════════════════════

  PDF 总页数: 2

──────────────────────────────────────────────────
  📄 第 1/2 页
──────────────────────────────────────────────────
  [步骤 1] 检查嵌入式文本层...
  ✅ 存在嵌入文本 (长度: 856 字符)

  [步骤 2] 整页 OCR (scale=2.0)...
  目标: P1 整页 | 尺寸: 1192x1684 | 耗时: 12.3s | 长度: 1420 字符
  内容预览: ...
```

### 其他脚本

```bash
python scripts/check_gpu.py         # 检查 GPU 是否可用
python scripts/download_models.py   # 下载 BGE 向量模型
python scripts/download_qwen.py     # 下载 Qwen 决策模型
```

---

## 五、API 接口速查

### 主网关 (8000)

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/v1/session` | 创建临时浏览器会话 |
| `POST` | `/api/v1/session/{session_id}/heartbeat` | 续期并取消待清理状态 |
| `POST` | `/api/v1/session/{session_id}/release` | 页面关闭时登记延迟清理 |
| `POST` | `/api/v1/task/submit` | 提交评估任务 |
| `GET` | `/api/v1/task/stream/{task_id}` | SSE 流式获取进度 |
| `GET` | `/api/v1/task/result/{task_id}` | 获取最终结果 |
| `GET` | `/api/v1/task/{task_id}` | 获取任务状态 |
| `POST` | `/api/v1/task/{task_id}/cancel` | 取消排队或运行中的任务 |
| `POST` | `/api/v1/task/retry/{task_id}` | 重试允许重试的失败任务 |
| `POST` | `/api/v1/database/upload` | 批量上传简历 PDF |
| `GET` | `/api/v1/database/batch/{batch_id}` | 获取入库批次状态 |
| `GET` | `/api/v1/database/resumes` | 列出已入库简历 |
| `DELETE` | `/api/v1/database/resume/{resume_id}` | 删除 PDF、向量及关联元数据 |

任务和数据库接口必须携带 `X-Resume-Session-ID`。SSE 因浏览器
`EventSource` 无法设置自定义请求头，使用 `session_id` 查询参数。前端将
会话 ID 保存于 `sessionStorage`：刷新继续使用，关闭标签页后由 release
接口和 30 分钟无活动超时共同保证清理。

### S2 视觉引擎 (8002)

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/v1/extract_resume` | 图片路径 → OCR 文本 |

### S3 决策大脑 (8001)

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/v1/evaluate` | JD + 简历文本 → 评估 JSON |

### 快速测试

```bash
# 提交任务
curl -X POST http://localhost:8000/api/v1/task/submit \
  -H "Content-Type: application/json" \
  -d '{"jd_text": "后端工程师，精通Python", "target_count": 5}'

# 查询结果（替换 TASK_ID）
curl http://localhost:8000/api/v1/task/result/TASK_ID

# 直接测 S3
curl -X POST http://localhost:8001/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{"jd_text": "后端工程师", "resume_text": "张三，3年Python后端..."}'
```

---

## 六、日志与调试

### 6.1 日志文件位置

```
logs/
├── api.log                   # 主网关日志
├── s2_router.log             # S2 路由层日志
├── s2_inference.log          # S2 Ollama 推理日志
├── s3.log                    # S3 决策日志
├── gateway_latest.log -> ... # 最新主网关日志（软链接）
├── s2_vision_latest.log -> ...
└── s3_decision_latest.log -> ...
```

### 6.2 实时查看日志

```bash
# 查看所有日志（推荐开发时使用）
tail -f logs/api.log logs/s2_router.log logs/s3.log

# 只看某个引擎
tail -f logs/s3.log

# 带过滤
tail -f logs/api.log | grep "ERROR"
```

### 6.3 日志级别

所有 Python 日志使用 `src/utils/logger.py` 的 `setup_logger`，默认级别为 `INFO`。  
要开启 DEBUG 级别，在代码中临时修改：

```python
logger.setLevel(logging.DEBUG)
```

### 6.4 调试技巧

- **OCR 质量差**：用 `python scripts/debug_ocr.py <pdf>` 诊断，调整 `DEFAULT_SCALE` 或条带切割参数
- **S3 输出 JSON 解析失败**：查看 `logs/s3.log`，搜索 "原始输出" 查看模型原始返回
- **向量召回不准**：运行 `python src/stage1_recall/pipeline_demo.py` 做交互式检索测试
- **端口被占用**：`fuser 8000/tcp` 查看占用进程，或用 `bash scripts/stop_engines.sh --force` 清理

---

## 七、测试指南

### 7.1 当前可用的测试

```bash
# S1 端到端交互测试（需要先上传简历）
python src/stage1_recall/pipeline_demo.py

# 直接测试 Ollama OCR（需要一张测试图片）
python test_api.py

# GPU 环境检测
python scripts/check_gpu.py
```

### 7.2 建议补充的测试

- [ ] S3 API 单元测试（Mock Ollama 响应）
- [ ] FAISS 索引构建/搜索正确性测试
- [ ] Pipeline 端到端集成测试（用固定简历库 + 固定 JD）
- [ ] Pydantic 类型护盾边界测试（故意输入错误类型）
- [ ] SSE 流式接口超时测试

---

## 八、常见问题

### Q: 启动报 `ModuleNotFoundError: No module named 'src'`

确保环境变量设置了：
```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
```
或使用 `start_all.sh` 启动（它会自动设置）。

### Q: S2 返回 500 / OCR 推理失败

1. 检查 Ollama Docker 是否运行：`docker ps | grep ollama_s2`
2. 检查模型是否已拉取：`docker exec ollama_s2 ollama list | grep deepseek-ocr`
3. 查看推理日志：`tail -f logs/s2_inference.log`

### Q: S3 加载模型时 OOM

`system_config.yaml` 中 `stage3_decision` 设备改成 `"cpu"` 临时调试（会非常慢），或减小 `max_new_tokens`。

### Q: FAISS 检索结果为空

先确认已上传简历并入库：
```bash
curl -X POST http://localhost:8000/api/v1/database/upload \
  -F "files=@data/raw_resumes/your_resume.pdf"
```

### Q: Windows/WSL 下路径不兼容

所有脚本使用 `readlink -f $0` 动态获取绝对路径，已在 WSL 下验证通过。  
如果手动指定路径，请使用 Linux 风格（`/home/lcing/...`，不要用 `C:\...`）。

### Q: 开发模式下端口被占导致启动失败

```bash
bash scripts/stop_engines.sh --force   # 强制清空所有端口
bash scripts/start_all.sh --dev        # 重新启动
```

---

## 九、编码规范

### 日志
- 使用项目统一的 `src/utils/logger.py` 中的 `setup_logger(name, filename)`
- 每个模块有自己的 logger name 和日志文件
- 关键步骤用中文日志，方便团队排查

### 类型标注
- API 层使用 Pydantic 定义输入输出 Schema
- 核心逻辑函数使用 Python type hints

### 错误处理
- S2/S3 微服务层：返回 `{"code": 200/500, "data"/"msg": ...}`
- 主网关层：使用 `_get_fallback_data()` 兜底，保证前端不报错
- 关键边界加 Pydantic 类型清洗护盾（参考 `main.py` 中的 `int()` 强制转换）

### Git
- 基础分支：`main`
- 开发前先拉最新：`git pull`
- 提交信息用中文描述改动

---

> 📝 **最后更新**: 2026-06-02  
> ✉️ **问题反馈**: lching8060@gmail.com
