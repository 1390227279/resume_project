# 简历结构化与筛选系统开发手册

部署和模型资产准备见 [部署与迁移](docs/deployment.md)。本文替代2026-06-02版的双卡、Ollama、条带OCR、跳过检查启动与开发热重载说明。历史研究脚本不作为正式部署入口。

## 1. 正式系统

| 组件 | 位置/端口 | 职责 |
|---|---|---|
| 正式前端 | Windows `D:\resume-parser\code\frontend-next` | 上传、英文JD、SSE、详情、CSV、会话清空 |
| 网关/Stage1 | `/root/resume`，8000 | PyMuPDF文字层、CPU BGE/FAISS、队列、会话和结果 |
| V3 OCR | 127.0.0.1:8002 | DeepSeek-OCR与冻结V3 Adapter，图片到五区JSON |
| Qwen评分 | 127.0.0.1:8001 | 本地Qwen7B与评分Adapter，六维评分与英文解释 |

正式入口只使用一张物理GPU，默认GPU1。两个模型服务共享这张卡，进程内看到cuda:0；Stage1与FAISS在CPU。进程内cuda:0不等于物理卡0。

流程：图片/PDF/ZIP上传与校验 → 原生文本Top25及无文字层图片旁路 → PDF各页拼为一张完整长图 → V3 JSON提取及既有修复/规范化/短Prompt重试 → 必要时原文兜底 → Qwen评分 → 排名后截取展示人数。

Top25是文本召回数，旁路额外进入，不是所有上传人的最优排名保证。最终展示1–25人、默认5，与召回数分开。五区为basics/work/education/projects/skills；评分保留overall_score及technical、experience、education、communication、leadership、stability六维。pros/cons/advice为英文。不要改成四维、把失败填0或让前端重算总分。

### 配置与权重

- OCR配置在 `src/stage2_vision/router.py`；`RESUME_OCR_ADAPTER`可明确覆盖，源码默认V3-3000 epoch2。
- 评分配置在 `src/stage3_decision/decision_agent.py`；`RESUME_QWEN_ADAPTER`可明确覆盖，源码默认Qwen评分V3-2500继续训练的best_adapter。
- Stage1沿用原BGE配置，正式入口强制CPU；英文Embedding基线实验不是生产配置。
- 模型、Adapter、Prompt与生成参数一起决定行为。有效环境变量与冻结发布清单需要共同核对；不要随意换Adapter、裁短输入或修改评分权重。源码已更新不代表运行中进程已加载新版本。

## 2. 启停与连接

正式入口 `scripts/start_all.sh` 转交 `scripts/start_integrated.sh`，不支持旧的开发热重载或跳过检查启动方式。启动前先检查GPU及端口，不干扰其他人的任务：

```bash
cd /root/resume
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
bash scripts/start_all.sh --help
```

仅在确认物理GPU1空闲、8000/8001/8002无冲突并获准启动后：

```bash
RESUME_GPU=1 bash scripts/start_all.sh
```

启动时会依次提示：准备启动并检查资源、检查通过后加载模型、三个服务健康检查通过。最后保留 `SYSTEM_INTEGRATION_READY GPU=1` 标记；看到加载提示不代表已就绪，不要重复启动。若失败会提示检查日志，并回收本次已启动的服务。GPU/端口/锁检查不通过则直接退出，不会结束其他任务。

```text
🚀 准备启动 Nexus Core 全链路服务（物理 GPU 1）...
   正在检查选定 GPU、服务端口和启动锁；不会停止其他任务。
[✓] 检查通过，正在加载 V3 视觉引擎和 Qwen 评分模型，请稍候...
[✓] 视觉引擎、评分模型和主网关均已通过健康检查，可以连接前端。
SYSTEM_INTEGRATION_READY GPU=1
```

入口检查选定GPU计算任务、端口和启动锁，固定单任务推理。实验室默认使用 resume_train（S2）和 resume_backend（S3 与网关）；迁移时使用 RESUME_OCR_PYTHON 和 RESUME_APP_PYTHON 指定兼容环境。

网关脚本与直接Python入口默认127.0.0.1；明确的 `RESUME_GATEWAY_HOST` 可覆盖，已有环境/`.env`若显式设为0.0.0.0仍生效。本机默认不等于账号认证或公网安全；公网发布前须另验访问控制、代理与资源限额。两个模型端口保持本机，不给浏览器直连。

Windows使用既有SSH配置LabServer；本地端口可换，但要同步前端API代理配置：

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:8000 LabServer
```

保持隧道终端运行。8000占用/被Windows保留时先查原因，不结束未知进程；更换本地端口并同步代理。前端依赖已安装时，在正式目录运行 `npm.cmd run dev:real -- --host 127.0.0.1`，以实际输出端口为准。

停止前确认没有需要保留的任务，使用仅匹配本项目PID、目录和命令身份的脚本：

```bash
cd /root/resume
bash scripts/stop_engines.sh --help
bash scripts/stop_engines.sh
```

不要按端口强杀未知进程，不用旧Docker/Ollama停止指令。普通停止后仍未结束时先查原因，不跳过检查重复启动。模型超时隔离是网关进程内状态，不能单独重启网关来绕过隔离，让旧模型继续使用图片/GPU。

## 3. 接口与生命周期

普通接口均在 `/api/v1`，通用响应有code/msg/data/request_id，错误含error.type/retryable/details。健康/能力不要求会话；业务接口用X-Resume-Session-ID，SSE使用session_id查询参数。会话编号不是用户账号或跨会话授权。

| 接口 | 作用 |
|---|---|
| GET `/system/health`、`/system/capabilities` | 健康与输入/功能限制 |
| POST `/session`、`/session/{id}/heartbeat`、`/session/{id}/release` | 创建、续期、关闭清理登记 |
| POST/GET `/session/{id}/reset` | 清空当前批次、查询清理，保留会话与模型 |
| POST `/database/upload` | 图片/PDF/ZIP，浏览器不解压 |
| GET `/database/batch/{id}`、`/database/upload-request/{request_id}` | 批次查询、丢失响应恢复 |
| GET `/database/resumes`、DELETE `/database/resume/{id}` | 当前会话有效简历与删除 |
| POST `/task/submit` | jd_text/target_count及当前简历快照 |
| GET `/task/{id}`、`/task/stream/{id}`、`/task/result/{id}` | 状态、SSE、结果 |
| GET `/resume/{id}/original` | 鉴权后返回图片/PDF，PDF兼容接口仍保留 |

取消/重试兼容API仍在，不代表应在前端加自动重跑。重连只查原任务，不创建新任务。

- 格式、大小、数量、解包与像素限制读取capabilities。ZIP成员路径仅作元数据，不作磁盘路径。
- JD trim后最多4096 UTF-8字节，不是4096词；不静默截断。组合评分超过8192 token明确报MODEL_INPUT_TOO_LONG。
- PDF默认最多12页、4000万长图像素，多页拼长图不等于batch=页数；识别质量仍需实际验收。
- 恢复能力存在时，POST前存请求编号并发X-Upload-Request-ID；超时/刷新后只GET查询，不自动重传。404可能是尚未解析请求体或记录已过保留期，不能当作未接收。继续查询或由用户明确确认清空后开始。
- 当前标签页sessionStorage保存会话与请求标记。默认60秒心跳、1800秒无活动过期、release宽限15秒、清理循环5秒。服务端清空不同于清本地选择。
- 失败与真正低分分开，部分成功照实显示失败数量。结果要求task_id匹配、status=succeeded；畸形响应不包装成成功空列表。
- CSV由浏览器按展示候选生成，保留UTF-8 BOM、转义与公式文本防护，不另调模型。

## 4. 持久化与故障

项目使用文件快照，不是关系数据库。运行/会话状态、原文件、旁路、指纹和FAISS是不同存储项。FAISS v2把向量与ID合在meta.json原子替换，兼容v1；不承诺全项目跨文件事务或物理断电一致性。

运行/会话快照保存失败会产生PERSISTENCE_UNAVAILABLE，健康503、gateway=down。新会话/任务、心跳与release不能未保存就声称成功。任务状态保存失败会明确失败并清掉拟发布结果，不发completed；成功结果/批次读取前再严格确认运行快照，鉴权仍在故障信息之前。

原清理循环重试失败快照，成功后解除对应降级，不重做OCR、评分或失败任务。存储恢复后查询原任务，不反复提交“测试恢复”，不在推理结束前删输入或索引。

模型取消最多额外等30秒，不能确认退出就运行期隔离后续模型调用、保留输入直到确认结束。网络不可达不等于模型停止。本地渲染/检索取消也须等线程退出再删目录/放锁；没有强杀卡死原生线程的能力。

历史孤立文件、人工损坏快照、跨文件事务、真实断电与公网可达性不由普通单测证明，需另行盘点和审批，不自动迁移/清扫实际简历。

## 5. 测试、日志和代码规范

明确运行CPU测试目录，避免根目录带固定路径/真实服务调用的手工脚本：

```bash
cd /root/resume
/root/miniconda3/envs/resume_backend/bin/python -m pytest tests -q
```

前端运行 `npm.cmd test`、`npm.cmd run lint`、`npm.cmd run build`。单测、ASGI与组件测试使用合成数据/替身，不等于真实GPU端到端验收。小批真实流程须另确认卡1安全空闲：上传→入库→JD→SSE→结果→刷新→原文件→CSV→会话清空。正式服务不热重载源码。

- 沿用 `src/utils/logger.py` 的统一logger/setup_logger，模块独立logger名；关键步骤可用中文。
- 启动输出：logs/gateway_integrated.log、s2_integrated.log、s3_integrated.log，PID在run/。查request_id与安全错误类型，不把简历正文、模型输入、密钥或内部路径抄进公开日志。
- API用Pydantic定义输入/输出，核心逻辑保留Python类型标注；结构合法不等于事实正确。
- 不再用空数据、空JSON或0分伪装成功。模型、存储和解析失败分别处理。
- 保留main与用户改动，代码/配置/契约/测试分项提交，私有数据和实验输出不提交；说明准确，不加工具署名，未授权不推送或部署。
- 当前行为共同核对源码、Windows self/完整系统接入契约.md和正式前端docs的补充条款。历史研究脚本和未实现设想不是上线功能。
