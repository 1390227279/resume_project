# 第四批修复验收

范围为M11上传响应丢失恢复与O5结果顶层校验。不改变模型、评分规则、UI设计、Stage1、数据集或依赖。不启动服务/模型，不删除历史数据，不推送Git。持久化全链路、性能与默认绑定配置仍待下一批。

## 原子步骤与精确验收

1. 后端上传请求归属：修改服务器 `src/api/upload_v2.py`、`src/api/main.py`，新增 `tests/test_upload_request_recovery.py`。通过能力 `upload_request_recovery_supported=true` 声明支持可选 `X-Upload-Request-ID`（32位小写十六进制）。受理时在首个await前绑定当前会话与批次，在读取文件前严格持久化请求编号。相同会话重复编号409拒绝，不新建批次/不重复入库；不同会话互不影响。新增只读GET `/database/upload-request/{request_id}`，返回本会话对应完整批次；无有效会话401，非法编号422，不存在或其他会话404 `UPLOAD_REQUEST_NOT_FOUND`。接收失败保留明确failed的请求记录，服务重启后仍能查到已持久化编号对应的中断批次；未发送编号的旧客户端行为不变。该映射沿用既有运行状态保留上限，不承诺永久历史。404不证明上传未接收（请求体可能尚未解析或记录已过保留期）。
2. 前端只读恢复：修改 `src/api/database.ts`、`src/stores/upload.ts`、`src/types/api.ts`、`src/components/upload/ResumeUpload.vue`、`src/utils/errors.ts` 及对应新增测试。支持能力存在时，在POST前生成并保存请求编号，仅增加该头，不重发POST。POST超时/断网仍保持选择锁定；刷新可恢复不确定状态并通过GET找回批次，成功恢复再使用原轮询。404/网络错误保留不确定状态及编号，不宣称未接收或解锁重传。旧服务缺能力时不调用新接口，但刷新也保留不确定状态并明确恢复限制。正常受理或明确拒绝后清除请求标记；清空/过期仅删除本会话标记。迟到GET受代际/abort隔离，不能复活旧批次。
3. 结果顶层校验：修改 `src/utils/candidate.ts`、`src/api/tasks.ts`，新增测试。非对象/缺失或非数组top_candidates必须拒绝，不伪装成功空列表；真实接口调用还要求task_id与请求ID相同、status=succeeded。保留已有内部辅助调用省略可选上下文字段的兼容性，不弱化既有候选人分数测试。合法成功空数组仍接受；六维、projects、rank原样保留。

## 验证与状态

逐项定向测试通过后原子提交。最终后端全部CPU测试、前端全部测试/lint/build，独立复核与隔离故障注入。测试使用临时文件与模拟依赖，不读取实际简历，不加载权重。

- T1：完成，32项定向测试通过。`tests/test_upload_request_recovery.py` 覆盖排队/最终成功恢复、重复提交409且不新增任务、读取前落盘与重启中断恢复、接收失败可查、严格持久化失败不调度、会话隔离、非法编号无副作用。
- T2：待完成。
- T3：待完成。
