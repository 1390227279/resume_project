# 第四批修复验收

范围为M11上传响应丢失恢复与O5结果顶层校验。不改变模型、评分规则、UI设计、Stage1、数据集或依赖。不启动服务/模型，不删除历史数据，不推送Git。持久化全链路、性能与默认绑定配置仍待下一批。

## 原子步骤与精确验收

1. 后端上传请求归属：修改服务器 `src/api/upload_v2.py`、`src/api/main.py`，新增 `tests/test_upload_request_recovery.py`。通过能力 `upload_request_recovery_supported=true` 声明支持可选 `X-Upload-Request-ID`（32位小写十六进制）。受理时在首个await前绑定当前会话与批次，在读取文件前严格持久化请求编号。相同会话重复编号409拒绝，不新建批次/不重复入库；不同会话互不影响。新增只读GET `/database/upload-request/{request_id}`，返回本会话对应完整批次；无有效会话401，非法编号422，不存在或其他会话404 `UPLOAD_REQUEST_NOT_FOUND`。接收失败保留明确failed的请求记录，服务重启后仍能查到已持久化编号对应的中断批次；未发送编号的旧客户端行为不变。该映射沿用既有运行状态保留上限，不承诺永久历史。404不证明上传未接收（请求体可能尚未解析或记录已过保留期）。
2. 前端只读恢复：修改 `src/api/database.ts`、`src/stores/upload.ts`、`src/types/api.ts`、`src/components/upload/ResumeUpload.vue`、`src/utils/errors.ts` 及对应新增测试。支持能力存在时，在POST前生成并保存请求编号，仅增加该头，不重发POST。POST超时/断网仍保持选择锁定；刷新可恢复不确定状态并通过GET找回批次，成功恢复再使用原轮询。404/网络错误保留不确定状态及编号，不宣称未接收或解锁重传。旧服务缺能力时不调用新接口，但刷新也保留不确定状态并明确恢复限制。正常受理或明确拒绝后清除请求标记；清空/过期仅删除本会话标记。迟到GET受代际/abort隔离，不能复活旧批次。
3. 结果顶层校验：修改 `src/utils/candidate.ts`、`src/api/tasks.ts`，新增测试。非对象/缺失或非数组top_candidates必须拒绝，不伪装成功空列表；真实接口调用还要求task_id与请求ID相同、status=succeeded。保留已有内部辅助调用省略可选上下文字段的兼容性，不弱化既有候选人分数测试。合法成功空数组仍接受；六维、projects、rank原样保留。

## 验证与状态

逐项定向测试通过后原子提交。最终后端全部CPU测试、前端全部测试/lint/build，独立复核与隔离故障注入。测试使用临时文件与模拟依赖，不读取实际简历，不加载权重。

- T1：完成，32项定向测试通过。`tests/test_upload_request_recovery.py` 覆盖排队/最终成功恢复、重复提交409且不新增任务、读取前落盘与重启中断恢复、接收失败可查、严格持久化失败不调度、会话隔离、非法编号无副作用。
- T2：完成，37项定向测试与生产构建通过。新增API连线测试验证请求头及GET路径；新增store/组件恢复测试验证POST前保存、刷新找回、404/断网不解锁、旧服务兼容、正常/拒绝清标记及清空后迟到GET无效。旧上传轮询与会话清空测试保持通过。
- T3：完成，14项结果校验定向测试通过。新增API边界测试拒绝非对象/缺少候选数组、错误任务ID、非成功及缺失成功状态；合法成功空数组接受；既有projects/rank/分数测试保持通过。

## 作者门禁与验收证据

服务器260项测试及2项子测试通过（基线252+2）；前端100项测试通过（基线82），lint/build通过。未删除、弱化或跳过旧断言，只有原有4条后端依赖弃用警告。独立复核结果另存验证报告。

| 验收 | 测试与具体结果（反向亦为新增用例的范围依据） |
|---|---|
| T1接收/成功/重复编号 | `tests/test_upload_request_recovery.py:test_lookup_recovers_accepted_request_and_duplicate_post_is_not_rescheduled` 断言202→查询queued→最终succeeded=1、重复409、任务数0、只有1份正式文件 |
| T1持久化与重启 | 同文件 `test_request_binding_is_durable_before_read_and_survives_restart` 断言首个read前磁盘token/owner、在途running、恢复后failed+SERVICE_RESTARTED且编号仍在 |
| T1拒绝/磁盘失败/隔离 | 同文件对应其余6项用例断言failed可查、strict保存失败不调度且无正式文件、401/422/404类型精确、同编号不同会话可受理 |
| T2发送和GET连线 | `src/api/database-recovery.test.ts:18` 请求头；`:24` GET路径/AbortSignal；`:27` POST仅1次 |
| T2刷新恢复 | `src/stores/upload-recovery.test.ts:48` POST前已存编号；`:64` 无额外POST；`:66–68` batchReady且不确定标记清除 |
| T2查不到/断网 | 同文件`:86–91` uncertain=true、选择锁、无批次、编号仍存、无POST、可见禁止重传提示 |
| T2清空隔离/旧服务/明确结果 | 同文件`:111–115` 迟到GET不能恢复旧批次、只删本会话标记；`:128–132` 旧服务不调用恢复接口且保留不确定；`:139–145` 明确拒绝/正常受理后清标记 |
| T3顶层/上下文/空结果 | `src/api/task-result-contract.test.ts:15` 畸形载荷抛错；`:27` 错误任务或状态拒绝为TASK_RESULT_INVALID；`:44` 合法空结果准确保留ID、成功状态及summary |

边界：在HTTP请求体尚未解析、服务不支持恢复、历史记录超出既有保留上限时，查询可能仍为404。系统不把404解释为未接收，也不自动解锁重传；可继续查询或由用户明确确认清空后开始新批次。服务端启动恢复中断批次是明确失败，不自动重跑索引或模型。

## 最终验收

前端代码 `3b73d84`、后端代码 `8cd8759` 独立复核PASS：前端100测试、lint/build；后端260测试及2子测试，7类隔离故障全部被检出。另有HTTP/前端补充证人验证实际路由、CORS、鉴权、Axios边界及queued恢复，不计入正式测试总数。详细证据见 `.specs/features/audit-fourth-repairs/validation.md`。没有真实模型UAT或服务部署。

验证副本已恢复原代码，但收尾删除被执行器拦截，保留在 `D:\resume-parser\_work\verify-fourth-sensor-20261029` 与服务器 `/tmp/verify-fourth-gSJHNB`；前端副本的node_modules是指向真实依赖的junction，不可用会跟随链接的清理方式递归删除。没有删除实际依赖，不把保留副本误写成已清理。
