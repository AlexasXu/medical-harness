# Harness Agent运行说明

本项目由一个Python Harness编排多个模型任务。模型路由、检索、画像写回和计划审核是明确的代码流程；没有常驻的多Agent通信集群，也不需要单独启动Model Router。

```text
一人一份档案
    ↓ build_initial_cga.py
CGA + 生活画像 + raw_events + 情景记忆
    ├─ 居民问答：search_agent.py → user/knowledge工具 → 回答与Guardrail
    ├─ 随访更新：ingest_event.py → CGA/生活画像增量
    ├─ 风险筛查：screening_tools.py → 适用性/缺失项/规则计算
    └─ 计划起草：plan_review.py → 循证检索 → draft → 医生确认 → confirmed
所有模型任务 → LLMClient → ModelRouter → 路由/调用/失败/结果轨迹
```

## 对话与工具

居民对话由 `harness_loop.py` 和Streamlit共用 `search_agent.answer_with_search_tools()`。
模型接收CGA、生活画像有效值、已保存风险结果和当前confirmed计划；可直接回答，也可调用
`search_health_context`。工具只允许 `domain=user` 或 `knowledge`，每轮最多3次调用。
Python校验参数并把结果作为tool消息返回。端点不支持原生工具时退回JSON检索规划器。

启用 `MEDICAL_API_ENABLED=1` 后，应用通过本地配置绑定居民身份和只读接口。七项工具覆盖就诊、病历详情、体征、检验、用药、随访与评估。请求失败与空记录分别返回，覆盖范围不完整时会返回对应状态。原生工具调用和 JSON 兼容路径都可执行。 [接口配置说明](../README.md#配置远程模型和档案接口)

风险筛查目前是单独的Python Tool/CLI/页面能力，未加入对话的function calling列表。
CDRS、GC-RSS和结直肠癌问卷由确定性代码执行；China-PAR仍是公式待验证占位。
模型可以解释已保存结果，但不能自行补全规则或未知输入。

## 记忆与更新

CGA按领域保存时间快照；生活画像按来源权威度和时间选有效值；原始事件保持来源；
episodic memory使用JSONL元数据和FAISS索引。对话CLI会在保存/结束时调用写回；
Web问答本身没有复用全部CLI会话结束写回动作。随访录入独立触发画像增量。
Web消息已按居民隔离；在线接口的只读查询不会自动把源数据写成新的CGA或已确认计划。

## 计划与审核

计划生成先进行患者/医学知识检索，再生成结构化章节草稿。医生修改时在同一轮次叠版本；
确认后旧版本被替代。居民对话只注入confirmed计划，不能把未审核草稿当执行依据。

## 路由与轨迹

`config/model_routes.json`通过task_type选择模型和参数。每次调用记录
`model_route_decision → model_attempt → model_run`，对话/随访/计划等由episode关联。
这些轨迹可用于离线评测、错误归因和后续训练数据筛选；当前没有自动上线新模型或自动修改医学规则的自进化循环。

工具执行另记录`agent_tool_catalog → agent_tool_call → agent_tool_result`，包括工具定义、参数、
提供方call ID、唯一span ID、决策model_run_id、返回内容、执行状态及耗时。原生调用和JSON兼容路径
均覆盖，未知工具、参数错误、接口失败和超限也记录，不将失败当作“没有记录”。
居民仿真在`trajectories.jsonl`中汇总tool_requests/tool_executions，并在每条Agent回复保留
agent_messages（含assistant/tool协议）和工具定义；这些内部内容不会泄漏给模拟用户角色。

## 服务器规模运行

`scripts/run_server_batch.py`按不同患者最多5并行，单患者阶段顺序执行，完整上下文、
不额外合并健康问题。文件锁保护批处理患者目录，检查点支持成功阶段跳过。
用 `python scripts/run_server_batch.py --help` 查看目录、阶段及断点续跑参数。
