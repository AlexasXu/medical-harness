# 医养harness

把纵向健康档案转换成可追溯的画像和事件，再用同一套 Harness 运行档案问答、随访更新、方案审核和居民模拟。每次检索、模型调用和工具执行都能关联到同一段轨迹，便于回放和评测。

这是一个本地研究原型，公开示例使用合成居民。管理方案进入草稿版本，经过人工确认后才成为当前方案。结构化筛查和预测模块用于验证流程，临床应用需要独立验证。

## 五分钟离线演示

建议使用 Python 3.11。`mock` 负责生成测试输出，`hash` 向量负责验证检索链路，无需配置远程服务。

```bash
git clone https://github.com/AlexasXu/medical-harness.git
cd medical-harness
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/init_demo.py
python harness_loop.py --patient demo-resident --llm mock --embedder hash --no-writeback
```

输入 `查找居家血压记录` 可触发演示问答，输入 `/end` 结束。病例写在 `patient_data/demo-resident/`，会话轨迹在其 `trajectory/` 下。

也可以用同一个合成病例运行离线模拟，查看开场问题、回复和工具轨迹。

```bash
python scripts/simulate_resident.py --mode dialogue --patient demo-resident \
  --llm mock --embedder hash --count 1 --max-turns 2
```

运行产物位于 `simulation_data/resident_runs/`。要打开本地工作台，可以运行 `python -m streamlit run streamlit_app.py --server.address=127.0.0.1`，然后选择 `demo-resident` 和 `mock`。工作台的问答、随访和方案草稿会使用本地 Hash 向量及模拟模型。Mock 轨迹中的模型端点字段为空。

## 导入长期档案

有多年的体征、化验、用药或随访记录时，可以先离线校验，再建立每位居民的时间线和本地索引。下面用合成档案查询 2019 年的血压记录。导入和检索都无需配置模型服务。

```bash
python scripts/import_longitudinal.py examples/longitudinal.csv --dry-run
python scripts/import_longitudinal.py examples/longitudinal.csv --data-dir data/longitudinal
python scripts/search_history.py 血压 --patient sample-resident-a \
  --data-dir data/longitudinal --start-date 2019-01-01 --end-date 2019-12-31
```

- CSV 使用 UTF-8，每行一条事件。必需列为 `patient_id`、`occurred_at`、`event_type`、`raw`，可选列为 `event_id`、`summary`、`category`。日期支持 `YYYY-MM-DD` 和 ISO 日期时间，事件类型可用 `vital`、`lab`、`medication`、`followup` 等。 [合成 CSV](examples/longitudinal.csv)
- 同一入口也接收 FHIR R4 Bundle、NDJSON 文件或 Bulk 目录，以及单患者 `harness-ehr-v1` JSON。预检汇报各居民的年份分布和时间跨度，FHIR 输入还会汇报跳过的资源。另有 `scripts/import_fhir_bulk.py` 可导出标准病例 JSON，供 `scripts/run_server_batch.py --raw-dir` 批处理。
- 导入时指定一个新目录。事件按时间排序并按居民分开保存。搜索按原始记录日期筛选，包含区间端点，再在区间内按相关性取结果。结果的 `source` 指向居民目录下的 `raw_events/` 文件，可以回看 CSV 或标准病例的原文、CSV 行号或 FHIR 资源标识。Hash 索引基于事件摘要与原文片段。

离线导入创建基础档案和事件索引。需要生成 CGA 评估画像时，可单独运行 `build_initial_cga.py` 并配置模型。

## 实现入口

| 能力 | 入口 |
| --- | --- |
| FHIR R4 Bundle 和 Bulk NDJSON 适配 | `adapters/fhir_r4.py`、`scripts/import_fhir_bulk.py` |
| 跨年档案离线导入和按日期检索 | `scripts/import_longitudinal.py`、`scripts/search_history.py` |
| CGA、生活画像和情景记忆 | `build_initial_cga.py`、`ingest_event.py`、`memory_store.py` |
| 证据检索、模型路由与追踪 | `search_tool.py`、`search_agent.py`、`model_router.py`、`trajectory/` |
| 筛查规则与方案版本审核 | `screening_tools.py`、`plan_review.py` |
| 双角色居民模拟和场景校验 | `simulation/`、`scripts/simulate_resident.py` |
| 临床摘要评测和指标预测 | `adapters/mimic_summary.py`、`scripts/evaluate_mimic_summary.py`、`forecasting/` |

[Harness 调用链与轨迹设计](docs/AGENT_ARCHITECTURE.md)

## 配置远程模型和档案接口

使用自己获准接入的 OpenAI 兼容模型时，通过环境变量设置 `LLM_API_URL`、`LLM_API_KEY` 和 `LLM_MODEL`。可通过 [模型路由表](config/model_routes.json) 查看各任务的参数和备用模型。使用 `--embedder compatible` 时，还需设置 `EMBEDDING_API_URL`、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL` 和正确的 `EMBEDDING_DIM`。

在线档案工具需要显式开启 `MEDICAL_API_ENABLED=1`，并设置 `MEDICAL_API_BASE_URL`、`MEDICAL_API_ENDPOINTS_FILE` 和 `MEDICAL_API_PATIENT_MAP_FILE`。将正式配置保存在 `config/local/`，鉴权令牌用 `MEDICAL_API_BEARER_TOKEN` 提供。工具只查询当前绑定居民，并按源码中的参数和响应字段接入上游。 [接口结构示例](config/medical_api_endpoints.example.json) · [居民映射示例](config/medical_api_patients.example.json)

模型轨迹可以保存输入和输出，实际档案接入前可设置 `TRAJECTORY_STORE_CONTENT=0`，让模型轨迹保留长度和摘要哈希。真实档案、工具响应、索引和运行结果应保存在本地数据目录。

## 测试与预测实验

核心测试覆盖 FHIR 适配、引用溯源、患者隔离、工具调用、路由和模拟。可用标准库运行测试。预测相关用例需要额外安装 Torch 和 DuckDB。

```bash
python scripts/server_preflight.py --offline --embedder hash
python -m unittest discover -s tests

# 可选预测实验
python -m pip install -r requirements-forecast.txt
python scripts/run_mimic_forecast.py --help
```

预测和摘要基准由使用者单独准备获准使用的数据。公开仓库收录适配、训练、评测代码与合成演示，不携带真实档案、模型权重或原实验运行产物。
