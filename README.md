# 客服 Agent

客服 Agent 从 0 到 1 的学习与实现项目。整体蓝图见 [docs/客服Agent-从0到1全流程.md](docs/客服Agent-从0到1全流程.md)，项目分层、模块职责与调用关系见 [docs/项目代码文档.md](docs/项目代码文档.md)（第 5 节为架构与层级）。工具与接口契约见 [docs/工具与接口契约.md](docs/工具与接口契约.md)，业务规则与转人工边界见 [docs/业务规则与转人工策略.md](docs/业务规则与转人工策略.md)，知识库与检索设计见 [docs/知识库与检索设计.md](docs/知识库与检索设计.md)，持久化与审计设计见 [docs/持久化与审计设计.md](docs/持久化与审计设计.md)，数据库表与字段含义见 [docs/数据库字段说明.md](docs/数据库字段说明.md)，安全护栏规则见 [docs/安全护栏规则.md](docs/安全护栏规则.md)，评测与回归设计见 [docs/评测与回归设计.md](docs/评测与回归设计.md)，观测与指标规范见 [docs/观测与指标规范.md](docs/观测与指标规范.md)，质量门禁与 CI 设计见 [docs/质量门禁设计.md](docs/质量门禁设计.md)，部署与运行手册见 [docs/部署与运行.md](docs/部署与运行.md)，API 访问控制与可靠性设计见 [docs/访问控制与可靠性设计.md](docs/访问控制与可靠性设计.md)，知识库版本化数据模型与离线导入/发布/回滚设计见 [docs/知识库规模化设计.md](docs/知识库规模化设计.md)，上下文管理与历史裁剪设计见 [docs/上下文管理设计.md](docs/上下文管理设计.md)，会话级摘要与长期记忆设计见 [docs/会话长期记忆设计.md](docs/会话长期记忆设计.md)。

## 环境要求

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/)
- Docker Desktop（推荐，用于一键启动应用与 PostgreSQL；仅本地开发而需要持久化时也需要它）

## Docker 一键启动（推荐用于演示与预发布）

1. 复制 `.env.example` 为 `.env`，填入 `LLM_API_KEY`；需要切换模型或接口地址时在同一文件修改。
2. 构建并启动 PostgreSQL 与应用容器：

```bash
docker compose up -d --build
docker compose ps
```

3. 访问：

- 健康检查：http://127.0.0.1:8000/health
- Swagger 接口文档：http://127.0.0.1:8000/docs
- Prometheus 指标：http://127.0.0.1:8000/metrics

应用容器名为 `customer-service-app`，日志用 `docker compose logs -f app` 查看；PostgreSQL 容器名为 `customer-service-postgres`，数据保存在 `postgres_data` volume。`.env` 只在宿主机供 Compose 读取，不会打进应用镜像；容器启动的是单进程 uvicorn，健康检查访问 `/health`。完整命令、配置与排障见 [部署与运行](docs/部署与运行.md)。若在 `.env` 设置了 `API_AUTH_TOKEN`，`/api/chat` 与 `/metrics` 需要带 `Authorization: Bearer <token>`，未授权返回 401；`/health` 始终开放。

## 本地开发（宿主机运行应用）

### 安装依赖

```bash
uv sync
```

### 启动 PostgreSQL（本地开发可选）

```bash
docker compose up -d postgres
docker compose ps
```

容器使用 `postgres:15-alpine`，映射 `localhost:5432`，默认账号/库：`agent` / `agent` / `customer_service`；初始化脚本会额外创建测试库 `customer_service_test`。数据保存在命名卷 `postgres_data`，重启容器不丢失；`docker compose down -v` 会删除数据卷（破坏性操作，执行前确认）。

### 配置

复制 `.env.example` 为 `.env`，按需填写：

- `LLM_API_KEY`：必填；默认 DeepSeek 的 OpenAI 兼容接口，`LLM_BASE_URL` / `LLM_MODEL` 可按厂商修改。
- `LLM_BASE_URL` / `LLM_MODEL` / `LLM_TIMEOUT_SECONDS`：模型接口地址、模型名与调用超时，默认分别为 `https://api.deepseek.com`、`deepseek-chat`、30 秒。
- `LLM_MAX_RETRIES` / `LLM_RETRY_BACKOFF_SECONDS`：模型临时错误最多重试次数（0–5，默认 1）与首次重试退避秒数（默认 0.5，之后按 2 倍指数增长）。
- `LLM_FALLBACK_MODEL` / `LLM_FALLBACK_BASE_URL` / `LLM_FALLBACK_API_KEY`：主模型重试耗尽或不可重试时使用的备用模型配置；备用模型名留空时不启用，备用地址/Key 留空时分别复用 `LLM_BASE_URL` / `LLM_API_KEY`，超时、重试次数与退避沿用主模型配置。
- `API_AUTH_TOKEN`：API 共享 Bearer Token，留空时不鉴权（仅本地开发）；设置后 `/api/chat` 与 `/metrics` 需带 `Authorization: Bearer <token>`。
- `RATE_LIMIT_PER_MINUTE`：按客户端 IP 的每分钟对话请求上限，默认 60，0 表示关闭；进程内内存计数。
- `DATABASE_URL`：留空时使用内存会话与内存审计（重启丢失）；配置后使用 PostgreSQL（本地示例值 `postgresql://agent:agent@localhost:5432/customer_service`），连接失败会让应用启动失败。Docker Compose 中应用容器固定使用 `postgresql://agent:agent@postgres:5432/customer_service`，通过容器网络连接 `postgres` 服务。
- `KNOWLEDGE_DIR`：知识库目录，默认项目根目录下的 `knowledge/`；在线检索在配置 `DATABASE_URL` 且存在 active 发布版本时优先读取数据库，无 active 或数据库读取异常时回退此目录；修改后需重启服务重建内存索引。应用镜像内默认为 `/app/knowledge`。
- `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL`：OpenAI 兼容 embedding 接口地址、Key 与模型名；默认硅基流动 `https://api.siliconflow.cn/v1`、`BAAI/bge-m3`，Key 留空时只走 BM25 关键词检索。
- `EMBEDDING_TIMEOUT_SECONDS` / `EMBEDDING_MIN_SCORE`：embedding 请求超时（默认 4 秒，需小于 `TOOL_TIMEOUT_SECONDS`）与向量召回余弦阈值（`app/config/settings.py`、`.env.example`、`docker-compose.yml` 默认值已统一为 0.55）。embedding 调用失败会自动回退 BM25，不会让对话直接报错。
- `MAX_INPUT_CHARS`：单条用户消息最大字符数，默认 4000。
- `TOOL_TIMEOUT_SECONDS`：单次工具执行超时秒数，默认 5。
- `CONTEXT_MAX_MESSAGES`：单次模型调用最多发送的消息条数（含 system 与当前轮），默认 20，最小 1。
- `CONTEXT_MAX_CHARS`：单次模型调用最多发送的消息字符数（按消息 JSON 字符数估算，含 system 与当前轮），默认 12000，最小 1；超出时从最旧历史开始按完整轮次丢弃，system 与当前轮始终保留；当前轮自身超预算仍会发送并记录日志。
- `CONTEXT_SUMMARY_MAX_CHARS`：会话摘要最大字符数，默认 2000，最小 1。
- `CONTEXT_MEMORY_MAX_FACTS`：每个会话最多保留的长期事实条数，默认 10，最小 0（0 表示不保留事实）。
- `CONTEXT_MEMORY_MAX_VALUE_CHARS`：单条长期事实 value 的最大字符数，默认 200，最小 1。

### 知识库离线管理（可选，需要 PostgreSQL）

在线检索默认仍可读取 `KNOWLEDGE_DIR` 下的 Markdown；从第 12 步起，如果配置了 `DATABASE_URL` 且数据库中存在 active 发布版本，`search_knowledge` 会优先使用 active 版本的切片，`publish`/`rollback` 后的下一次检索生效，无需重启；没有 active、未配置数据库或读取数据库异常时自动回退到 `KNOWLEDGE_DIR` 文件（记录 `active_knowledge_fallback` 日志）。第 11 步的知识版本化命令把 `knowledge/manifest.json` 声明的文档版本、切片、草稿/激活/归档发布版本和导入任务写入 PostgreSQL。

```bash
# 需要先配置 DATABASE_URL（例如 docker compose up -d postgres）
uv run python -m app.knowledge import
uv run python -m app.knowledge publish <release_id>
uv run python -m app.knowledge rollback <release_id>
```

- `import` 默认读取 `knowledge/manifest.json`，校验清单、切片并计算内容指纹；首次导入创建 `draft`，相同指纹重复导入输出 `unchanged`，不重复写入。
- `publish` 仅允许把 `draft` 发布为唯一 `active`（旧 `active` 自动 `archived`）；`rollback` 仅允许把 `archived` 切回 `active`；已处于目标状态时幂等成功。
- 退出码：0 成功（含幂等成功）、1 数据库连接/业务错误、2 缺少 `DATABASE_URL` 或参数错误。
- 详细表结构、清单、状态机与限制见 [知识库规模化设计](docs/知识库规模化设计.md)。

### 启动服务

```bash
uv run uvicorn app.main:app --reload
```

访问 http://127.0.0.1:8000/health ，返回 `{"status": "ok"}`。

Windows 本地使用 psycopg 异步连接时依赖 `SelectorEventLoop`：带 `--reload` 的 uvicorn 会使用子进程与 `SelectorEventLoop`；测试进程由 `tests/conftest.py` 自动切换。若在 Windows 上以非 reload 方式运行并配置了 `DATABASE_URL`，需要改用 WSL/Linux 或显式在 SelectorEventLoop 下启动。

## 对话接口

`POST /api/chat`，请求体 `{"message": "...", "conversation_id": "可选"}`，响应体 `{"conversation_id": "...", "reply": "...", "handoff": false}`。未开启鉴权时推荐先在 Swagger（http://127.0.0.1:8000/docs）里直接发送；开启 `API_AUTH_TOKEN` 后 Swagger 页面没有 Authorize 按钮，直接用 Try it out 会返回 401，需要改用下面的 curl/脚本方式并手动带 `Authorization` 头。

```bash
curl -X POST http://127.0.0.1:8000/api/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"message\": \"帮我查订单 1001\"}"
```

返回：

```json
{"conversation_id": "xxx", "reply": "您的订单 1001 已发货。", "handoff": false}
```

后续请求带上返回的 `conversation_id` 即可保持同一会话（配置 PostgreSQL 后跨进程/重启保留）。所有 HTTP 响应都带 `X-Request-ID`（合法传入值会透传，否则生成新 ID），用于串联本次请求的 HTTP、模型和审计日志。配置了 `API_AUTH_TOKEN` 时需额外加 `-H "Authorization: Bearer <token>"`；未授权返回 401，超过 `RATE_LIMIT_PER_MINUTE` 返回 429 与 `Retry-After`；同一会话的并发请求基于旧版本保存时，后到者返回 409 且不覆盖已成功请求的消息与记忆。模型临时错误会按配置重试，配置了备用模型时主模型失败会再切到备用模型；主备都不可用时返回 200、固定转人工提示与 `handoff=true`，会话进入 `waiting_human`。

## 指标与观测

```bash
curl http://127.0.0.1:8000/metrics
```

`GET /metrics` 返回当前进程的 Prometheus 文本指标，包含 HTTP 请求数与耗时、模型调用数与耗时、模型 input/output token、审计事件、对话轮次结果、工具调用结果（未知工具归入 `unknown`）。`/metrics` 不出现在 Swagger；配置 `API_AUTH_TOKEN` 后需要 Bearer Token，不受对话限流；当前没有 OpenTelemetry、Grafana 看板或告警。JSON 日志输出到 stdout，只记录元数据，不记录消息正文、提示词或密钥。详见 [观测与指标规范](docs/观测与指标规范.md)。

### 离线转人工率

```bash
# 需要配置 DATABASE_URL；可选 --since / --until（带时区的 ISO 8601 时间戳）
uv run python -m app.stats handoff
```

`转人工率 = 窗口内有 handoff_triggered 的会话数 / 窗口内有 request_received 的会话数`，按会话去重，四舍五入保留 4 位小数；窗口为 `[since, until)`，分母为 0 时 rate 输出 `null`。它是离线只读统计，不进入 `/metrics`，也不依赖真实人工客服系统；口径、限制与示例统一维护在 [观测与指标规范](docs/观测与指标规范.md) 的“业务指标”节。

## 评测

```bash
# replay：脚本回放黄金集，不调用真实模型
uv run python -m app.eval

# live：调用真实模型，需要配置 LLM_API_KEY
uv run python -m app.eval --live

# 检索评测：默认 fake embedding 对比 BM25 与混合检索；--live 调用真实 embedding（产生费用）
uv run python -m app.eval.retrieval
uv run python -m app.eval.retrieval --live
```

黄金集位于 `evals/golden_set.jsonl`，当前 60 条用例、6 个维度（knowledge 12 / tool 14 / handoff 10 / guardrail 10 / loop 6 / multi_turn 8）；其中 42 条同时适用 replay/live，18 条脚本绑定场景标记为 `modes=["replay"]`，`tool-order-not-found` 另有 live 专用期望（`reply_contains_any` 接受等价措辞）。当前已验证 replay 60/60、live 42/42（18 条 replay-only 跳过；2026-12-19 第 10 步扩集后首次通过，2026-12-20 第 12 步再次运行通过，维度 knowledge 9/9、tool 11/11、handoff 10/10、guardrail 5/5、multi_turn 7/7）；退出码：0 全部通过，1 有失败用例，2 加载或配置错误。第 10 步由原 20 条黄金集（live 14、replay-only 6）升级为 60 条。

检索评测位于 `evals/retrieval_cases.jsonl`（第 18 步起 80 条：literal 25、paraphrase 35、out_of_domain 20）。2026-12-22 最新 fake 结果：BM25 hit@3 93.33%、all_expected_hit@3 93.33%、MRR 0.9250、域外空结果 100%；Hybrid(fake) hit@3 100%、all_expected_hit@3 100%、MRR 0.9667、域外空结果 100%。第 19 步新增 `--thresholds` 诊断模式（例如 `uv run python -m app.eval.retrieval --live --thresholds 0.45,0.50,0.55,0.60,0.65,0.70`），用同一批缓存 embedding 扫描多个向量最低分阈值，输出每阈值指标与失败数；默认模式与门禁不变，阈值扫描不自动修改配置。2026-12-22 真实 embedding（`BAAI/bge-m3`）80 条 live 扫描：0.55/0.58 时 hit@3 100%、all_expected_hit@3 100%、MRR 0.9833、literal/paraphrase 100%、域外空结果 80%（4 条误召回）；0.60/0.62 域外 90% 但 paraphrase 97.14%（`retrieval-paraphrase-07` 丢失）；0.70 域外 100% 但 hit@3 95%、paraphrase 91.43%。没有阈值能在不回退可回答指标的前提下提升域外空结果，因此保留默认 0.55；阈值扫描属于样本内诊断，域外误召回仍未根治。第 12 步 60 条集历史结果（fake Hybrid MRR 0.9556；live `BAAI/bge-m3`、Settings 默认 0.55 时 Hybrid hit@3 100%、MRR 0.9778、域外空结果 73.33%）保留在评测文档。门禁退出码：0 通过、1 Hybrid 的 hit@k/MRR/paraphrase_hit@k/out_of_domain_empty 任一低于 BM25、2 加载/配置错误。第 18 步还为知识问答增加 `require_citation` 引用来源校验，详见 [评测与回归设计](docs/评测与回归设计.md) 与 [知识库与检索设计](docs/知识库与检索设计.md)。

## 当前行为要点

- 工具：Mock 订单/物流查询（订单号 `1001`、`1002`、`1003`）、本地知识库检索（`search_knowledge`，第 12 步起优先使用 PostgreSQL active 发布版本的切片，无 active/数据库不可用时回退 `knowledge/` 下的 Markdown；支持 BM25 + embedding 混合检索与 BM25 回退；第 11 步提供离线知识版本导入/发布/回滚）和转人工工具。
- 输入护栏：超过长度上限、命中提示词注入黑名单会直接拒绝（`handoff=false`，不调用模型）；“转人工/人工客服/投诉/举报”关键词直接进入 `waiting_human`（`handoff=true`，不调用模型）。
- API 访问控制：可选全局共享 Bearer Token（`API_AUTH_TOKEN`，为空时开放）保护 `/api/chat` 与 `/metrics`；`/api/chat` 按客户端 IP 内存滑动窗口限流（`RATE_LIMIT_PER_MINUTE`，默认 60，超限 429 + `Retry-After`），`/health` 不受影响。当前没有用户级身份与归属校验。
- 模型可靠性：`LLM_MAX_RETRIES`（默认 1）对连接/超时/429/5xx 等临时错误做指数退避重试；配置 `LLM_FALLBACK_MODEL` 后，主模型重试耗尽或不可重试时切换到备用模型（备用同样重试）；只有主备模型都失败时，接口才返回 200、固定转人工提示与 `handoff=true`，会话进入 `waiting_human`，审计记录 `handoff_triggered(reason=llm_unavailable, stop_reason=llm_error)`。
- 转人工：`handoff=true` 可能来自关键词、模型调用 `handoff_to_human`、知识检索空结果、工具连续失败 2 次、达到最大步数、模型服务不可用降级，或已在 `waiting_human` 的会话；固定回复为“已为您转接人工客服，请稍候。”。后端会持久化 `waiting_human`，后续请求不再调用模型；当前没有真实人工客服系统，也没有解除该状态的接口，详见 [业务规则与转人工策略](docs/业务规则与转人工策略.md) 与 [访问控制与可靠性设计](docs/访问控制与可靠性设计.md)。
- 工具护栏：单次工具超时 5 秒、连续失败 2 次强制转人工；`search_knowledge` 返回空结果会强制转人工。输出护栏：最终回复与保存的最后一条 assistant 消息中的手机号/18 位身份证号会被掩码，详见 [安全护栏规则](docs/安全护栏规则.md)。
- 政策类问题示例：发送“退货运费谁承担”，模型会先检索知识库，再依据结果回答并注明来源；知识检索无结果时循环层会强制转人工。第 9 步起为 BM25 + embedding 向量双路召回 + RRF 融合，配置 `EMBEDDING_API_KEY`/`EMBEDDING_MODEL` 后启用，未配置或调用失败时自动回退 BM25；第 12 步起在线检索优先读取数据库 active 版本（`publish`/`rollback` 下一次检索生效），第 19 步已评估向量阈值：默认 0.55 保留，80 条 live 域外空结果 80%，误召回仍未根治；仍无持久化向量库、交叉编码 rerank 与查询改写，详见 [知识库与检索设计](docs/知识库与检索设计.md)。
- 会话与审计会写入 PostgreSQL（配置 `DATABASE_URL` 时）：会话表 `conversations`、消息表 `messages`、审计表 `audit_events`；第 14 步新增会话记忆表 `conversation_memories`（摘要、事实与已覆盖消息条数）；第 11 步同时会幂等创建知识管理表（`knowledge_sources`、`knowledge_documents`、`knowledge_chunks`、`knowledge_releases`、`knowledge_release_documents`、`knowledge_jobs`）；第 12 步起在线知识检索在存在 active 版本时读取这些表（无 active/数据库异常回退文件）。审计只记录元数据，不记录原始消息和完整回复，字段含义见 [数据库字段说明](docs/数据库字段说明.md)，详见 [持久化与审计设计](docs/持久化与审计设计.md) 与 [知识库规模化设计](docs/知识库规模化设计.md)。
- 评测与观测：`python -m app.eval` 运行 60 条黄金集回归（默认 replay；`--live` 需真实模型，运行 42 条 live 适用用例并报告 18 条跳过），第 18 步起对 9 条知识问答校验引用来源；`python -m app.eval.retrieval` 对 80 条检索用例对比内置 BM25 基线与 BM25 + embedding 混合检索（fake 或 `--live` embedding），并检查 hit@k、all_expected_hit@k、MRR、paraphrase_hit@k 与 out_of_domain_empty，第 19 步起支持 `--thresholds` 阈值诊断扫描（不替代默认门禁）；服务提供 JSON 日志、`X-Request-ID` 与 Prometheus `/metrics`，模型响应解析 token 用量，详见 [评测与回归设计](docs/评测与回归设计.md) 与 [观测与指标规范](docs/观测与指标规范.md)。
- 上下文与记忆：每次模型调用前按 `CONTEXT_MAX_MESSAGES`（默认 20）和 `CONTEXT_MAX_CHARS`（默认 12000）生成发送窗口；system 与当前轮始终保留，历史从新到旧按完整轮次追加，不拆开 assistant 工具调用与对应的 tool 结果。第 14 步起，正常完成一轮后若窗口丢弃的旧消息超出已摘要前缀，模型会合并已有摘要/事实与新增旧消息，写入会话级 `conversation_memories`（无 `DATABASE_URL` 时存内存）；后续调用以 system 消息注入摘要与事实并跳过已覆盖前缀，注入提示明确摘要可能过期，订单/物流/政策需重新调用工具或检索核实。摘要或保存失败只记日志，不影响本轮回复；摘要调用在返回响应前串行执行，会增加延迟；不做跨会话记忆、向量记忆或后台任务。详见 [上下文管理设计](docs/上下文管理设计.md) 与 [会话长期记忆设计](docs/会话长期记忆设计.md)。
- 会话并发：`conversations.version` 是乐观锁版本号；同一 `conversation_id` 的并发请求若基于旧版本保存，后到者返回 409 且不覆盖已成功请求的消息与记忆；仍没有请求幂等键和跨进程分布式锁。
- 工具清单、参数与错误返回见 [工具与接口契约](docs/工具与接口契约.md)。

## CI 门禁

[.github/workflows/ci.yml](.github/workflows/ci.yml) 在 push / pull_request 时运行一套确定性门禁：启动 PostgreSQL 服务后执行全量 `pytest`、replay 评测 `python -m app.eval`、fake 检索评测 `python -m app.eval.retrieval`。CI 使用 `TEST_DATABASE_URL` 连接 CI 内的 `customer_service_test` 库；不运行 `--live`（真实模型/embedding）、容器 E2E 或 Markdown 链接检查。详见 [质量门禁设计](docs/质量门禁设计.md)。

2026-12-20 首次 GitHub Actions 远端运行因 `uv run --frozen pytest -q` 控制台脚本无法导入 `app` 失败；已在 `pyproject.toml` 的 `[tool.pytest.ini_options]` 增加 `pythonpath = ["."]` 修复。修复后本地 `uv run --frozen pytest -q` → 130 passed in 3.13s，replay 60/60，fake 检索评测通过；修复提交 `31169ee` 的 GitHub Actions run [`50622596624`](https://github.com/FengchengGuo2002/CustomerService/actions/runs/50622596624) 三个门禁全部通过。

## 运行测试

```bash
uv run pytest
```

当前共 154 个用例（含 12 个上下文窗口测试、8 个记忆测试、14 个评测测试、11 个检索评测测试、8 个混合检索测试、8 个观测测试、5 个访问控制测试、5 个模型重试测试、10 个主备模型降级测试、6 个知识清单/切片/指纹测试、8 个知识存储/CLI 测试、4 个在线知识检索运行时测试、7 个转人工率指标单元测试），不依赖真实 API Key；知识检索测试直接读取 `knowledge/` 种子文档，`tests/conftest.py` 默认把 `EMBEDDING_API_KEY` 置空以避免测试访问外部服务。其中 13 个 PostgreSQL 集成测试连接 `customer_service_test`（6 个会话/审计/记忆/转人工率统计/并发乐观锁 + 7 个知识存储/CLI；由 Docker 初始化脚本创建），数据库不可用时这 13 个用例会跳过；`tests/test_knowledge_store.py` 另有无 `DATABASE_URL` 的配置测试不依赖数据库。2026-12-20 第 12 步时启动 Docker PostgreSQL 后的 104 个用例已全部通过（第 13 步新增用例未重跑全量）。Windows 测试事件循环由 `tests/conftest.py` 自动切换为 SelectorEventLoop。评测/观测测试使用 `FakeLLM`/`ReplayLLM`、假 embedding 与隔离的指标注册表；知识存储测试会清空 6 张 `knowledge_*` 表并重置自增序列。2026-12-20 第 12 步全量运行（Docker 未启动）为 **95 passed, 9 skipped in 275.52s**；同日启动 Docker 后全量运行 **104 passed in 4.17s**（9 个 PostgreSQL 集成测试实际执行）。第 13 步新增 10 个上下文窗口测试后，按用户约定只运行改动相关用例：`.\.venv\Scripts\python.exe -m pytest tests/test_context_window.py tests/test_agent_loop.py tests/test_service.py tests/test_chat_api.py -q` → **29 passed in 1.39s**；全量 114 个用例未重跑（未验证）。2026-12-20 第 14 步新增 8 个记忆相关用例后，按用户约定只运行改动相关用例：`.\.venv\Scripts\python.exe -m pytest tests/test_memory.py tests/test_context_window.py tests/test_agent_loop.py tests/test_service.py tests/test_chat_api.py tests/test_postgres_store.py tests/test_eval.py -q` → **52 passed in 1.70s**（Docker PostgreSQL 可用，10 个集成测试实际执行）；`python -m app.eval` → **60/60**；全量 122 个用例未重跑（未验证）。2026-12-20 第 15 步新增 7 个转人工率单元测试与 1 个 PostgreSQL 集成测试后，按用户约定只运行改动相关测试：`.\.venv\Scripts\python.exe -m pytest tests/test_handoff_stats.py tests/test_postgres_store.py -q` → **12 passed in 2.02s**（Docker PostgreSQL 可用，PostgreSQL 集成测试实际执行）；手工执行 `python -m app.stats handoff` 连接测试库成功输出 JSON；`python -m app.eval` → **60/60**；`python -m app.eval.retrieval` → fake 模式 Hybrid(fake) hit@3 100%、MRR 0.9556；全量 130 个用例未重跑（未验证）。2026-12-20 第 16 步新增会话乐观锁与服务/接口冲突测试（`tests/test_context_window.py` 2 个、`tests/test_chat_api.py` 1 个、`tests/test_postgres_store.py` 1 个、`tests/test_memory.py` 1 个）后，按约定只运行改动相关用例：`.\.venv\Scripts\python.exe -m pytest tests/test_context_window.py tests/test_memory.py tests/test_chat_api.py tests/test_postgres_store.py tests/test_agent_loop.py tests/test_service.py tests/test_eval.py -q` → **58 passed in 2.16s**（Docker PostgreSQL 可用，6 个 PostgreSQL 集成测试实际执行）；`python -m app.eval` → **60/60**；全量 135 个用例未重跑（未验证）。

2026-12-22 第 18 步新增引用校验与检索指标门禁后，按约定只运行 `.\\.venv\\Scripts\\python.exe -m pytest tests/test_eval.py tests/test_retrieval_eval.py -q` → **21 passed in 0.87s**；`tests/test_knowledge_store.py` 的 7 个数据库用例因 PostgreSQL 未启动跳过（1 个配置测试通过，未验证集成测试）；`python -m app.eval` → replay **60/60**；`python -m app.eval.retrieval` fake（80 条）→ BM25 hit@3 93.33%/all_expected_hit@3 93.33%/MRR 0.9250，Hybrid(fake) hit@3 100%/all_expected_hit@3 100%/MRR 0.9667/OOD 100%；当前全量 **150 个测试**（137 非 PostgreSQL + 13 PostgreSQL）与 live 均未重跑（未验证）。

2026-12-22 第 19 步新增检索阈值扫描与 4 个检索评测测试后，按约定只运行 `tests/test_retrieval_eval.py -q` → **11 passed in 0.78s**；`tests/test_eval.py` 未重跑（此前 14 个用例已通过，未验证本步变更影响）；`python -m app.eval` → replay **60/60**；`python -m app.eval.retrieval` fake（80 条）默认门禁通过；当前全量 **154 个测试**（141 非 PostgreSQL + 13 PostgreSQL）未重跑；live 只执行 `python -m app.eval.retrieval --live --thresholds 0.45,0.50,0.52,0.54,0.55,0.56,0.58,0.60,0.62,0.65,0.70` 诊断扫描（结果见上文），未重跑 live 黄金集与 PostgreSQL 集成测试（未验证）。
