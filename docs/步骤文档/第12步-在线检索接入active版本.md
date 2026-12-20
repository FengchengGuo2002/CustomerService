# 第 12 步：在线检索接入 active 版本

## 本步目标

让在线 `search_knowledge` 优先读取 PostgreSQL 中 `active` 发布版本的切片：`publish`/`rollback` 后的下一次检索生效；没有 active、未配置数据库或读取异常时回退到 `knowledge/` 文件。本步不调整、不重新评估向量的域外阈值问题。

## 第一层：要解决的问题

第 11 步完成了离线知识管理闭环（`import`/`publish`/`rollback` 写 PostgreSQL），但在线检索仍只读 `knowledge/` 目录，发布和回滚不会改变在线回答。本步把两条链路接通：

- 不改变 `search_knowledge` 的工具契约，也不改 Agent 循环、HTTP 接口和评测集；
- 在线服务不依赖离线 CLI 进程内共享状态，只通过读取数据库 active 快照发现版本变化；
- 无数据库、无 active 或数据库读取失败时保留文件检索能力，避免知识切换故障导致整个客服不可用；
- 向量域外误召回是独立问题，本步明确不评估、不调阈值。

## 第二层：职责分层

| 模块 | 职责 | 没有它会怎样 |
|---|---|---|
| 装配层 `app/main.py` | 在 lifespan 中按 `DATABASE_URL` 创建数据库、知识存储、在线检索器 provider 与工具表，并挂到 `app.state` | 工具无法拿到数据库中的 active 知识，或无法统一注入测试替身 |
| 工具层 `app/tools/knowledge.py`、`knowledge_runtime.py`、`registry.py` | 绑定 provider、读取 active 快照、缓存/重建 `HybridKnowledgeRetriever`、回退文件、保持原工具体验 | 检索器仍写死为 `from_directory`，数据库 active 版本不会被使用 |
| 接入层 `app/api/deps.py`、`chat.py` | `get_tools` 从 `app.state.tools` 取本进程装配的工具表并注入 `ConversationService` | 工具表在模块导入时固定，无法测试隔离和动态装配 |
| 检索层 `app/rag/models.py`、`fusion.py` | 提供 `ActiveKnowledgeSnapshot` 数据契约；RRF 融合去重键改为 `(source, chunk_id)` 支持多来源合并 | 不同来源的相同 `chunk_id` 会互相覆盖排名 |
| 存储层 `app/db/knowledge_store.py` | `load_active_snapshot()` 在事务中读取全部 active 发布版本的文档/切片 | 在线无法知道数据库中当前生效的知识版本 |
| 离线层 `app/knowledge/` | 清单、切片、指纹、导入、发布、回滚；不属于在线请求层 | 没有可发布、可回滚的版本化知识资产 |

依赖边界：`app/rag/` 不读取配置、不导入数据库或 `app/knowledge/`；provider 属于工具层 `app/tools/knowledge_runtime.py`，由 `app/main.py` 装配具体 `PostgresKnowledgeStore`。`app/knowledge/` 仍是离线管理模块，不被在线模块导入。

## 第三层：逐个文件讲“为什么存在”

- `app/rag/models.py`：新增只读数据契约 `ActiveKnowledgeSnapshot(release_ids, chunks)`，让工具层不依赖数据库细节。
- `app/rag/fusion.py`：`ReciprocalRankFusion` 的排名键从 `chunk.chunk_id` 升级为 `(chunk.source, chunk.chunk_id)`。不同文档路径可以拥有同样的切片序号，例如两个来源的 `政策#1` 不应互相覆盖。
- `app/db/knowledge_store.py`：新增 `load_active_snapshot()`。同一事务内先锁住并读取所有 `status = 'active'` 的 release（`ORDER BY source_id, id FOR SHARE`），再经 `release_documents → knowledge_documents → knowledge_chunks` 读取切片（按路径、`doc_id`、`chunk_index` 排序），返回 `ActiveKnowledgeSnapshot`；无 active 返回空快照。在线每次检索只做一次轻量查询，`release_ids` 不变时复用检索器缓存。
- `app/tools/knowledge_runtime.py`：在线运行时适配层。`ActiveKnowledgeSource` 协议只有 `async load_active_snapshot()`；`create_embedding_client(settings)` 在 embedding 配置完整时创建客户端；`KnowledgeRetrieverProvider.get_retriever()` 每次先读快照，有 `release_ids` 且切片非空时按 `release_ids` 加锁缓存/重建 `HybridKnowledgeRetriever`；无 active 时加载 `KNOWLEDGE_DIR` 文件；数据库读取异常时记录 `app.rag` 的 `active_knowledge_fallback` WARNING 并回退文件。`search_knowledge` 与离线 CLI 都使用 `app/rag/chunking.py` 产出的切片，因此发布版本与文件回退的切片语义一致。
- `app/tools/knowledge.py`：保留原工具体验（`SearchKnowledgeArgs`、错误 JSON、结果 JSON）。`get_default_provider()` 返回无数据库装配时的文件 provider；`_search_with_provider()` 负责参数校验、取检索器、执行检索；`create_search_knowledge_tool(provider)` 让 registry 注入不同 provider；`search_knowledge_tool` 保持默认单例，兼容原有测试和直接使用。
- `app/tools/registry.py`：`build_tools(knowledge_provider=None)` 在不传 provider 时沿用默认 `search_knowledge_tool`（离线/测试），传入时创建绑定 provider 的 `search_knowledge` 工具，其余三个工具不变。
- `app/api/deps.py`：新增 `get_tools(request)`，从 `app.state.tools` 取工具表；测试中 `TestClient(app)` 未走 lifespan 时会得到 `app.state` 的空值，因此回退到 `DEFAULT_TOOLS`。
- `app/api/chat.py`：`ConversationService` 的工具表改为 `Depends(get_tools)`，使 API 使用本进程装配的 active 检索 provider。
- `app/main.py`：lifespan 中已有数据库时构造 `PostgresKnowledgeStore(database)` 与 `KnowledgeRetrieverProvider(settings=settings, active_source=store)`，并设置 `app.state.knowledge_provider` 与 `app.state.tools = build_tools(knowledge_provider=provider)`；没有数据库时仍用文件 provider。数据库连接失败仍会让应用启动失败（与第 5 步一致）。
- `app/tools/knowledge_runtime.py` 放在工具层而不是 `app/rag/runtime.py`：`app/rag/` 的规则是不读取配置，provider 需要读取 `KNOWLEDGE_DIR`、embedding 配置与最小向量分数；把它放在工具层可保持检索算法与运行时装配分离。这是本项目“层级边界优先于文件归类”的一个例子。
- 测试：`tests/test_knowledge_runtime.py`（4）覆盖 active 快照优先、同一 `release_ids` 复用、`release_ids` 变化重建、无 active 回退文件、数据库读取异常回退文件并记录日志、`build_tools` 绑定 provider；`tests/test_knowledge_store.py` 新增 `test_active_snapshot_and_online_search_follow_publish_and_rollback`，用真实 PostgreSQL 验证无 active 空快照、publish 后快照/检索切换、rollback 后恢复旧切片。

## 第四层：一次在线检索和一次发布如何穿过这些文件

### 启动

`app/main.py` lifespan → `Database.open()` → `PostgresKnowledgeStore(database)`（作为 provider 的 `active_source`）→ `KnowledgeRetrieverProvider(settings, active_source)` → `build_tools(knowledge_provider=provider)` → `app.state.tools`。没有 `DATABASE_URL` 时不创建数据库，provider 只有文件回退路径。

### 一次在线检索

`POST /api/chat` → `get_tools` → `ConversationService` → Agent 调用 `search_knowledge` → `KnowledgeRetrieverProvider.get_retriever()`：

1. `await active_source.load_active_snapshot()` 查询数据库中的 active 发布版本；
2. 有 active 切片且与缓存 `release_ids` 相同 → 直接复用；
3. 有 active 切片但 `release_ids` 变化 → 加锁重建 `HybridKnowledgeRetriever`；
4. 无 active → 加载 `KNOWLEDGE_DIR` 文件的混合检索器（进程内缓存）；
5. 数据库读取异常 → 记录 `active_knowledge_fallback` 日志，回退文件检索器；
6. `await retriever.search(query, top_k=3)` → 工具 JSON 返回；embedding 未配置或调用失败时在混合检索器内回退 BM25（第 9 步行为不变）。

### 一次发布/回滚

`python -m app.knowledge publish <release_id>` 或 `rollback <release_id>` → `app/knowledge/__main__.py` → `app/knowledge/importer.py` → `PostgresKnowledgeStore.publish_release/rollback_release` 事务切换 active → 在线进程无需接收通知；下一次检索时 `load_active_snapshot()` 读到新的 `release_ids`，重建检索器。`release_ids` 不变（例如重复发布为幂等成功）时继续复用缓存。

## 第五层：这一步“刻意没做”的部分

- 不引入 pgvector、持久化向量、交叉编码 reranker、查询改写；
- 不调整向量阈值、不评估 live embedding 的域外误召回问题（保留为后续独立任务）；
- 不支持按文档元数据（生效日期、版本、优先级、类型）筛选/排序；这些字段已在数据库但不参与检索；
- 不新增管理 API、后台页面、认证权限、审核/双人发布或发布通知机制；
- 不改变 `knowledge/` 文件修改后仍需重启的行为（只改变 active 数据库路径的实时性）；
- 不持久化缓存检索器的 embedding 向量，进程重启后仍需重建；
- 不修改 `search_knowledge` 参数/返回结构、工具清单、HTTP 接口、Agent 循环、评测集与历史步骤文档。

## 验证结果

- 相关单元/集成测试：`tests/test_knowledge_runtime.py tests/test_tools.py tests/test_rag.py tests/test_chat_api.py tests/test_service.py tests/test_knowledge_store.py` → `31 passed, 6 skipped in 189.22s`（PostgreSQL 未启动，6 个数据库用例跳过）。
- 新增运行时测试：`tests/test_knowledge_runtime.py` → 4 passed（含 active 优先、缓存复用、快照变化重建、文件回退、异常回退、provider 注入）；数据库 active 快照切换用例由 `tests/test_knowledge_store.py` 在 PostgreSQL 可用时执行。
- 全量测试：`.\.venv\Scripts\python.exe -m pytest -q` → **104 passed in 4.17s**（2026-12-20，Docker 已启动，9 个 PostgreSQL 集成测试全部执行通过；测试共 104 个）。此前 Docker 未启动时运行结果为 95 passed, 9 skipped in 275.52s（9 个 PostgreSQL 集成测试跳过）。
- replay 评测：`python -m app.eval` → **60/60**；检索 fake 复跑：BM25 hit@3 91.11%、MRR 0.9000、paraphrase 84.00%，Hybrid(fake) hit@3 100%、MRR 0.9556、域外空结果 100%（检索评测仍使用文件检索器，MRR 相对第 10 步 0.9519 变化来自 RRF 去重键改为 `(source, chunk_id)`）。同日 `python -m app.eval --live` → **42/42**（18 条 replay-only 跳过）；`python -m app.eval.retrieval --live`（`BAAI/bge-m3`，当前 Settings 默认 0.55）：BM25 hit@3 91.11%、MRR 0.9000、域外空结果 100%，Hybrid hit@3 100%、MRR 0.9778、literal/paraphrase 100%、域外空结果 73.33%（15 条中 4 条误召回）。
- 手工验证：无自动启动/重装；CLI 手工验证见第 11 步，本步未重复写入数据库。

## 遗留与下一步

- 向量域外误召回与 `EMBEDDING_MIN_SCORE` 阈值评估（独立任务，本步不评估；另发现 `app/config/settings.py` 默认 0.55 与 `.env.example` / `docker-compose.yml` 的示例默认 0.35 不一致，待确认是否统一）。
- 管理 API/admin、权限、发布通知/定时同步、向量持久化（pgvector）、reranker、查询改写、元数据过滤，以及在线缓存失效/熔断策略。
- 已完成真实模型/embedding live 复验；文档链接检查：2026-12-20 检查 61 个 Markdown 文件、753 条本地链接、0 断链；`EMBEDDING_MIN_SCORE` 默认值不一致（Settings 0.55 / Compose 示例 0.35）仍未统一。
