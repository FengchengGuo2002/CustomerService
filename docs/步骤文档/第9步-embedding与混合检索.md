# 第 9 步：embedding 与混合检索

## 本步目标

把第 4 步的“BM25 关键词单路检索”升级为 **BM25 + embedding 向量双路召回 + RRF 融合**的混合检索，embedding 未配置或调用失败时自动回退 BM25，并补上可对比 BM25/混合检索的评测入口。

**升级记录：由原方案 BM25 单路关键词检索（第 4 步，top 3）升级为 BM25 + OpenAI 兼容 embedding 向量混合检索 + RRF 融合（embedding 失败回退 BM25）；升级原因：同义/口语化问题的 BM25 召回不足（paraphrase hit@3 仅 66.67%）；兼容性：`search_knowledge` 的参数、返回结构、错误信息和 HTTP 接口不变，混合成功时 `score` 由 BM25 分数变为 RRF 融合分数。**

## 第一层：要解决的问题

第 4 步的 BM25 对“东西寄回去的快递费谁出”这类口语化改写经常找不到原文中的“退货运费承担”，空结果又会被循环层强制转人工，导致本可回答的问题被转走。只靠加关键词或扩大 top_k 解决不了同义表达问题，因此需要语义向量召回；同时不能把系统变成“没有 embedding 服务就彻底不能用”，所以保留 BM25 作为基线，并在 embedding 失败时自动回退。

## 第二层：职责分层

| 类别 | 文件 / 模块 | 职责 | 没有它会怎样 |
|---|---|---|---|
| 契约与模型 | `app/rag/models.py` | 切片与命中数据结构 | 工具层和检索层之间没有统一数据载体 |
| 切片与关键词检索 | `app/rag/chunking.py`、`app/rag/retriever.py` | Markdown 切片、分词、BM25 索引 | 失去关键词召回基线与回退路径 |
| embedding 适配 | `app/rag/embedding.py` | `EmbeddingClient` 契约、`EmbeddingError`、OpenAI 兼容客户端 | 无法把查询/切片转成向量，或各层直接耦合 SDK |
| 向量检索 | `app/rag/vector.py` | 内存余弦相似度索引与阈值过滤 | 只有关键词召回，没有语义补召回 |
| 融合 | `app/rag/fusion.py` | `Reranker` 接口与 `ReciprocalRankFusion` | 两路分数不可比，无法合并排名 |
| 混合检索 | `app/rag/hybrid.py` | 双路召回、RRF、首问建索引、失败回退与日志 | 调用方需要自己拼装检索与降级逻辑 |
| 工具适配 | `app/tools/knowledge.py` | 参数校验、按配置创建 embedding 客户端、惰性缓存、JSON 封装 | 模型无法调用检索，或每次请求重复建索引 |
| 离线评测 | `app/eval/retrieval.py`、`evals/retrieval_cases.jsonl` | 20 条检索用例与 BM25/Hybrid 对比 CLI | 无法证明混合检索没有退化，也无法量化语义召回收益 |

## 第三层：逐个文件讲“为什么存在”

### `app/rag/embedding.py`

- 定义 `EmbeddingClient` 协议：输入文本序列，返回同顺序向量；
- `OpenAICompatibleEmbedding(model, api_key, base_url, timeout=4.0, max_retries=0)` 用 `AsyncOpenAI.embeddings.create` 调接口；
- 统一将请求失败、返回数量不匹配、空向量、维度不一致转为 `EmbeddingError`；按 `index` 排序，避免 SDK 返回顺序与输入不同；
- 缺少 `api_key`/`model` 时创建即抛 `ValueError`；工具层只在 Key 与 Model 都非空时创建客户端；
- 这里是知识层唯一直接依赖第三方 OpenAI SDK 的适配器，不把 SDK 对象泄漏给检索层。

### `app/rag/vector.py`

- 构造时校验切片数量与向量数量一致、维度一致且非 0；
- 向量 L2 归一化后，用点积得到余弦相似度；
- `search` 过滤 `score > min_score`，按分数降序、同分按 `chunk_id` 排序，返回 `KnowledgeHit`；
- 只做内存索引，不落库、不跨进程共享。

### `app/rag/fusion.py`

- `Reranker` 协议允许未来替换为交叉编码器；
- `ReciprocalRankFusion(k=60)` 只看排名不看原始分数：对每个列表的名次累加 `1 / (k + rank)`，按 `chunk_id` 去重融合；
- RRF 的分数（约 0.016–0.033）与 BM25/余弦分数不同量纲，只用于排序。

### `app/rag/hybrid.py`

- `HybridKnowledgeRetriever` 组合 BM25、embedding、向量索引和 RRF；
- 没有 embedding 客户端时直接走 BM25，不访问外部网络；
- 首次需要向量时，把“查询 + 全部切片”放在一次 `embed` 请求中，建立索引并拿回查询向量；后续只嵌入查询；
- 用 `asyncio.Lock` 防止并发首问重复建索引；第一次失败不会留下半成品索引，后续查询会重试；
- embedding 路径任何异常都捕获：`logger("app.rag").warning("embedding_fallback", extra={"reason": type(exc).__name__})`，然后返回 BM25 结果（不记查询文本、向量、密钥）；
- 候选：BM25 `candidate_top_k=10`、`min_score=0.0`；向量 `candidate_top_k=10`、`min_vector_score=0.35`；融合结果默认再过滤 `score > 0.0`，返回 top 3。

### `app/tools/knowledge.py`

- `get_default_retriever()` 改为构造 `HybridKnowledgeRetriever`；`@lru_cache` 仍按进程缓存一次；
- 仅在 `embedding_api_key` 与 `embedding_model` 都非空时创建 `OpenAICompatibleEmbedding`，否则为 `None`；
- `search_knowledge` 改为 `async`，调用 `await retriever.search(...)`；
- `SearchKnowledgeArgs`、返回 JSON 结构（`query` + `results`）和错误消息保持不变；工具描述更新为“关键词与语义混合检索”。

### `app/config/settings.py`、`.env.example`、`docker-compose.yml`

新增配置并注入 Compose：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | OpenAI 兼容 embedding 接口地址 |
| `EMBEDDING_API_KEY` | 空 | 为空时只用 BM25 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | embedding 模型名 |
| `EMBEDDING_TIMEOUT_SECONDS` | `4.0`（>0） | 需小于工具超时 5 秒 |
| `EMBEDDING_MIN_SCORE` | `0.35`（-1–1） | 向量召回余弦阈值 |

### `app/eval/retrieval.py`、`evals/retrieval_cases.jsonl`

- 20 条用例：literal 9、paraphrase 9、out_of_domain 2；加载器校验重复 id、可回答用例必须有期望、域外用例不得有期望、空文件报错；
- 指标：hit@k、MRR、out_of_domain_empty、literal_hit@k、paraphrase_hit@k；
- CLI：`python -m app.eval.retrieval` 默认用确定性 `ConceptEmbedding`（fake，不发网络）；`--live` 使用 `.env` 中真实 embedding 配置并产生费用；
- 退出码：0 通过；1 Hybrid hit@k 低于 BM25 基线；2 参数/加载/配置错误；
- fake embedding 使用概念词命中构造 9 维向量，只用于离线验证链路，不代表真实语义能力。

### 测试与测试环境

- 新增 `tests/test_rag_hybrid.py`（8）：向量索引、RRF、向量补召回、回退与日志脱敏、无 embedding 纯 BM25、首问批量嵌入、SDK 结果排序、错误包装；
- 新增 `tests/test_retrieval_eval.py`（5）：用例覆盖、Hybrid 不低基线、指标计算、加载校验、CLI 输出；
- `tests/conftest.py` 把 `EMBEDDING_API_KEY` 置空，确保测试默认不调用真实 embedding；需要真实 embedding 时用假客户端或显式配置并清理 `get_settings` 缓存。

## 第四层：一次请求/一次运行怎么穿过这些文件

### 对话中的混合检索

```text
POST /api/chat
  → run_agent 调模型 → 模型调用 search_knowledge({"query": "东西寄回去的快递费谁出"})
  → app/tools/knowledge.py::search_knowledge
      ├─ 校验参数
      ├─ get_default_retriever()
      │    → HybridKnowledgeRetriever.from_directory(knowledge_dir, embedding_client=...)
      └─ await retriever.search(query, top_k=3)
           ├─ BM25 取候选 10
           ├─ embedding：首次批量嵌入查询+全部切片，后续只嵌入查询
           │    └─ VectorIndex 余弦检索取候选 10（阈值 0.35）
           ├─ ReciprocalRankFusion：两路排名按 1/(60+rank) 融合
           └─ 过滤 score > 0 → 返回 top 3 KnowledgeHit
  → 工具 JSON {"query", "results":[{chunk_id, source, title, section, content, score}]}
  → 模型依据结果回答并注明来源
  → 无结果仍由 loop 层强制转人工
```

### embedding 失败时

`embed` 抛错/超时/返回异常 → `HybridKnowledgeRetriever` 记 `embedding_fallback`（reason 仅异常类名）→ 返回 BM25 top 3 → 工具正常返回 JSON → 不触发工具失败计数，对话继续。

### 检索评测

`python -m app.eval.retrieval` → 加载 20 条用例与种子知识库 → BM25 与 Hybrid（fake 或 live）分别检索并计算指标 → 打印对比 → Hybrid hit@k 低于 BM25 时退出码 1。

## 第五层：这一步“刻意没做”的部分

- 没有 pgvector、独立向量数据库或持久化向量索引：当前检索器在进程内缓存，重启后首次检索重新嵌入；
- 没有真正的交叉编码 reranker，用 RRF 融合占位，仅预留 `Reranker` 协议；
- 没有查询改写、同义词词典和领域分词模型；
- 没有 embedding/检索的 Prometheus 指标，只新增 WARNING 日志事件 `embedding_fallback`（不新增日志事件字段到 JSON 规范之外）；
- 没有 embedding 失败熔断/缓存：embedding 不可用期间每次检索都会先尝试再回退 BM25；
- 没有做知识热更新、权限、版本管理和引用代码级校验；
- 没有把检索评测接入 CI 门禁，也没有重跑真实模型的 live 黄金集（本步只验证了真实 embedding 检索评测）。

## 验证结果

验证日期：2026-12-19。

| 检查 | 结果 |
|---|---|
| `& '.\.venv\Scripts\python.exe' -m pytest -q` | **87 passed in 1.77s**（全部通过，含 PostgreSQL 集成测试） |
| `app.eval` replay | **20/20 通过**（6 个维度均 100%） |
| `app.eval.retrieval` fake | BM25 hit@3 83.33%、MRR 0.8056、paraphrase 66.67%；Hybrid(fake) hit@3 100%、MRR 1.0000、全部 100% |
| `app.eval.retrieval --live`（`BAAI/bge-m3`） | Hybrid(live) hit@3 100%、MRR 0.9722、out_of_domain_empty 100%、literal 100%、paraphrase 100% |
| `tests/conftest.py` 隔离 | 测试默认 `EMBEDDING_API_KEY=""`，不访问真实 embedding |
| 真实模型 live 黄金集 | 2026-12-19 第 9 步后补充运行 `app.eval --live`：14/14 通过，6 条 replay-only 跳过（knowledge 3/3、tool 4/4、handoff 2/2、guardrail 2/2、multi_turn 3/3） |

## 遗留与下一步

- 已知限制：进程内向量索引、无持久化、无 reranker 模型、无查询改写、无熔断、无引用校验、评测样本小；
- 下一步候选：真实人工转接闭环（最小人工接管）、pgvector/持久化向量索引、交叉编码 reranker 或查询改写、检索评测接入 CI；
- 维护入口：[项目代码文档](../项目代码文档.md) 第 5 节为架构事实唯一维护处；知识检索规则以 [知识库与检索设计](../知识库与检索设计.md) 为准。
