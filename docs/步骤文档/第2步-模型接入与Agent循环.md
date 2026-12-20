# 第 2 步：模型接入与 Agent 循环

> 状态：已完成  
> 相关代码：[app/llm/](../../app/llm/)、[app/agent/](../../app/agent/)、[app/api/chat.py](../../app/api/chat.py)、[app/tools/base.py](../../app/tools/base.py)  
> 模块职责速查：[项目代码文档](../项目代码文档.md)

## 本步目标

让"用户发消息 → 模型回复（需要时调用工具，再回复）→ 返回结果"成为一个真实可用的最小闭环，同时让这个闭环能持续演进：以后要换模型、加工具、换存储时，不需要推翻重写。

## 第一层：要解决的问题

第 1 步完成了新项目骨架：服务能启动，`/health` 可以访问，但系统里**还没有任何对话能力**。

如果直接在 `/api/chat` 里写一段"调用模型并返回"的代码，也能运行，但会带来三个问题：

1. **和厂商绑定**：代码里写死 DeepSeek，以后换通义千问要改业务代码。
2. **没法测试**：每次运行都得请求真实 API，慢、花钱、结果不稳定。
3. **没法扩展**：以后要加工具、会话持久化、护栏，业务逻辑会全塞在路由里。

所以不能只写"一段代码"，而要把**稳定的契约**和**可替换的实现**分开。这就是本步拆出多个文件的原因。

## 第二层：整体分为五个职责层

| 层 | 文件 | 一句话职责 | 如果没它会怎样 |
|---|---|---|---|
| 契约层 | [app/llm/base.py](../../app/llm/base.py) | 定义消息长什么样、模型客户端必须提供什么方法 | 各模块各说各的格式，无法互换 |
| 实现层 | [app/llm/openai_compat.py](../../app/llm/openai_compat.py)、[app/llm/factory.py](../../app/llm/factory.py) | 真正把请求发给模型，并把结果转成我们的格式 | 换模型要改多处 |
| 编排层 | [app/agent/loop.py](../../app/agent/loop.py) | 驱动"模型 → 工具 → 模型"的循环 | 不知道何时该调工具、何时结束 |
| 状态层 | [app/agent/state.py](../../app/agent/state.py)、[app/agent/store.py](../../app/agent/store.py)、[app/agent/prompts.py](../../app/agent/prompts.py) | 记住一个会话说了什么 | 无法多轮对话 |
| 接入层 | [app/api/chat.py](../../app/api/chat.py)、[app/api/deps.py](../../app/api/deps.py)、[app/main.py](../../app/main.py) | 把循环通过 HTTP 接口对外提供 | 外部无法调用 |

另加一个为第 3 步准备的**工具抽象**：[app/tools/base.py](../../app/tools/base.py)。

## 第三层：逐个文件讲"为什么存在"

### 1. `app/llm/base.py` — 先定标准，再写实现

定义 `Message`、`ToolCall`、`ToolSpec`、`LLMResponse`、`LLMClient`。

- `LLMClient` 用的是 `Protocol`（结构化接口）：任何实现了 `complete()` 的类都算模型客户端，不需要显式继承。
- 真实模型和测试用的 `FakeLLM` 天然可以互换，这就是"依赖倒置"：上层依赖抽象，不依赖具体厂商。
- 这一层只依赖 Pydantic，不知道 FastAPI、DeepSeek 的存在。

### 2. `app/llm/openai_compat.py` — 适配器

只做一件事：把我们的 `Message` 转成 OpenAI 的 `role/content/tool_calls`，再把返回转回 `LLMResponse`。

重点有两处转换：

- 工具参数的 `arguments` 在协议里是 JSON **字符串**，我们这边是 dict，所以有一对转换；
- tool 结果消息必须带 `tool_call_id`，模型才能对上"这是哪次调用的结果"。

其他细节：`temperature=0.2` 保证客服回答稳定；没有工具时不传 `tools` 字段；参数解析失败回退为 `{}` 而不是崩溃。

### 3. `app/llm/factory.py` — 工厂

根据 [app/config/settings.py](../../app/config/settings.py) 的 `llm_base_url / llm_model / llm_api_key / llm_timeout_seconds` 创建客户端。

好处是：所有"怎么造客户端"的细节集中在一处，接口层不需要知道。缺 API Key 时构造函数抛出 `ValueError`，由接入层转成明确的 503。

### 4. `app/agent/state.py` — 会话状态

一个会话 = 一个 `conversation_id` + 一整个 `messages` 历史。

多轮对话的核心就是"把上一轮说过的话再发给模型"，所以需要这个对象来保存事实。`messages` 使用 `default_factory=list` 避免可变默认值共享。

### 5. `app/agent/store.py` — 会话存在哪里

现在用 `InMemoryConversationStore`（进程内的字典），只是为了**先把流程跑通**。

- `get_or_create`：有就取，没有就新建（新会话以 `SYSTEM_PROMPT` 开头）。
- `save`：按会话 ID 覆盖写回。

等到第 5 步换成 PostgreSQL 时，只需要换这个类的实现，`chat.py` 和 `loop.py` 不用动——这是"把易变的部分隔开"。

### 6. `app/agent/prompts.py` — 系统提示词

Agent 的性格和行为约束（"专业礼貌的客服、基于事实不编造、需要时调用工具"）放在一处统一维护。单独放一个文件是为了便于修改和版本对比，也避免提示词散落在业务代码里。

### 7. `app/agent/loop.py` — 整个 Agent 的核心

它负责：

- 把用户消息追加进历史；
- 调模型；
- 有 `tool_calls` 就执行工具、把结果作为 tool 消息放回历史、再调模型；
- 没有 `tool_calls` 就结束；
- 加 `max_steps=6` 防止模型反复调用工具造成死循环；
- 工具抛异常或工具不存在时**不崩溃**，而是把错误 JSON 回传给模型，让它自己决定怎么办。

这里最关键的设计：**循环在这里，工具执行也在这里；但"具体调哪个模型的 HTTP 请求"不在这里**。两者分开后，改模型不影响循环，改循环也不影响模型接入。

### 8. `app/tools/base.py` — Tool = 说明书 + 执行函数

`spec` 是给模型看的（名称、描述、参数 JSON Schema），`handler` 是真正执行的异步函数。

本步先占位，第 3 步往里填 `get_order`、`get_logistics`、`handoff_to_human`；并且每个业务工具打算用 Pydantic 模型描述入参，由 `model_json_schema()` 生成 `spec.parameters`。

### 9. `app/api/chat.py` — 把循环暴露成 HTTP 接口

接收 `{message, conversation_id}`，返回 `{conversation_id, reply}`。

它只做四件事：取会话 → 跑循环 → 存会话 → 返回。不承载业务逻辑。`ChatRequest.message` 有 `min_length=1`，空消息会被 FastAPI 自动以 422 拒绝。

本步尚未把工具字典传给 `run_agent`——这是第 3 步的接入点。

### 10. `app/api/deps.py` — 依赖注入

把"会话存储"和"模型客户端"通过 `Depends` 注入接口。

- 测试时用 `app.dependency_overrides` 一行换成 `FakeLLM` 和内存 store，完全不需要真实 API Key；
- 缺 Key 时这里返回明确的 **503**，而不是 500 崩溃；
- 会话存储是进程级单例，所有请求共享。

### 11. `tests/fakes.py` — 测试替身

`FakeLLM` 按预设脚本返回响应、并记录调用参数。有了它，测试"工具调用、兜底、未知工具"这些都**不花钱、毫秒级、结果确定**。

### 12. 其他配套改动

- `app/config/settings.py`：新增 LLM 相关配置项（`llm_api_key`、`llm_base_url`、`llm_model`、`llm_timeout_seconds`）及应用名等配置，供工厂使用。
- `app/main.py`：挂载对话路由，应用标题改为读取配置。
- `.env.example`：补充 `LLM_*` 变量。
- `README.md`：补充模型配置和对话接口的调用示例。
- `tests/test_agent_loop.py`（4 个用例）：文本回复、工具调用与历史顺序、最大步数兜底、未知工具错误回传。
- `tests/test_chat_api.py`（1 个用例）：依赖替换后的两轮会话历史累积。

## 第四层：一次请求怎么穿过这些文件

```text
POST /api/chat {message}
  │
  ▼ chat.py
  ├─ store.get_or_create() ──► state.py（system + messages）
  ├─ run_agent() ──► loop.py
  │      ├─ llm.complete() ──► openai_compat.py ──► DeepSeek/Qwen API
  │      │       └──► 返回 LLMResponse（文本 或 tool_calls）
  │      ├─ 有工具调用？──► tools/base.py 执行 handler
  │      │       └──► 结果作为 tool 消息回历史，再调模型
  │      └─ 纯文本 ──► AgentResult
  ├─ store.save()
  └─► {conversation_id, reply}
```

第二轮再带上 `conversation_id`，`state.messages` 里就多了上一轮的 user 和 assistant 消息，模型自然具备上下文。

## 第五层：这一步"刻意没做"的部分

这不是遗漏，是为了**分步推进**：

- 业务工具（订单、物流、转人工）：第 3 步。目前工具机制已就绪，只差具体工具，以及把工具字典接入 `/api/chat`。
- 真正的会话持久化：第 5 步，现在先用内存实现占位，接口保持稳定。
- 护栏、审计、观测：第 5–6 步。
- 用真实模型验证：需要用户在 `.env` 填 `LLM_API_KEY`，目前所有测试都走 `FakeLLM`。

## 验证结果

- `uv run pytest`：**6 passed**（`test_health` 1 个、`test_agent_loop` 4 个、`test_chat_api` 1 个）。
- 真实模型调用**未验证**：没有配置 `LLM_API_KEY`，适配器的真实网络路径尚未实际跑通。

## 当时追问补充：三个设计问题

### 为什么用 Pydantic，用在哪

Pydantic 用在了所有**数据边界**上：

| 位置 | 对象 | 作用 |
|---|---|---|
| `app/llm/base.py` | `ToolSpec`、`ToolCall`、`Message`、`LLMResponse` | 消息/工具数据结构与类型校验 |
| `app/agent/state.py` | `ConversationState` | 会话状态 |
| `app/agent/loop.py` | `AgentResult` | 结束原因用 `Literal` 限定 |
| `app/api/chat.py` | `ChatRequest`、`ChatResponse` | FastAPI 请求校验与响应序列化 |
| `app/config/settings.py` | `Settings(BaseSettings)` | 配置加载与校验 |

没有用的地方及原因：

- **接口不用**：`LLMClient` 是 `Protocol`（行为契约），不是数据。
- **行为类不用**：`OpenAICompatibleLLM`、`InMemoryConversationStore` 是行为类，套 `BaseModel` 别扭。
- **`Tool` 用 `dataclass`**：绑定的说明书 + 执行函数，`frozen=True` 防误改，比 Pydantic 更轻。
- **`ToolSpec.parameters` 是普通 dict**：它是要发给模型的 JSON Schema 原文；单个工具的入参模型留到第 3 步用 Pydantic 定义，再调用 `model_json_schema()` 生成它。

### 为什么用 async / await

这是一次 HTTP 网络请求：发请求给模型服务、等推理完再返回，通常几百毫秒到几秒，这段时间程序只是在等待。

如果写成同步调用，在 `async def` 的 FastAPI 接口里会**阻塞事件循环**：A 用户等模型时，B、C 的请求全得排队。用异步后，`await` 时把控制权交还事件循环去处理别的请求，模型返回后再唤醒，一个进程可以并发处理多个对话。

整条链路都是异步的（路由、`run_agent`、工具 handler、`AsyncOpenAI`），不是多线程，而是单线程里的协作式并发；CPU 密集工作才需要另外放到线程池。

### `response.choices[0].message` 是什么结构

`create()` 返回 OpenAI SDK 的 Pydantic 对象 `ChatCompletion`（属性访问，不是 dict）：

```text
ChatCompletion
├── id / model / created / usage ...
└── choices: list[Choice]        # 支持一次生成多个候选（n 参数）；默认 n=1
    └── [0] Choice
        ├── index: 0
        ├── finish_reason: "stop" | "tool_calls" | "length" | ...
        └── message: ChatCompletionMessage
            ├── content: str | None      # 纯文本回复
            └── tool_calls: list | None  # 工具调用列表
                └── id / function.name / function.arguments(JSON 字符串)
```

所以先取 `choices[0]`（唯一候选）再取 `.message`。两个生产注意点：取 `choices[0]` 前最好判空；当前还没检查 `finish_reason`（被截断或内容过滤时需要感知），留给后续护栏环节。

## 一句话总结

第 2 步加的东西，本质上是在为会长期演进的系统划清边界——**数据结构固定、厂商接口固定、模型客户端可替换、会话可替换、循环独立、接口只转发**。当第 3 步加工具、第 5 步换数据库时，这些边界会开始发挥作用。
