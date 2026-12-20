"""测试环境初始化。

psycopg 的异步连接不支持 Windows 默认的 ProactorEventLoop，
因此测试进程在 Windows 上统一切换到 SelectorEventLoop。
"""

import asyncio
import os
import sys

# 测试默认不调用真实 embedding 服务；环境变量优先于 .env，检索测试走 BM25 回退路径。
# 需要测试 embedding 时使用假客户端，或在测试内显式设置环境变量并清理 get_settings 缓存。
os.environ["EMBEDDING_API_KEY"] = ""

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
