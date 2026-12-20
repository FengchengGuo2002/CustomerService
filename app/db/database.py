"""PostgreSQL 异步连接池封装。"""

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


class Database:
    """管理一个 PostgreSQL 异步连接池，并在打开时确保表结构存在。"""

    def __init__(self, dsn: str) -> None:
        # dsn 是数据库连接串，形如 postgresql://用户名:密码@主机:端口/库名
        self._dsn = dsn
        self._pool: AsyncConnectionPool | None = None

    async def open(self) -> None:
        """打开连接池并幂等初始化表结构。"""
        if self._pool is not None:
            return
        pool = AsyncConnectionPool(
            conninfo=self._dsn,
            min_size=1,  # 至少保持 1 个空闲连接
            max_size=10,  # 最多同时借出 10 个连接
            open=False,
            # dict_row 让查询结果按 {"列名": 值} 读取，而不是按列的位置编号读取
            kwargs={"row_factory": dict_row},
        )
        await pool.open(wait=True)
        self._pool = pool
        # 延迟导入避免循环：schema 只依赖 Database 的 connection() 接口
        from app.db.schema import ensure_schema

        # 建表语句都带 IF NOT EXISTS，因此每次启动重复执行也不会报错
        await ensure_schema(self)

    async def close(self) -> None:
        """关闭连接池。"""
        if self._pool is not None:
            # 关闭池时会等待借出的连接归还并释放网络连接
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[Any]]:
        """从池中借出一个连接，退出上下文时自动归还。"""
        if self._pool is None:
            raise RuntimeError("Database 连接池尚未打开")
        # 这里是 async with 的上下文管理器：进入时借连接，离开时自动归还
        async with self._pool.connection() as conn:
            yield conn
