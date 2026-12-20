"""离线知识库管理命令：import、publish、rollback。"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.config.settings import Settings, get_settings
from app.db.database import Database
from app.db.knowledge_store import PostgresKnowledgeStore
from app.knowledge.errors import KnowledgeError
from app.knowledge.importer import KnowledgeImporter

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # app/knowledge/__main__.py 向上三级到项目根目录
DEFAULT_MANIFEST = PROJECT_ROOT / "knowledge" / "manifest.json"  # 默认知识清单位置


def _build_parser() -> argparse.ArgumentParser:
    """构建知识库管理命令的参数解析器。

    子命令对应知识库离线生命周期：
    - import：从 manifest 导入并生成 draft 版本；
    - publish：把指定 draft 版本发布为 active；
    - rollback：把指定 archived 版本恢复为 active。
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.knowledge",
        description="离线知识库导入、发布与回滚",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    import_parser = subparsers.add_parser("import", help="导入知识清单并生成草稿版本")
    import_parser.add_argument(
        "--manifest",
        default=None,
        help="知识清单 JSON 路径，默认 knowledge/manifest.json",
    )

    publish_parser = subparsers.add_parser("publish", help="发布草稿版本")
    publish_parser.add_argument("release_id", type=int, help="要发布的发布版本 id")

    rollback_parser = subparsers.add_parser("rollback", help="回滚到已归档版本")
    rollback_parser.add_argument("release_id", type=int, help="要回滚的发布版本 id")
    return parser


async def run_cli(
    argv: list[str] | None = None,
    settings: Settings | None = None,
) -> int:
    """异步执行命令，返回进程退出码；测试可直接 await。

    退出码约定：
    - 0：命令成功（import 的 success/unchanged 都算成功）；
    - 1：连接数据库失败或业务操作失败（来源/清单/发布状态等错误）；
    - 2：未配置 DATABASE_URL，命令无法执行。

    成功结果以 JSON 打印到 stdout；错误信息以 `错误:` 前缀打印到 stderr。
    `argv` 默认为 None 时由 argparse 读取当前进程参数；`settings` 可注入
    测试配置，不传则读取环境变量中的设置。
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = settings or get_settings()
    if not settings.database_url:
        print("错误: 未配置 DATABASE_URL，无法使用知识库管理命令", file=sys.stderr)
        return 2

    database = Database(settings.database_url)
    try:
        try:
            await database.open()
        except Exception as exc:  # noqa: BLE001 - CLI 需要把连接失败转成可读错误
            # open() 会连接数据库并确保表结构存在；这里转成可读错误并返回 1
            print(f"错误: 无法连接数据库或初始化表结构: {exc}", file=sys.stderr)
            return 1
        store = PostgresKnowledgeStore(database)

        if args.command == "import":
            manifest_path = (
                Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
            )
            importer = KnowledgeImporter(store)
            try:
                result = await importer.import_manifest(manifest_path)
            except KnowledgeError as exc:
                print(f"错误: {exc}", file=sys.stderr)
                return 1
            # 输出稳定字段供脚本消费：status 为 success 或 unchanged
            print(
                json.dumps(
                    {
                        "status": result.status,
                        "release_id": result.release_id,
                        "job_id": result.job_id,
                        "documents": result.document_count,
                        "chunks": result.chunk_count,
                        "new_documents": result.new_documents,
                        "reused_documents": result.reused_documents,
                        "fingerprint": result.fingerprint,
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        if args.command == "publish":
            # 发布是数据库事务操作：把 draft 切换为 active，旧 active 归档
            try:
                await store.publish_release(args.release_id)
            except KnowledgeError as exc:
                print(f"错误: {exc}", file=sys.stderr)
                return 1
            print(
                json.dumps(
                    {"status": "published", "release_id": args.release_id},
                    ensure_ascii=False,
                )
            )
            return 0

        if args.command == "rollback":
            # 回滚把 archived 版本重新切回 active，当前 active 会被归档
            try:
                await store.rollback_release(args.release_id)
            except KnowledgeError as exc:
                print(f"错误: {exc}", file=sys.stderr)
                return 1
            print(
                json.dumps(
                    {"status": "rolled_back", "release_id": args.release_id},
                    ensure_ascii=False,
                )
            )
            return 0

        parser.error("未知命令")
    finally:
        # 无论命令成功、失败还是 argparse 提前退出，都要归还数据库连接池
        await database.close()
    return 1


def main(
    argv: list[str] | None = None,
    settings: Settings | None = None,
) -> int:
    """同步 CLI 入口；Windows 下切换到 psycopg 支持的 SelectorEventLoop。

    `run_cli` 是异步函数，这里通过 `asyncio.run` 创建并关闭事件循环，
    再把它的返回值作为进程退出码交给 `__main__` 的 SystemExit。
    Windows 默认的 ProactorEventLoop 不被 psycopg 异步连接支持，所以
    先切换为 SelectorEventLoop 再运行。
    """
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(run_cli(argv, settings))


if __name__ == "__main__":
    raise SystemExit(main())
