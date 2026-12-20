"""离线业务指标命令：python -m app.stats handoff [--since ISO] [--until ISO]。"""

import argparse
import asyncio
import json
import sys

from app.config.settings import Settings, get_settings
from app.db.audit_stats import count_handoff_conversations
from app.db.database import Database
from app.stats.handoff import calculate_handoff_rate, parse_window


def _build_parser() -> argparse.ArgumentParser:
    """构建离线指标命令参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m app.stats",
        description="离线业务指标统计",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    handoff_parser = subparsers.add_parser("handoff", help="统计时间窗口内转人工率")
    handoff_parser.add_argument(
        "--since",
        default=None,
        help="窗口开始（包含），ISO 8601 且必须带时区，例如 2026-12-20T00:00:00+08:00",
    )
    handoff_parser.add_argument(
        "--until",
        default=None,
        help="窗口结束（不包含），ISO 8601 且必须带时区",
    )
    return parser


async def run_cli(
    argv: list[str] | None = None,
    settings: Settings | None = None,
) -> int:
    """异步执行命令并返回退出码：0 成功、1 数据库/查询错误、2 配置或参数错误。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = settings or get_settings()

    if args.command == "handoff":
        try:
            since, until = parse_window(args.since, args.until)
        except ValueError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2

        if not settings.database_url:
            print("错误: 未配置 DATABASE_URL，无法统计转人工率", file=sys.stderr)
            return 2

        database = Database(settings.database_url)
        try:
            try:
                await database.open()
            except Exception as exc:  # noqa: BLE001 - CLI 需要把连接失败转成可读错误
                print(f"错误: 无法连接数据库或初始化表结构: {exc}", file=sys.stderr)
                return 1
            try:
                counts = await count_handoff_conversations(
                    database, since=since, until=until
                )
            except Exception as exc:  # noqa: BLE001 - CLI 需要把查询失败转成可读错误
                print(f"错误: 统计审计事件失败: {exc}", file=sys.stderr)
                return 1
            report = calculate_handoff_rate(
                counts.eligible_conversations,
                counts.handoff_conversations,
                since=since,
                until=until,
            )
            print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False))
            return 0
        finally:
            await database.close()

    parser.error("未知命令")
    return 2


def main(
    argv: list[str] | None = None,
    settings: Settings | None = None,
) -> int:
    """同步 CLI 入口；Windows 下切换到 psycopg 支持的 SelectorEventLoop。"""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(run_cli(argv, settings))


if __name__ == "__main__":
    raise SystemExit(main())
