"""评测命令行入口：python -m app.eval [--golden PATH] [--live]。"""

import argparse
import asyncio
import sys
from pathlib import Path

from app.eval.loader import load_golden_set
from app.eval.runner import format_report, run_cases
from app.llm.factory import create_llm_client

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parents[2] / "evals" / "golden_set.jsonl"


def main(argv: list[str] | None = None) -> int:
    """解析参数、运行评测并返回进程退出码。"""
    parser = argparse.ArgumentParser(description="客服 Agent 评测集运行器")
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help="JSONL 黄金评测集路径",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="使用真实模型运行；需要配置 LLM_API_KEY",
    )
    args = parser.parse_args(argv)

    try:
        cases = load_golden_set(args.golden)
    except (OSError, ValueError) as exc:
        print(f"评测集加载失败: {exc}", file=sys.stderr)
        return 2

    live_llm = None
    if args.live:
        try:
            live_llm = create_llm_client()
        except ValueError as exc:
            print(f"live 模式配置错误: {exc}", file=sys.stderr)
            return 2

    report = asyncio.run(
        run_cases(cases, mode="live" if args.live else "replay", llm=live_llm)
    )
    print(format_report(report))
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
