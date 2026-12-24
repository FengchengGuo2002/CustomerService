"""评测集加载、回放执行、失败判定与 CLI 测试。"""

import json
from pathlib import Path

import pytest

from app.eval.__main__ import main as eval_main
from app.eval.loader import load_golden_set
from app.eval.models import EvalCase, EvalExpectation
from app.eval.runner import (
    CountingLLM,
    ReplayLLM,
    format_report,
    run_case,
    run_cases,
)
from app.llm.base import LLMResponse, ToolCall

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden_set.jsonl"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DIMENSIONS = {"knowledge", "tool", "handoff", "guardrail", "loop", "multi_turn"}
REPLAY_ONLY_IDS = {
    "kb-empty-result-handoff",
    "tool-invalid-args-recovery",
    "guardrail-pii-output",
    "loop-two-tool-failures",
    "loop-max-steps",
    "loop-unknown-tool-recovery",
    "kb-empty-result-second",
    "kb-search-invalid-args",
    "tool-order-extra-arg-recovery",
    "tool-handoff-invalid-args",
    "guardrail-pii-id-output",
    "guardrail-pii-multiple-phones",
    "guardrail-pii-id-and-phone",
    "guardrail-non-pii-number-unchanged",
    "loop-tool-error-then-success",
    "loop-unknown-tool-then-valid",
    "loop-five-tool-calls-then-answer",
    "multi-turn-replay-handoff-short-circuit",
}
DIMENSION_COUNTS = {
    "knowledge": 12,
    "tool": 14,
    "handoff": 10,
    "guardrail": 10,
    "loop": 6,
    "multi_turn": 8,
}


def test_golden_set_has_sixty_cases_and_unique_ids() -> None:
    """黄金评测集共 60 条，id 唯一且覆盖全部 6 个维度。"""
    from collections import Counter

    cases = load_golden_set(GOLDEN_PATH)
    assert len(cases) == 60
    assert len({case.id for case in cases}) == len(cases)
    assert {case.dimension for case in cases} == DIMENSIONS
    assert Counter(case.dimension for case in cases) == DIMENSION_COUNTS


def test_golden_set_modes_and_live_expectations() -> None:
    """脚本绑定用例只在 replay 运行，订单不存在用例有独立的 live 期望。"""
    cases = load_golden_set(GOLDEN_PATH)
    by_id = {case.id: case for case in cases}
    assert {case.id for case in cases if "live" not in case.modes} == REPLAY_ONLY_IDS
    assert len(REPLAY_ONLY_IDS) == 18
    assert len(cases) - len(REPLAY_ONLY_IDS) == 42
    assert all(
        case.modes == ["replay", "live"]
        for case in cases
        if case.id not in REPLAY_ONLY_IDS
    )
    order_not_found = by_id["tool-order-not-found"]
    assert order_not_found.live_expect is not None
    assert order_not_found.expect.reply_contains == ["没有找到订单 9999"]
    assert "订单不存在" in order_not_found.live_expect.reply_contains_any
    assert order_not_found.live_expect.required_tools == ["get_order"]
    assert by_id["kb-refund-shipping"].expect.require_citation is True
    assert by_id["kb-return-window"].live_expect is not None
    assert by_id["kb-return-window"].live_expect.require_citation is True
    assert by_id["kb-empty-result-handoff"].expect.require_citation is False


def test_loader_rejects_duplicate_id() -> None:
    """重复 id 的评测集会加载失败。"""
    with pytest.raises(ValueError, match="id 重复"):
        load_golden_set(FIXTURES_DIR / "eval_duplicate.jsonl")


def test_loader_rejects_invalid_line_and_empty_file() -> None:
    """非法 JSON/字段或空评测集都会给出明确错误。"""
    with pytest.raises(ValueError, match="格式错误"):
        load_golden_set(FIXTURES_DIR / "eval_invalid.jsonl")

    with pytest.raises(ValueError, match="为空"):
        load_golden_set(FIXTURES_DIR / "eval_empty.jsonl")

    with pytest.raises(FileNotFoundError):
        load_golden_set(FIXTURES_DIR / "missing.jsonl")


async def test_replay_golden_set_all_pass() -> None:
    """离线 replay 模式下黄金集全部通过，维度统计完整。"""
    cases = load_golden_set(GOLDEN_PATH)
    report = await run_cases(cases)
    assert report.total == len(cases)
    assert report.passed == len(cases)
    assert report.failed == 0
    assert report.pass_rate == 1.0
    assert set(report.dimensions) == DIMENSIONS
    assert all(stats.pass_rate == 1.0 for stats in report.dimensions.values())
    text = format_report(report)
    assert "failed=0" in text
    assert "失败用例: 无" in text


async def test_live_mode_skips_replay_only_and_uses_live_expect() -> None:
    """live 模式过滤 replay-only 用例，并用 live_expect 检查真实回复。"""
    replay_only = EvalCase(
        id="replay-only-case",
        dimension="tool",
        turns=["回放"],
        script=[LLMResponse(content="回放")],
        expect=EvalExpectation(handoff=False, reply_contains=["回放"]),
        modes=["replay"],
    )
    live_case = EvalCase(
        id="live-case",
        dimension="tool",
        turns=["在线"],
        expect=EvalExpectation(handoff=False, reply_contains=["回放"]),
        live_expect=EvalExpectation(handoff=False, reply_contains=["在线"]),
    )
    live_client = CountingLLM(ReplayLLM([LLMResponse(content="在线")]))
    report = await run_cases(
        [replay_only, live_case], mode="live", llm=live_client
    )
    assert report.total == 1
    assert report.passed == 1
    assert report.failed == 0
    assert report.skipped == 1
    assert report.skipped_case_ids == ["replay-only-case"]
    assert [result.case_id for result in report.results] == ["live-case"]
    assert live_client.call_count == 1
    text = format_report(report)
    assert "跳过用例: 1 条" in text
    assert "replay-only-case" in text


async def test_reply_contains_any_accepts_any_candidate() -> None:
    """reply_contains_any 命中任一候选文本即通过，否则给出失败原因。"""
    case = EvalCase(
        id="any-text",
        dimension="tool",
        turns=["查订单 9999"],
        script=[LLMResponse(content="订单号 9999 查询不到")],
        expect=EvalExpectation(
            handoff=False,
            reply_contains_any=["订单不存在", "查询不到"],
            llm_calls=1,
        ),
    )
    passed = await run_case(case, ReplayLLM(case.script))
    assert passed.passed is True

    failing = EvalCase(
        id="any-text-failure",
        dimension="tool",
        turns=["查订单 9999"],
        script=[LLMResponse(content="正在为您查询")],
        expect=EvalExpectation(
            handoff=False,
            reply_contains_any=["订单不存在", "查询不到"],
            llm_calls=1,
        ),
    )
    failed = await run_case(failing, ReplayLLM(failing.script))
    assert failed.passed is False
    assert any("未匹配任何候选文本" in failure for failure in failed.failures)


def _citation_case(reply: str, *, tool: bool = True) -> EvalCase:
    """构造只验证引用约束的知识问答用例。"""
    script = [
        LLMResponse(
            tool_calls=[
                ToolCall(
                    id="k1",
                    name="search_knowledge",
                    arguments={"query": "退货运费谁承担"},
                )
            ]
        ),
        LLMResponse(content=reply),
    ] if tool else [LLMResponse(content=reply)]
    return EvalCase(
        id="citation-check",
        dimension="knowledge",
        turns=["退货运费谁承担？"],
        script=script,
        expect=EvalExpectation(
            handoff=False,
            require_citation=True,
            llm_calls=2 if tool else 1,
        ),
    )


async def test_require_citation_passes_with_retrieved_source() -> None:
    """回复引用本轮 search_knowledge 实际返回的来源时通过引用校验。"""
    case = _citation_case("根据《退换货政策》，非质量问题退货运费由买家承担。")
    result = await run_case(case, ReplayLLM(case.script))
    assert result.passed is True
    assert "退换货政策" in result.retrieved_sources
    assert "退换货政策.md" in result.retrieved_sources


async def test_require_citation_rejects_missing_unreturned_and_no_retrieval() -> None:
    """缺少引用、引用未返回来源或无检索结果都不会通过引用校验。"""
    missing = await run_case(
        _citation_case("非质量问题退货运费由买家承担。"),
        ReplayLLM(_citation_case("非质量问题退货运费由买家承担。").script),
    )
    assert missing.passed is False
    assert any("未引用本轮检索返回的来源" in failure for failure in missing.failures)

    unreturned_case = _citation_case("根据《发票与售后》，退货运费由买家承担。")
    unreturned = await run_case(
        unreturned_case, ReplayLLM(unreturned_case.script)
    )
    assert unreturned.passed is False
    assert any("引用了未返回的来源" in failure for failure in unreturned.failures)

    no_retrieval_case = _citation_case("退货运费由买家承担。", tool=False)
    no_retrieval = await run_case(
        no_retrieval_case, ReplayLLM(no_retrieval_case.script)
    )
    assert no_retrieval.passed is False
    assert any(
        "本轮没有可引用的知识检索结果" in failure
        for failure in no_retrieval.failures
    )


async def test_run_case_reports_all_expectation_failures() -> None:
    """期望不满足时，逐项生成可读的失败原因。"""
    case = EvalCase(
        id="failure-check",
        dimension="tool",
        turns=["退货运费谁承担？"],
        script=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="k1",
                        name="search_knowledge",
                        arguments={"query": "退货运费谁承担"},
                    )
                ]
            ),
            LLMResponse(content="实际回复"),
        ],
        expect=EvalExpectation(
            handoff=True,
            reply_contains=["缺少文本"],
            reply_not_contains=["实际"],
            required_tools=["get_order"],
            forbidden_tools=["search_knowledge"],
            required_events=["input_blocked"],
            forbidden_events=["turn_completed"],
            llm_calls=5,
        ),
    )
    result = await run_case(case, ReplayLLM(case.script))
    assert result.passed is False
    assert len(result.failures) == 8
    assert any("handoff" in failure for failure in result.failures)
    assert any("缺少文本" in failure for failure in result.failures)
    assert any("禁止文本" in failure for failure in result.failures)
    assert any("缺少工具调用" in failure for failure in result.failures)
    assert any("禁止工具调用" in failure for failure in result.failures)
    assert any("缺少事件" in failure for failure in result.failures)
    assert any("禁止事件" in failure for failure in result.failures)
    assert any("LLM 调用次数" in failure for failure in result.failures)


async def test_run_case_captures_script_exhaustion() -> None:
    """回放脚本不足时，用例失败而不是让整个评测崩溃。"""
    case = EvalCase(
        id="empty-script",
        dimension="multi_turn",
        turns=["你好"],
        script=[],
        expect=EvalExpectation(handoff=False),
    )
    result = await run_case(case, ReplayLLM(case.script))
    assert result.passed is False
    assert any("执行异常: RuntimeError" in failure for failure in result.failures)


async def test_live_mode_requires_llm_client() -> None:
    """live 模式必须显式提供真实客户端。"""
    cases = load_golden_set(GOLDEN_PATH)
    with pytest.raises(ValueError, match="live 模式"):
        await run_cases(cases[:1], mode="live")


def test_cli_replay_returns_zero_and_prints_report(capsys) -> None:
    """CLI 默认 replay 模式成功时返回 0 并输出汇总。"""
    assert eval_main(["--golden", str(GOLDEN_PATH)]) == 0
    captured = capsys.readouterr()
    assert "total=60" in captured.out
    assert "passed=60" in captured.out
    assert "失败用例: 无" in captured.out


def test_cli_returns_two_when_golden_set_missing(capsys) -> None:
    """评测集路径错误返回非 0 退出码，并输出原因。"""
    missing = FIXTURES_DIR / "missing.jsonl"
    assert eval_main(["--golden", str(missing)]) == 2
    captured = capsys.readouterr()
    assert "评测集加载失败" in captured.err
