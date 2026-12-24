"""评测集数据模型：用例、期望检查项与评测报告。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.llm.base import LLMResponse

Dimension = Literal["knowledge", "tool", "handoff", "guardrail", "loop", "multi_turn"]
EvalMode = Literal["replay", "live"]


class EvalExpectation(BaseModel):
    """一条用例执行后的可验证期望。"""

    model_config = ConfigDict(extra="forbid")

    handoff: bool | None = None
    reply_contains: list[str] = Field(default_factory=list)
    reply_contains_any: list[str] = Field(default_factory=list)
    reply_not_contains: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    required_events: list[str] = Field(default_factory=list)
    forbidden_events: list[str] = Field(default_factory=list)
    llm_calls: int | None = Field(default=None, ge=0)
    require_citation: bool = False


class EvalCase(BaseModel):
    """一条黄金评测用例。

    script 是按顺序回放的模型响应；turns 是同一会话中的多轮用户消息。
    modes 指定用例适用的评测模式；live_expect 可选，live 模式下覆盖 expect。
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    dimension: Dimension
    turns: list[str] = Field(min_length=1)
    script: list[LLMResponse] = Field(default_factory=list)
    expect: EvalExpectation = Field(default_factory=EvalExpectation)
    modes: list[EvalMode] = Field(
        default_factory=lambda: ["replay", "live"], min_length=1
    )
    live_expect: EvalExpectation | None = None
    max_input_chars: int | None = Field(default=None, ge=1)


class CaseResult(BaseModel):
    """单条用例的执行结果与失败原因。"""

    case_id: str
    dimension: Dimension
    passed: bool
    failures: list[str] = Field(default_factory=list)
    replies: list[str] = Field(default_factory=list)
    handoff: bool = False
    llm_calls: int = 0
    tools: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)


class DimensionStats(BaseModel):
    """按维度汇总的通过率。"""

    total: int
    passed: int
    pass_rate: float


class EvalReport(BaseModel):
    """一次评测运行的完整报告。"""

    total: int
    passed: int
    failed: int
    pass_rate: float
    dimensions: dict[str, DimensionStats]
    results: list[CaseResult]
    skipped: int = 0
    skipped_case_ids: list[str] = Field(default_factory=list)
