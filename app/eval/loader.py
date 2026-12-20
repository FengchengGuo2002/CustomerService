"""JSONL 黄金评测集加载与校验。"""

import json
from pathlib import Path

from pydantic import ValidationError

from app.eval.models import EvalCase


def load_golden_set(path: Path) -> list[EvalCase]:
    """读取 JSONL 评测集；格式错误、id 重复或空集时抛出 ValueError。"""
    if not path.exists():
        raise FileNotFoundError(f"评测集文件不存在: {path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                data = json.loads(text)
                case = EvalCase.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"评测用例格式错误（第 {line_number} 行）: {exc}") from exc
            if case.id in seen_ids:
                raise ValueError(f"评测用例 id 重复: {case.id}")
            seen_ids.add(case.id)
            cases.append(case)

    if not cases:
        raise ValueError("评测集为空")
    return cases
