"""转人工率指标与离线统计命令的单元测试。"""

from datetime import datetime, timezone

import pytest

from app.config.settings import Settings
from app.stats.__main__ import run_cli
from app.stats.handoff import (
    calculate_handoff_rate,
    parse_iso_datetime,
    parse_window,
)


def test_calculate_handoff_rate_uses_session_counts_and_window() -> None:
    since = datetime(2026, 12, 20, tzinfo=timezone.utc)
    until = datetime(2026, 12, 21, tzinfo=timezone.utc)

    report = calculate_handoff_rate(4, 1, since=since, until=until)

    assert report.eligible_conversations == 4
    assert report.handoff_conversations == 1
    assert report.handoff_rate == 0.25
    assert report.since == since
    assert report.until == until


def test_calculate_handoff_rate_rounds_to_four_decimals() -> None:
    assert calculate_handoff_rate(3, 2).handoff_rate == 0.6667
    assert calculate_handoff_rate(4, 0).handoff_rate == 0.0


def test_calculate_handoff_rate_returns_none_when_no_eligible_sessions() -> None:
    report = calculate_handoff_rate(0, 0)

    assert report.eligible_conversations == 0
    assert report.handoff_conversations == 0
    assert report.handoff_rate is None


def test_calculate_handoff_rate_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError, match="不能为负数"):
        calculate_handoff_rate(-1, 0)
    with pytest.raises(ValueError, match="不能大于"):
        calculate_handoff_rate(1, 2)


def test_parse_window_requires_timezone_and_ordering() -> None:
    start = parse_iso_datetime("2026-12-20T00:00:00Z")
    end = parse_iso_datetime("2026-12-20T08:00:00+08:00")

    assert start == end
    assert start.tzinfo is not None
    assert parse_window(None, None) == (None, None)

    with pytest.raises(ValueError, match="时区"):
        parse_iso_datetime("2026-12-20T00:00:00")
    with pytest.raises(ValueError, match="必须早于"):
        parse_window("2026-12-20T00:00:00Z", "2026-12-20T00:00:00Z")
    with pytest.raises(ValueError, match="ISO 8601"):
        parse_iso_datetime("not-a-date")


async def test_run_cli_requires_database_url(capsys: pytest.CaptureFixture[str]) -> None:
    code = await run_cli(["handoff"], settings=Settings(database_url=""))

    captured = capsys.readouterr()
    assert code == 2
    assert "未配置 DATABASE_URL" in captured.err


async def test_run_cli_rejects_invalid_window(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = await run_cli(
        ["handoff", "--since", "2026-12-20T00:00:00"],
        settings=Settings(database_url="postgresql://unused"),
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "时区" in captured.err
