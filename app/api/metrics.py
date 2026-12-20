"""Prometheus 指标接口：供 Prometheus 定时抓取应用指标。"""

from fastapi import APIRouter, Depends, Request, Response

from app.api.auth import require_auth
from app.observability.metrics import Metrics

router = APIRouter(tags=["metrics"])


@router.get(
    "/metrics",
    include_in_schema=False,
    dependencies=[Depends(require_auth)],
)
async def get_metrics(request: Request) -> Response:
    """返回当前应用实例的 Prometheus 文本指标。"""
    metrics: Metrics = request.app.state.metrics
    content, media_type = metrics.render()
    return Response(content=content, media_type=media_type)
