"""健康检查接口：用于探活和部署检查。"""

from fastapi import APIRouter

# APIRouter 相当于“一组路由”，最后在 main.py 里统一挂到应用上
router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    """探活接口：服务正常时固定返回 {"status": "ok"}。"""
    return {"status": "ok"}
