"""Mock 业务数据：仅用于本地开发和测试，不代表真实客户数据。"""

from typing import Any

# 订单号 -> 订单信息
MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "1001": {
        "order_id": "1001",
        "status": "已发货",
        "items": [{"name": "机械键盘", "quantity": 1}],
        "amount": 299.00,
        "created_at": "2026-12-10",
    },
    "1002": {
        "order_id": "1002",
        "status": "已签收",
        "items": [{"name": "蓝牙耳机", "quantity": 2}],
        "amount": 398.00,
        "created_at": "2026-12-01",
    },
    "1003": {
        "order_id": "1003",
        "status": "待发货",
        "items": [{"name": "显示器支架", "quantity": 1}],
        "amount": 159.00,
        "created_at": "2026-12-15",
    },
}

# 订单号 -> 物流信息；1003 故意没有物流记录，用于演示“暂无物流”
MOCK_LOGISTICS: dict[str, dict[str, Any]] = {
    "1001": {
        "carrier": "顺丰速运",
        "tracking_no": "SF1001001001",
        "events": [
            {"time": "2026-12-11 09:00", "description": "已揽收"},
            {"time": "2026-12-12 18:30", "description": "运输中"},
            {"time": "2026-12-13 08:15", "description": "派送中"},
        ],
    },
    "1002": {
        "carrier": "顺丰速运",
        "tracking_no": "SF1002002002",
        "events": [
            {"time": "2026-12-02 10:00", "description": "已揽收"},
            {"time": "2026-12-03 14:20", "description": "已签收"},
        ],
    },
}
