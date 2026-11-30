"""Read-only portfolio projection from the paper account ledger."""

from decimal import Decimal
from uuid import UUID

from frontend.models import SavedStrategyVersion


def portfolio_snapshot(state):
    cash = Decimal(state["cash"])
    reserved = Decimal(0)
    positions = {}
    performance = {}
    version_ids = set()
    for order in state["orders"]:
        status = order["status"]
        if status == "pending":
            reserved += Decimal(order["reserved"])
            continue
        if status not in ("filled", "settled"):
            continue
        version_id = str(UUID(str(order["version_id"]))) if order.get("version_id") else None
        if version_id:
            version_ids.add(version_id)
        stats = performance.setdefault(
            version_id, {"fills": 0, "settled": 0, "realized_pnl": Decimal(0)}
        )
        stats["fills"] += 1
        quantity, cost = order["quantity"], Decimal(order["cost"])
        if status == "settled":
            stats["settled"] += 1
            payout = quantity if order["side"] == order["outcome"] else 0
            stats["realized_pnl"] += payout - cost
            continue
        key = (order["ticker"], order["side"])
        position = positions.setdefault(key, {"quantity": 0, "cost_basis": Decimal(0)})
        position["quantity"] += quantity
        position["cost_basis"] += cost
    labels = {
        str(version.id): f"{version.strategy.name} · v{version.version_number}"
        for version in SavedStrategyVersion.objects.filter(pk__in=version_ids).select_related(
            "strategy"
        )
    }
    return {
        "reserved_cash": str(reserved),
        "available_cash": str(cash - reserved),
        "positions": [
            {
                "ticker": ticker,
                "side": side,
                **data,
                "cost_basis": str(data["cost_basis"]),
                "average_cost": str(data["cost_basis"] / data["quantity"]),
            }
            for (ticker, side), data in sorted(positions.items())
        ],
        "strategies": [
            {
                "strategy": labels.get(version_id, "Strategy unavailable"),
                **stats,
                "realized_pnl": str(stats["realized_pnl"]),
            }
            for version_id, stats in performance.items()
        ],
    }
