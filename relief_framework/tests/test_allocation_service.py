from types import SimpleNamespace

from sentinel.services.allocation_service import run_allocation_for_resource


def _camp(camp_id: str, headcount: int, elderly: int) -> SimpleNamespace:
    return SimpleNamespace(
        camp_id=camp_id,
        headcount=headcount,
        elderly=elderly,
        disabled=0,
        maternal=0,
        infant=0,
        stock_food=0,
        stock_water=0,
        stock_medical=0,
        stock_infant_supplies=0,
    )


def test_officer_allocation_service_returns_comparable_strategies() -> None:
    rows = run_allocation_for_resource(
        [_camp("C1", 100, 25), _camp("C2", 150, 10)],
        resource="food",
        supply_pct=40,
    )

    assert len(rows) == 2
    assert "ranked 1 of 2" in rows[0]["reason"]
    assert {
        "baseline",
        "equity",
        "weighted_proportional",
        "no_floor",
        "hybrid",
    } == set(rows[0]["strategy_summary"])
    assert all(row["recommended_qty"] <= row["demand"] for row in rows)
    assert sum(row["recommended_qty"] for row in rows) <= rows[0]["supply"]
