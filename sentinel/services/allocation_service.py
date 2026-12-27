from __future__ import annotations

import json
from typing import Iterable

import pandas as pd

from relief_framework import config
from relief_framework.allocation import (
    allocate_baseline,
    allocate_equity,
    allocate_hybrid,
    HYBRID_MINIMUM_COVERAGE,
    allocate_weighted_proportional,
    demand,
)
from relief_framework.metrics import (
    allocation_constraint_violations,
    min_coverage,
    vwc,
    zero_allocation_camps,
)

from sentinel.models import Camp


def camp_to_df(camp: Camp) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "camp_id": camp.camp_id,
            "H": camp.headcount,
            "e": camp.elderly,
            "d": camp.disabled,
            "m": camp.maternal,
            "f": camp.infant,
            "stock_food": camp.stock_food,
            "stock_water": camp.stock_water,
            "stock_medical": camp.stock_medical,
            "stock_infant_supplies": camp.stock_infant_supplies,
        }
    ])


def camps_to_df(camps: Iterable[Camp]) -> pd.DataFrame:
    rows = []
    for camp in camps:
        rows.append({
            "camp_id": camp.camp_id,
            "H": camp.headcount,
            "e": camp.elderly,
            "d": camp.disabled,
            "m": camp.maternal,
            "f": camp.infant,
            "stock_food": camp.stock_food,
            "stock_water": camp.stock_water,
            "stock_medical": camp.stock_medical,
            "stock_infant_supplies": camp.stock_infant_supplies,
        })
    return pd.DataFrame(rows)


def build_reason(camp: Camp, resource: str, allocation_row: dict) -> str:
    total = camp.elderly + camp.disabled + camp.maternal + camp.infant
    headcount = max(camp.headcount, 1)
    elderly_pct = (camp.elderly / headcount) * 100
    disabled_pct = (camp.disabled / headcount) * 100
    return (
        f"{elderly_pct:.0f}% elderly, {disabled_pct:.0f}% disabled; "
        f"ranked {int(allocation_row['rank'])} of "
        f"{int(allocation_row.get('rank_denominator', 0))}"
    )


def run_allocation_for_resource(camps: Iterable[Camp], resource: str, supply_pct: float) -> list[dict]:
    df = camps_to_df(camps)
    total_demand = float(demand(df, resource).sum())
    supply = (float(supply_pct) / 100.0) * total_demand
    allocations = {
        "baseline": allocate_baseline(df, resource, supply),
        "equity": allocate_equity(df, resource, supply),
        "weighted_proportional": allocate_weighted_proportional(df, resource, supply),
        "no_floor": allocate_equity(df, resource, supply, floor=0.0),
        "hybrid": allocate_hybrid(
            df,
            resource,
            supply,
            minimum_coverage=HYBRID_MINIMUM_COVERAGE,
        ),
    }
    summary = {
        strategy: {
            "vwc": vwc(df, allocation),
            "min_coverage": min_coverage(allocation),
            "zero_allocation_camps": zero_allocation_camps(allocation),
            **allocation_constraint_violations(allocation, supply),
        }
        for strategy, allocation in allocations.items()
    }
    results = []
    equity = allocations["equity"]
    for _, row in equity.iterrows():
        camp = next((c for c in camps if c.camp_id == row["camp_id"]), None)
        if camp is None:
            continue
        reason = build_reason(camp, resource, row.to_dict())
        camp_allocations = {
            strategy: allocation.loc[
                allocation["camp_id"] == row["camp_id"]
            ].iloc[0]
            for strategy, allocation in allocations.items()
        }
        results.append({
            "camp_id": row["camp_id"],
            "H": row["H"],
            "priority_score": float(row["P"]),
            "demand": float(row["D"]),
            "recommended_qty": float(row["x"]),
            "coverage": float(row["coverage"]),
            "baseline_qty": float(camp_allocations["baseline"]["x"]),
            "baseline_coverage": float(camp_allocations["baseline"]["coverage"]),
            "weighted_proportional_qty": float(camp_allocations["weighted_proportional"]["x"]),
            "no_floor_qty": float(camp_allocations["no_floor"]["x"]),
            "hybrid_qty": float(camp_allocations["hybrid"]["x"]),
            "hybrid_coverage": float(camp_allocations["hybrid"]["coverage"]),
            "rank": int(row["rank"]),
            "reason": reason,
            "supply": supply,
            "total_demand": total_demand,
            "strategy_summary": summary,
        })
    return results
