
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from . import config


GROUP_ORDER = ("base", "elderly", "disabled", "maternal", "infant")
HYBRID_MINIMUM_COVERAGE = 0.05


def _numeric_column(camps: pd.DataFrame, column: str, default: float = 0.0) -> np.ndarray:
    if column not in camps:
        return np.full(len(camps), default, dtype=float)
    values = pd.to_numeric(camps[column], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(values), values, default)


def _camp_group_values(camps: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H = np.maximum(_numeric_column(camps, "H"), 0.0)
    if {"e", "d", "m", "f"}.issubset(camps.columns):
        e = np.maximum(_numeric_column(camps, "e"), 0.0)
        d = np.maximum(_numeric_column(camps, "d"), 0.0)
        m = np.maximum(_numeric_column(camps, "m"), 0.0)
        f = np.maximum(_numeric_column(camps, "f"), 0.0)
    else:
        e = np.zeros_like(H)
        d = np.zeros_like(H)
        m = np.zeros_like(H)
        f = np.zeros_like(H)
    return H, e, d, m, f


def priority_scores(camps: pd.DataFrame, resource: str) -> np.ndarray:
    """Compute the priority score P_i(r) for each camp."""
    resource_spec = config.RESOURCE_SPECS[resource]
    H, e, d, m, f = _camp_group_values(camps)
    b = np.maximum(H - (e + d + m + f), 0.0)
    weights = config.GROUP_WEIGHTS
    omega = {
        "base": weights["base"] * resource_spec.rho["base"],
        "elderly": weights["elderly"] * resource_spec.rho["elderly"],
        "disabled": weights["disabled"] * resource_spec.rho["disabled"],
        "maternal": weights["maternal"] * resource_spec.rho["maternal"],
        "infant": weights["infant"] * resource_spec.rho["infant"],
    }
    numerator = (
        omega["base"] * b
        + omega["elderly"] * e
        + omega["disabled"] * d
        + omega["maternal"] * m
        + omega["infant"] * f
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.divide(numerator, H)
    return np.where(H > 0, score, 0.0)


def demand(camps: pd.DataFrame, resource: str) -> np.ndarray:
    """Compute the total demand D_i(r) for each camp."""
    resource_spec = config.RESOURCE_SPECS[resource]
    H, e, d, m, f = _camp_group_values(camps)
    stock_col = f"stock_{resource}"
    if stock_col in camps.columns:
        stock = np.maximum(_numeric_column(camps, stock_col), 0.0)
    else:
        stock = np.zeros_like(H)
    requirement = config.HORIZON_DAYS * (
        resource_spec.nu0 * H
        + resource_spec.nu["elderly"] * e
        + resource_spec.nu["disabled"] * d
        + resource_spec.nu["maternal"] * m
        + resource_spec.nu["infant"] * f
    )
    return np.maximum(np.nan_to_num(requirement - stock, nan=0.0), 0.0)


def _round_allocation(
    x: np.ndarray,
    cap: float,
    D: np.ndarray,
    lower_bounds: np.ndarray | None = None,
    priorities: np.ndarray | None = None,
    camp_ids: list[str] | None = None,
) -> np.ndarray:
    """Round scarce allocations to whole units via deterministic largest remainder."""
    D = np.maximum(np.nan_to_num(np.asarray(D, dtype=float), nan=0.0), 0.0)
    x = np.clip(np.nan_to_num(np.asarray(x, dtype=float), nan=0.0), 0.0, D)
    if not np.isfinite(cap) or cap <= 0.0:
        return np.zeros_like(x)

    integer_cap = int(np.floor(cap + 1e-9))
    integer_demand = np.floor(D + 1e-9)
    rounded = np.minimum(np.floor(x + 1e-9), integer_demand)
    if lower_bounds is not None:
        minimum = np.minimum(
            np.ceil(np.maximum(np.asarray(lower_bounds, dtype=float), 0.0) - 1e-9),
            integer_demand,
        )
        rounded = np.maximum(rounded, minimum)
    rounded = rounded.astype(float)
    remainder = x - np.floor(x + 1e-9)

    if rounded.sum() > integer_cap:
        minimum = (
            np.zeros_like(rounded)
            if lower_bounds is None
            else np.minimum(
                np.ceil(
                    np.maximum(np.asarray(lower_bounds, dtype=float), 0.0) - 1e-9
                ),
                integer_demand,
            )
        )
        priority_values = (
            np.zeros(len(x), dtype=float)
            if priorities is None
            else np.nan_to_num(np.asarray(priorities, dtype=float), nan=0.0)
        )
        ids = camp_ids or [str(index) for index in range(len(x))]
        removal_order = sorted(
            range(len(x)),
            key=lambda index: (
                float(priority_values[index]),
                float(remainder[index]),
                str(ids[index]),
            ),
        )
        excess = int(rounded.sum() - integer_cap)
        for index in removal_order:
            removable = int(rounded[index] - minimum[index])
            if removable <= 0:
                continue
            removed = min(removable, excess)
            rounded[index] -= removed
            excess -= removed
            if excess == 0:
                break
        if excess:
            raise ValueError("Integer allocation lower bounds exceed the available supply.")

    priority_values = (
        np.zeros(len(x), dtype=float)
        if priorities is None
        else np.nan_to_num(np.asarray(priorities, dtype=float), nan=0.0)
    )
    ids = camp_ids or [str(index) for index in range(len(x))]
    order = sorted(
        range(len(x)),
        key=lambda index: (
            -float(remainder[index]),
            -float(priority_values[index]),
            str(ids[index]),
        ),
    )

    remaining = integer_cap - int(rounded.sum())
    for index in order:
        if remaining <= 0:
            break
        if rounded[index] < integer_demand[index]:
            rounded[index] += 1.0
            remaining -= 1

    # If caps prevent largest-remainder units from using all supply, distribute any
    # remaining whole units in deterministic priority order.
    fallback_order = sorted(
        range(len(x)),
        key=lambda index: (-float(priority_values[index]), str(ids[index])),
    )
    while remaining > 0:
        eligible = [index for index in fallback_order if rounded[index] < integer_demand[index]]
        if not eligible:
            break
        for index in eligible:
            if remaining <= 0:
                break
            rounded[index] += 1.0
            remaining -= 1
    return rounded


def _integer_feasible_floor(D: np.ndarray, supply: float, requested: float) -> float:
    """Reduce a coverage floor only as needed for whole-unit feasibility."""
    integer_demand = np.floor(np.maximum(np.asarray(D, dtype=float), 0.0) + 1e-9)
    budget = int(np.floor(max(supply, 0.0) + 1e-9))
    high = min(max(requested, 0.0), 1.0)
    minimum = np.ceil(high * np.maximum(D, 0.0) - 1e-9)
    minimum = np.minimum(minimum, integer_demand)
    if minimum.sum() <= budget:
        return high
    low = 0.0
    for _ in range(60):
        middle = (low + high) / 2.0
        minimum = np.ceil(middle * np.maximum(D, 0.0) - 1e-9)
        minimum = np.minimum(minimum, integer_demand)
        if minimum.sum() <= budget:
            low = middle
        else:
            high = middle
    return low


def _camp_ids(camps: pd.DataFrame) -> list[str]:
    if "camp_id" not in camps:
        return [str(index) for index in range(len(camps))]
    return camps["camp_id"].fillna("").astype(str).tolist()


def _rank_camps(camps: pd.DataFrame, P: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, int]:
    """Rank camps by priority, then vulnerable headcount, then camp id.

    The ranking is defined only over camps with positive shortfall (D > 0): zero-demand
    camps are excluded from the denominator and keep rank 0. This matches the allocation
    screen's requirement to show the number of camps that are actually in contention for the
    selected resource.
    """
    positive = np.asarray(D, dtype=float) > 0.0
    idx = np.arange(len(camps))
    ranked_idx = idx[positive]
    if ranked_idx.size == 0:
        return np.zeros(len(camps), dtype=int), 0

    vulnerable = np.zeros(len(camps), dtype=float)
    for group_name in ["e", "d", "m", "f"]:
        if group_name in camps.columns:
            vulnerable += camps[group_name].to_numpy(dtype=float)

    ordered = sorted(
        ranked_idx.tolist(),
        key=lambda i: (
            -float(P[i]),
            -float(vulnerable[i]),
            str(camps["camp_id"].iloc[i]),
        ),
    )
    ranks = np.zeros(len(camps), dtype=int)
    for rank_value, camp_index in enumerate(ordered, start=1):
        ranks[camp_index] = rank_value
    return ranks, int(ranked_idx.size)


def _build_result(camps: pd.DataFrame, resource: str, P: np.ndarray, D: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    # Deterministic tie-breaking: equal priority scores are ordered by higher vulnerable
    # headcount first and then by camp_id to keep the ranking reproducible across runs.
    ranks, rank_denominator = _rank_camps(camps, P, D)
    result = pd.DataFrame(
        {
            "camp_id": camps["camp_id"].tolist(),
            "H": camps["H"].to_numpy(dtype=float),
            "P": P,
            "D": D,
            "x": x,
            "coverage": np.divide(x, D, out=np.zeros_like(D, dtype=float), where=D > 0),
            "rank": ranks,
            "rank_denominator": rank_denominator,
        }
    )

    for group_name in ["e", "d", "m", "f", "b"]:
        if group_name in camps.columns:
            result[group_name] = camps[group_name].to_numpy(dtype=float)

    for key in ["base", "elderly", "disabled", "maternal", "infant"]:
        result[f"w_{key}"] = config.GROUP_WEIGHTS[key]
        result[f"rho_{key}"] = config.RESOURCE_SPECS[resource].rho[key]

    return result


def allocate_equity(camps: pd.DataFrame, resource: str, S: float, floor: float | None = None) -> pd.DataFrame:
    """Equity-weighted allocation solved as a linear program with a minimum floor.

    The default floor follows the configured PHI value, but callers can override it to
    evaluate the no-floor variant used in experiments.
    """
    P = priority_scores(camps, resource)
    D = demand(camps, resource)
    total_demand = float(np.sum(D))

    S = max(float(S), 0.0) if np.isfinite(S) else 0.0
    if total_demand <= 0.0 or S <= 0.0:
        result = _build_result(camps, resource, P, D, np.zeros_like(D))
        return result

    if S >= total_demand:
        x = D.copy()
        return _build_result(camps, resource, P, D, x)

    floor_value = config.PHI if floor is None else float(floor)
    phi_hat = _integer_feasible_floor(
        D,
        S,
        min(floor_value, S / total_demand),
    )
    bounds = [(max(phi_hat * demand_i, 0.0), demand_i) for demand_i in D]
    objective = -P.copy()
    constraints = np.ones((1, len(D)))
    lp = linprog(
        c=objective,
        A_ub=constraints,
        b_ub=np.array([S], dtype=float),
        bounds=bounds,
        method="highs",
    )
    if lp.success:
        x = np.clip(lp.x, 0.0, D)
    else:
        x = np.clip(np.maximum(phi_hat * D, 0.0), 0.0, D)

    x = _round_allocation(
        x,
        S,
        D,
        lower_bounds=phi_hat * D,
        priorities=P,
        camp_ids=_camp_ids(camps),
    )
    return _build_result(camps, resource, P, D, x)


def allocate_weighted_proportional(camps: pd.DataFrame, resource: str, S: float) -> pd.DataFrame:
    """Allocate in proportion to P_i * D_i, capped by the camp's demand."""
    P = priority_scores(camps, resource)
    D = demand(camps, resource)
    total_demand = float(np.sum(D))
    total_weighted = float(np.sum(P * D))

    S = max(float(S), 0.0) if np.isfinite(S) else 0.0
    if total_demand <= 0.0 or S <= 0.0:
        result = _build_result(camps, resource, P, D, np.zeros_like(D))
        return result

    if S >= total_demand:
        x = D.copy()
        return _build_result(camps, resource, P, D, x)

    if total_weighted <= 0.0:
        raw = S * D / total_demand
    else:
        raw = S * (P * D) / total_weighted
    x = _round_allocation(
        np.clip(raw, 0.0, D), S, D, priorities=P, camp_ids=_camp_ids(camps)
    )
    return _build_result(camps, resource, P, D, x)


def allocate_baseline(camps: pd.DataFrame, resource: str, S: float) -> pd.DataFrame:
    """Proportional allocation baseline capped by each camp's demand."""
    P = priority_scores(camps, resource)
    D = demand(camps, resource)
    total_demand = float(np.sum(D))

    S = max(float(S), 0.0) if np.isfinite(S) else 0.0
    if total_demand <= 0.0 or S <= 0.0:
        result = _build_result(camps, resource, P, D, np.zeros_like(D))
        return result

    if S >= total_demand:
        x = D.copy()
        return _build_result(camps, resource, P, D, x)

    raw = S * D / total_demand
    x = _round_allocation(
        np.clip(raw, 0.0, D), S, D, priorities=P, camp_ids=_camp_ids(camps)
    )
    return _build_result(camps, resource, P, D, x)


def allocate_hybrid(
    camps: pd.DataFrame,
    resource: str,
    S: float,
    minimum_coverage: float = HYBRID_MINIMUM_COVERAGE,
) -> pd.DataFrame:
    """Maximize priority-weighted allocation subject to a feasible access floor."""
    if not np.isfinite(minimum_coverage) or not 0.0 <= minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be finite and between 0 and 1.")
    P = priority_scores(camps, resource)
    D = demand(camps, resource)
    total_demand = float(np.sum(D))
    S = max(float(S), 0.0) if np.isfinite(S) else 0.0

    if total_demand <= 0.0 or S <= 0.0:
        return _build_result(camps, resource, P, D, np.zeros_like(D))
    if S >= total_demand:
        return _build_result(camps, resource, P, D, D.copy())

    feasible_floor = _integer_feasible_floor(
        D,
        S,
        min(minimum_coverage, S / total_demand),
    )
    lower_bounds = feasible_floor * D
    lp = linprog(
        c=-P.copy(),
        A_ub=np.ones((1, len(D))),
        b_ub=np.array([S], dtype=float),
        bounds=[
            (float(lower), float(upper))
            for lower, upper in zip(lower_bounds, D)
        ],
        method="highs",
    )
    x = (
        np.clip(lp.x, 0.0, D)
        if lp.success
        else np.clip(lower_bounds, 0.0, D)
    )
    x = _round_allocation(
        x,
        S,
        D,
        lower_bounds=lower_bounds,
        priorities=P,
        camp_ids=_camp_ids(camps),
    )
    return _build_result(camps, resource, P, D, x)
