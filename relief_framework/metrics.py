from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config
from .allocation import priority_scores


def coverage_from_allocation(allocation: pd.DataFrame) -> np.ndarray:
    """Compute the camp-level coverage ratio for a given allocation result."""
    D = pd.to_numeric(allocation["D"], errors="coerce").to_numpy(dtype=float)
    x = pd.to_numeric(allocation["x"], errors="coerce").to_numpy(dtype=float)
    valid_demand = np.isfinite(D) & (D > 0)
    safe_x = np.where(np.isfinite(x), x, 0.0)
    coverage = np.divide(
        safe_x,
        D,
        out=np.zeros_like(D, dtype=float),
        where=valid_demand,
    )
    return np.clip(coverage, 0.0, 1.0)


def _group_counts(camps: pd.DataFrame, column: str) -> np.ndarray:
    if column not in camps:
        return np.zeros(len(camps), dtype=float)
    values = pd.to_numeric(camps[column], errors="coerce").to_numpy(dtype=float)
    return np.maximum(np.nan_to_num(values, nan=0.0), 0.0)


def vwc(camps: pd.DataFrame, allocation: pd.DataFrame) -> float:
    """Weighted coverage value (VWC) from the paper's definition."""
    c = coverage_from_allocation(allocation)
    priority_v = sum(_group_counts(camps, name) for name in ("e", "d", "m", "f"))
    has_demand = (
        pd.to_numeric(allocation["D"], errors="coerce").to_numpy(dtype=float) > 0
    )
    effective_weights = np.where(has_demand, priority_v, 0.0)
    denom = np.sum(effective_weights)
    if denom <= 0:
        return 0.0
    return float(np.sum(effective_weights * c) / denom)


def base_group_coverage(camps: pd.DataFrame, allocation: pd.DataFrame) -> float:
    """Coverage of non-priority residents (the base group b = H - (e+d+m+f))."""
    c = coverage_from_allocation(allocation)
    if "b" in camps.columns:
        base = _group_counts(camps, "b")
    else:
        base = np.maximum(
            _group_counts(camps, "H")
            - sum(_group_counts(camps, name) for name in ("e", "d", "m", "f")),
            0.0,
        )
    has_demand = (
        pd.to_numeric(allocation["D"], errors="coerce").to_numpy(dtype=float) > 0
    )
    effective_base = np.where(has_demand, base, 0.0)
    denom = float(np.sum(effective_base))
    if denom <= 0:
        return 0.0
    return float(np.sum(effective_base * c) / denom)


def min_coverage(allocation: pd.DataFrame) -> float:
    """Minimum coverage across all camps with positive demand, including zeros."""
    c = coverage_from_allocation(allocation)
    D = pd.to_numeric(allocation["D"], errors="coerce").to_numpy(dtype=float)
    eligible = np.isfinite(D) & (D > 0)
    if not np.any(eligible):
        return 0.0
    return float(np.min(c[eligible]))


def min_positive_coverage(allocation: pd.DataFrame) -> float:
    """Minimum nonzero coverage among camps with positive demand."""
    coverage = coverage_from_allocation(allocation)
    positive = coverage[coverage > 0.0]
    return float(np.min(positive)) if positive.size else 0.0


def zero_allocation_camps(allocation: pd.DataFrame) -> int:
    """Count positive-demand camps receiving no allocation."""
    demand = pd.to_numeric(allocation["D"], errors="coerce").to_numpy(dtype=float)
    allocated = pd.to_numeric(allocation["x"], errors="coerce").to_numpy(dtype=float)
    eligible = np.isfinite(demand) & (demand > 0)
    zero = ~np.isfinite(allocated) | (allocated <= 0)
    return int(np.count_nonzero(eligible & zero))


def allocation_constraint_violations(
    allocation: pd.DataFrame, supply: float, tolerance: float = 1e-8
) -> dict[str, int]:
    """Count supply and per-camp demand constraint violations."""
    allocated = pd.to_numeric(allocation["x"], errors="coerce").to_numpy(dtype=float)
    demand = pd.to_numeric(allocation["D"], errors="coerce").to_numpy(dtype=float)
    invalid_or_over_demand = ~np.isfinite(allocated) | ~np.isfinite(demand) | (
        allocated > demand + tolerance
    )
    finite_allocated = np.where(np.isfinite(allocated), allocated, 0.0)
    return {
        "supply_violations": int(
            not np.isfinite(supply) or finite_allocated.sum() > supply + tolerance
        ),
        "demand_violations": int(np.count_nonzero(invalid_or_over_demand)),
    }


def sensitivity(camps: pd.DataFrame, resource: str, S: float) -> Tuple[float, float]:
    """Perturb each weight by ±25% and summarize Spearman sensitivity."""
    default_order = np.argsort(-priority_scores(camps, resource))
    default_ranks = np.empty_like(default_order)
    default_ranks[default_order] = np.arange(len(default_order))

    rho_values = []
    for weight_name in ["elderly", "disabled", "maternal", "infant", "base"]:
        for factor in (1.25, 0.75):
            weights = config.GROUP_WEIGHTS.copy()
            weights[weight_name] = config.GROUP_WEIGHTS[weight_name] * factor
            old = config.GROUP_WEIGHTS.copy()
            config.GROUP_WEIGHTS.update(weights)
            try:
                perturbed_order = np.argsort(-priority_scores(camps, resource))
                perturbed_ranks = np.empty_like(perturbed_order)
                perturbed_ranks[perturbed_order] = np.arange(len(perturbed_order))
                rho = spearmanr(default_ranks, perturbed_ranks).statistic
                rho_values.append(float(rho))
            finally:
                config.GROUP_WEIGHTS.clear()
                config.GROUP_WEIGHTS.update(old)

    if not rho_values:
        return 0.0, 0.0
    return float(np.mean(rho_values)), float(np.min(rho_values))


__all__ = [
    "coverage_from_allocation",
    "vwc",
    "base_group_coverage",
    "min_coverage",
    "min_positive_coverage",
    "zero_allocation_camps",
    "allocation_constraint_violations",
    "sensitivity",
]
