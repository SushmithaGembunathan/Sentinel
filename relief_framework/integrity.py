from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from . import config

ANOMALY_TYPES = ("duplicate", "missing_assessment", "inflated_amount")
INFLATION_MULTIPLIER = 2.5
MODIFIED_ZSCORE_THRESHOLD = 3.5
LOG_AMOUNT_FALSE_POSITIVE_RATE = 0.05


def _valid_amounts(payments: pd.DataFrame) -> pd.Series:
    if "amount" not in payments:
        return pd.Series(False, index=payments.index, dtype=bool)
    amounts = pd.to_numeric(payments["amount"], errors="coerce")
    return amounts.notna() & np.isfinite(amounts) & (amounts > 0)


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalized_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def detect_duplicate_payments(
    payments: pd.DataFrame, window_days: int = config.PAYMENT_DUPLICATE_WINDOW_DAYS
) -> Tuple[List[str], str]:
    """Flag matching payments sharing beneficiary/event or bank identity.

    Two records with different valid assessment references are treated as separate
    damage events even if the amounts and dates are similar.
    """
    required = {"payment_id", "amount", "date"}
    if payments.empty or not required.issubset(payments.columns):
        return [], "No complete payment pairs available for duplicate checks."

    flagged: set[str] = set()
    reasons: List[str] = []
    valid_amount = _valid_amounts(payments)
    valid_dates = pd.to_datetime(payments.get("date"), errors="coerce")
    valid = payments.loc[valid_amount & valid_dates.notna()].copy()
    valid["_date"] = valid_dates.loc[valid.index]
    valid["_amount"] = pd.to_numeric(valid["amount"], errors="coerce")

    indexes: dict[str, list[int]] = defaultdict(list)
    for index, row in valid.iterrows():
        beneficiary = _normalized_text(row.get("beneficiary_id", ""))
        disaster = _normalized_text(row.get("disaster_id", row.get("camp_id", "")))
        bank_hash = _normalized_text(row.get("bank_hash", ""))
        if beneficiary:
            indexes[_stable_hash(f"beneficiary:{beneficiary}\x1f{disaster}")].append(index)
        if bank_hash:
            indexes[_stable_hash(f"bank:{bank_hash}")].append(index)

    checked: set[frozenset[str]] = set()
    for indexes_for_identity in indexes.values():
        ordered = valid.loc[indexes_for_identity].sort_values("_date")
        previous_rows: list[tuple[int, pd.Series]] = []
        for index, current in ordered.iterrows():
            date = current["_date"]
            previous_rows = [
                (prev_index, prev)
                for prev_index, prev in previous_rows
                if (date - prev["_date"]).days <= window_days
            ]
            for prev_index, previous in previous_rows:
                prev_id = str(previous["payment_id"])
                current_id = str(current["payment_id"])
                pair = frozenset((prev_id, current_id))
                if pair in checked:
                    continue
                checked.add(pair)
                if not np.isclose(previous["_amount"], current["_amount"]):
                    continue
                if (
                    "damage_category" in valid.columns
                    and previous.get("damage_category") != current.get("damage_category")
                ):
                    continue
                prior_assessment = _normalized_text(previous.get("assessment_id", ""))
                current_assessment = _normalized_text(current.get("assessment_id", ""))
                if prior_assessment and current_assessment and prior_assessment != current_assessment:
                    continue
                flagged.update((prev_id, current_id))
                reasons.append(
                    f"Duplicate payment pair for {prev_id} and {current_id} "
                    f"within {window_days} days."
                )
            previous_rows.append((index, current))
    reason = "; ".join(reasons) if reasons else "No duplicate payment patterns detected."
    return sorted(flagged), reason


def detect_missing_assessment(payments: pd.DataFrame, assessments: pd.DataFrame) -> Tuple[List[str], str]:
    """Flag payments missing an assessment reference or using a nonexistent assessment ID."""
    if payments.empty or "payment_id" not in payments:
        return [], "No payment IDs available for assessment checks."
    valid_ids = (
        set(assessments["assessment_id"].dropna().astype(str).str.strip())
        if "assessment_id" in assessments
        else set()
    )
    if "assessment_id" not in payments:
        missing = payments
    else:
        references = payments["assessment_id"].astype("string").str.strip()
        missing = payments[
            references.isna()
            | references.eq("")
            | ~references.isin(valid_ids)
        ]
    flagged = sorted(missing["payment_id"].astype(str).tolist())
    reason = (
        "Missing or invalid assessment references detected."
        if flagged
        else "All payments have valid assessment references."
    )
    return flagged, reason


def detect_zscore_outliers(payments: pd.DataFrame, threshold: float = 3.0) -> Tuple[List[str], str]:
    """Flag payment amounts that are z-score outliers within each damage category."""
    if payments.empty or not {"payment_id", "damage_category", "amount"}.issubset(payments):
        return [], "No complete amount records available for z-score checks."
    flagged: set[str] = set()
    reasons: List[str] = []
    valid = payments.loc[_valid_amounts(payments)].copy()
    for category, group in valid.dropna(subset=["damage_category"]).groupby("damage_category"):
        amounts = pd.to_numeric(group["amount"], errors="coerce").to_numpy(dtype=float)
        if amounts.size < 3:
            continue
        mean = float(np.mean(amounts))
        std = float(np.std(amounts, ddof=0))
        if np.isclose(std, 0.0):
            continue
        z_scores = np.abs((amounts - mean) / std)
        for payment_id, z_score in zip(group["payment_id"].astype(str), z_scores):
            if z_score > threshold:
                flagged.add(payment_id)
                reasons.append(f"Outlier amount in category {category}: payment {payment_id} has |z|={z_score:.2f}.")
    reason = "; ".join(reasons) if reasons else "No outlier payments detected."
    return sorted(flagged), reason


def detect_modified_zscore_outliers(
    payments: pd.DataFrame, threshold: float = MODIFIED_ZSCORE_THRESHOLD
) -> Tuple[List[str], str]:
    """Evaluate inflated amounts with the median/MAD modified z-score."""
    if payments.empty or not {"payment_id", "damage_category", "amount"}.issubset(payments):
        return [], "No complete amount records available for modified-z checks."
    flagged: set[str] = set()
    reasons: List[str] = []
    valid = payments.loc[_valid_amounts(payments)].copy()
    for category, group in valid.dropna(subset=["damage_category"]).groupby("damage_category"):
        amounts = pd.to_numeric(group["amount"], errors="coerce").to_numpy(dtype=float)
        if amounts.size < 3:
            continue
        median = float(np.median(amounts))
        mad = float(np.median(np.abs(amounts - median)))
        if np.isclose(mad, 0.0):
            continue
        scores = np.abs(0.6745 * (amounts - median) / mad)
        for payment_id, score in zip(group["payment_id"].astype(str), scores):
            if score > threshold:
                flagged.add(payment_id)
                reasons.append(
                    f"Modified-z outlier in category {category}: "
                    f"payment {payment_id} has |z|={score:.2f}."
                )
    reason = "; ".join(reasons) if reasons else "No modified-z outliers detected."
    return sorted(flagged), reason


def calibrate_log_amount_thresholds(
    clean_reference: pd.DataFrame,
    false_positive_rate: float = LOG_AMOUNT_FALSE_POSITIVE_RATE,
) -> dict[str, float]:
    """Fit category-specific upper amount cutoffs on clean calibration data only."""
    if not 0.0 < false_positive_rate < 1.0:
        raise ValueError("false_positive_rate must be between 0 and 1.")
    if not {"damage_category", "amount"}.issubset(clean_reference.columns):
        raise ValueError("clean_reference requires damage_category and amount columns.")
    thresholds: dict[str, float] = {}
    valid = clean_reference.loc[_valid_amounts(clean_reference)].dropna(
        subset=["damage_category"]
    )
    quantile = 1.0 - false_positive_rate
    for category, group in valid.groupby("damage_category"):
        log_amounts = np.log(pd.to_numeric(group["amount"], errors="coerce").to_numpy())
        if len(log_amounts) < 20:
            continue
        thresholds[str(category)] = float(np.exp(np.quantile(log_amounts, quantile)))
    return thresholds


def detect_calibrated_log_amounts(
    payments: pd.DataFrame, thresholds: dict[str, float]
) -> Tuple[List[str], str]:
    """Flag amounts above clean-training category cutoffs, without refitting on test data."""
    if payments.empty or not {"payment_id", "damage_category", "amount"}.issubset(payments):
        return [], "No complete amount records available for calibrated checks."
    valid = payments.loc[_valid_amounts(payments)].dropna(subset=["damage_category"])
    flagged: list[str] = []
    for category, group in valid.groupby("damage_category"):
        cutoff = thresholds.get(str(category))
        if cutoff is None:
            continue
        flagged.extend(
            group.loc[group["amount"].astype(float) > cutoff, "payment_id"].astype(str)
        )
    reason = (
        "Amounts exceed independent clean-data category cutoffs."
        if flagged
        else "No amounts exceed independent clean-data category cutoffs."
    )
    return sorted(set(flagged)), reason


def inject_anomalies(
    df: pd.DataFrame,
    rng: np.random.Generator | None = None,
    rates: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """Inject labelled duplicates, missing-assessment records and inflated amounts."""
    rng = config.RNG if rng is None else rng
    if rates is None:
        rates = {"duplicate": 0.03, "missing_assessment": 0.03, "inflated_amount": 0.03}

    df = df.copy().reset_index(drop=True)
    df["ground_truth_duplicate"] = False
    df["ground_truth_missing_assessment"] = False
    df["ground_truth_inflated_amount"] = False

    if not df.empty:
        original_count = len(df)
        duplicate_idx = rng.choice(df.index, size=max(1, int(len(df) * rates["duplicate"])), replace=False)
        duplicate_rows: list[pd.Series] = []
        for idx in duplicate_idx:
            row = df.loc[idx].copy()
            row["payment_id"] = f"{row['payment_id']}_dup"
            row["beneficiary_id"] = row["beneficiary_id"]
            row["date"] = pd.Timestamp(row["date"]) + pd.Timedelta(days=1)
            row["ground_truth_duplicate"] = True
            duplicate_rows.append(row)
        if duplicate_rows:
            df = pd.concat([df, pd.DataFrame(duplicate_rows)], ignore_index=True)

        source_indices = np.arange(original_count)
        missing_count = min(
            len(source_indices),
            max(1, int(len(df) * rates["missing_assessment"])),
        )
        missing_indices = rng.choice(source_indices, size=missing_count, replace=False)
        for idx in missing_indices:
            df.loc[idx, "assessment_id"] = None
            df.loc[idx, "ground_truth_missing_assessment"] = True

        available = np.setdiff1d(source_indices, missing_indices)
        inflated_count = min(
            len(available),
            max(1, int(len(df) * rates["inflated_amount"])),
        )
        inflated_idx = rng.choice(available, size=inflated_count, replace=False)
        for idx in inflated_idx:
            df.loc[idx, "amount"] = float(df.loc[idx, "amount"]) * INFLATION_MULTIPLIER
            df.loc[idx, "ground_truth_inflated_amount"] = True

    return df


def evaluate_detection(df: pd.DataFrame, flags: Dict[str, Iterable[str]]) -> Dict[str, Dict[str, float]]:
    """Return record-level precision, recall, F1, FPR, and confusion counts."""
    summary: Dict[str, Dict[str, float]] = {}
    overall_true: set[str] = set()
    overall_flagged: set[str] = set()
    all_ids = set(df["payment_id"].astype(str)) if "payment_id" in df else set()

    for anomaly_name in ANOMALY_TYPES:
        true_label = f"ground_truth_{anomaly_name}"
        if true_label not in df or "payment_id" not in df:
            true_ids: set[str] = set()
        else:
            true_ids = set(df.loc[df[true_label] == True, "payment_id"].astype(str))
        flagged_ids = set(str(payment_id) for payment_id in flags.get(anomaly_name, []))
        tp = len(true_ids & flagged_ids)
        fp = len(flagged_ids - true_ids)
        fn = len(true_ids - flagged_ids)
        tn = len(all_ids - true_ids - flagged_ids)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summary[anomaly_name] = {
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "tn": float(tn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        }
        overall_true |= true_ids
        overall_flagged |= flagged_ids

    overall_tp = len(overall_true & overall_flagged)
    overall_fp = len(overall_flagged - overall_true)
    overall_fn = len(overall_true - overall_flagged)
    overall_tn = len(all_ids - overall_true - overall_flagged)
    overall_precision = overall_tp / (overall_tp + overall_fp) if overall_tp + overall_fp else 0.0
    overall_recall = overall_tp / (overall_tp + overall_fn) if overall_tp + overall_fn else 0.0
    summary["overall"] = {
        "tp": float(overall_tp),
        "fp": float(overall_fp),
        "fn": float(overall_fn),
        "tn": float(overall_tn),
        "precision": overall_precision,
        "recall": overall_recall,
        "f1": 2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if overall_precision + overall_recall
        else 0.0,
        "false_positive_rate": overall_fp / (overall_fp + overall_tn)
        if overall_fp + overall_tn
        else 0.0,
    }
    return summary


@dataclass(frozen=True)
class _IndexedPayment:
    payment_id: str
    amount: float
    date: pd.Timestamp
    assessment_id: str
    category: str


class IncrementalIntegrityChecker:
    """Maintain duplicate and amount statistics for constant-time insert checks."""

    def __init__(
        self,
        valid_assessment_ids: Iterable[str] = (),
        window_days: int = config.PAYMENT_DUPLICATE_WINDOW_DAYS,
        zscore_threshold: float = 3.0,
    ) -> None:
        self.valid_assessment_ids = {
            normalized
            for value in valid_assessment_ids
            if (normalized := _normalized_text(value))
        }
        self.window_days = window_days
        self.zscore_threshold = zscore_threshold
        self._beneficiary_disaster: dict[str, list[_IndexedPayment]] = defaultdict(list)
        self._bank_hash: dict[str, list[_IndexedPayment]] = defaultdict(list)
        self._moments: dict[str, tuple[int, float, float]] = {}

    @staticmethod
    def _duplicate_keys(payment: dict[str, object]) -> tuple[str | None, str | None]:
        beneficiary = _normalized_text(payment.get("beneficiary_id", ""))
        disaster = _normalized_text(
            payment.get("disaster_id", payment.get("camp_id", ""))
        )
        beneficiary_key = (
            _stable_hash(f"{beneficiary}\x1f{disaster}")
            if beneficiary and disaster
            else None
        )
        bank_hash = _normalized_text(payment.get("bank_hash", ""))
        bank_key = _stable_hash(bank_hash) if bank_hash else None
        return beneficiary_key, bank_key

    def add_existing(self, payment: dict[str, object]) -> None:
        """Index a historical record without returning detector flags."""
        self._validate_payment(payment)
        self._update(payment)

    def check_and_add(self, payment: dict[str, object]) -> dict[str, list[str]]:
        """Check one record against prior state, then add it to the running index."""
        self._validate_payment(payment)
        beneficiary_key, bank_key = self._duplicate_keys(payment)
        candidates = (
            list(self._beneficiary_disaster.get(beneficiary_key, ()))
            if beneficiary_key is not None
            else []
        )
        if bank_key is not None:
            candidates.extend(self._bank_hash.get(bank_key, ()))

        amount = float(payment["amount"])
        date = pd.Timestamp(payment["date"])
        duplicate_ids = sorted({
            candidate.payment_id
            for candidate in candidates
            if np.isclose(candidate.amount, amount)
            and abs((date - candidate.date).days) <= self.window_days
            and candidate.category == str(payment.get("damage_category", ""))
            and (
                not candidate.assessment_id
                or not _normalized_text(payment.get("assessment_id", ""))
                or candidate.assessment_id
                == _normalized_text(payment.get("assessment_id", ""))
            )
        })

        assessment_id = payment.get("assessment_id")
        normalized_assessment = _normalized_text(assessment_id)
        missing_assessment = (
            assessment_id is None
            or pd.isna(assessment_id)
            or not normalized_assessment
            or (
                self.valid_assessment_ids
                and normalized_assessment not in self.valid_assessment_ids
            )
        )

        category = str(payment["damage_category"])
        count, mean, m2 = self._moments.get(category, (0, 0.0, 0.0))
        outlier = False
        if count >= 3:
            std = float(np.sqrt(m2 / count))
            if not np.isclose(std, 0.0):
                outlier = abs((amount - mean) / std) > self.zscore_threshold

        self._update(payment)
        current_id = str(payment["payment_id"])
        return {
            "duplicate": sorted(set(duplicate_ids + ([current_id] if duplicate_ids else []))),
            "missing_assessment": [current_id] if missing_assessment else [],
            "inflated_amount": [current_id] if outlier else [],
        }

    def _update(self, payment: dict[str, object]) -> None:
        beneficiary_key, bank_key = self._duplicate_keys(payment)
        entry = _IndexedPayment(
            payment_id=str(payment["payment_id"]),
            amount=float(payment["amount"]),
            date=pd.Timestamp(payment["date"]),
            assessment_id=_normalized_text(payment.get("assessment_id", "")),
            category=str(payment["damage_category"]),
        )
        if beneficiary_key is not None:
            self._beneficiary_disaster[beneficiary_key].append(entry)
        if bank_key is not None:
            self._bank_hash[bank_key].append(entry)

        category = str(payment["damage_category"])
        count, mean, m2 = self._moments.get(category, (0, 0.0, 0.0))
        count += 1
        delta = entry.amount - mean
        mean += delta / count
        m2 += delta * (entry.amount - mean)
        self._moments[category] = (count, mean, m2)

    @staticmethod
    def _validate_payment(payment: dict[str, object]) -> None:
        required = ("payment_id", "amount", "damage_category", "date")
        missing = [
            key
            for key in required
            if key not in payment
            or payment[key] is None
            or (key != "amount" and pd.isna(payment[key]))
        ]
        if missing:
            raise ValueError(f"Payment is missing required fields: {', '.join(missing)}.")
        try:
            amount = float(payment["amount"])
            date = pd.Timestamp(payment["date"])
        except (TypeError, ValueError) as error:
            raise ValueError("Payment amount or date is invalid.") from error
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError("Payment amount must be a finite positive number.")
        if pd.isna(date):
            raise ValueError("Payment amount or date is invalid.")


__all__ = [
    "ANOMALY_TYPES",
    "INFLATION_MULTIPLIER",
    "detect_duplicate_payments",
    "detect_missing_assessment",
    "detect_zscore_outliers",
    "detect_modified_zscore_outliers",
    "calibrate_log_amount_thresholds",
    "detect_calibrated_log_amounts",
    "inject_anomalies",
    "evaluate_detection",
    "IncrementalIntegrityChecker",
]
