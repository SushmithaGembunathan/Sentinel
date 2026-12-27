from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from relief_framework.integrity import (
    IncrementalIntegrityChecker,
    calibrate_log_amount_thresholds,
    detect_calibrated_log_amounts,
    detect_duplicate_payments,
    detect_missing_assessment,
    detect_modified_zscore_outliers,
    detect_zscore_outliers,
    evaluate_detection,
    inject_anomalies,
)


def _payment(
    payment_id: str,
    beneficiary_id: str,
    amount: float,
    date: str,
    assessment_id: str = "A1",
    bank_hash: str | None = None,
) -> dict[str, object]:
    return {
        "payment_id": payment_id,
        "beneficiary_id": beneficiary_id,
        "camp_id": "C1",
        "amount": amount,
        "damage_category": "food",
        "assessment_id": assessment_id,
        "date": pd.Timestamp(date),
        "bank_hash": bank_hash,
    }


def test_incremental_checker_flags_pair_missing_assessment_and_outlier() -> None:
    checker = IncrementalIntegrityChecker({"A1"})
    first = _payment("P1", "B1", 100.0, "2025-01-01")
    checker.add_existing(first)

    duplicate = _payment("P2", "B1", 100.0, "2025-01-02")
    assert checker.check_and_add(duplicate)["duplicate"] == ["P1", "P2"]

    missing = _payment("P3", "B2", 101.0, "2025-01-03", assessment_id="")
    assert checker.check_and_add(missing)["missing_assessment"] == ["P3"]

    for payment in (
        _payment("P4", "B4", 99.0, "2025-01-04"),
        _payment("P5", "B5", 100.0, "2025-01-05"),
    ):
        checker.add_existing(payment)
    outlier = _payment("P6", "B6", 1000.0, "2025-01-06")
    assert checker.check_and_add(outlier)["inflated_amount"] == ["P6"]


def test_incremental_checker_uses_bank_hash_lookup() -> None:
    checker = IncrementalIntegrityChecker({"A1"})
    checker.add_existing(
        _payment("P1", "B1", 75.0, "2025-01-01", bank_hash="same-bank")
    )
    result = checker.check_and_add(
        _payment("P2", "B2", 75.0, "2025-01-02", bank_hash="same-bank")
    )
    assert result["duplicate"] == ["P1", "P2"]


def test_inject_anomalies_does_not_concatenate_an_empty_frame() -> None:
    clean = pd.DataFrame(
        {
            "payment_id": [f"P{i}" for i in range(20)],
            "beneficiary_id": [f"B{i}" for i in range(20)],
            "camp_id": ["C1"] * 20,
            "amount": [100.0] * 20,
            "damage_category": ["food"] * 20,
            "assessment_id": [f"A{i}" for i in range(20)],
            "date": pd.date_range("2025-01-01", periods=20),
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        result = inject_anomalies(
            clean,
            rng=np.random.default_rng(42),
            rates={"duplicate": 0.1, "missing_assessment": 0.1, "inflated_amount": 0.1},
        )
    assert len(result) > len(clean)
    assert not [warning for warning in caught if issubclass(warning.category, FutureWarning)]


def test_duplicate_detector_pairs_same_event_but_not_legitimate_new_assessment() -> None:
    payments = pd.DataFrame(
        [
            _payment("P1", "B1", 100.0, "2025-01-01", assessment_id="A1"),
            _payment("P2", "B1", 100.0, "2025-01-02", assessment_id="A1"),
            _payment("P3", "B2", 100.0, "2025-01-01", assessment_id="A2"),
            _payment("P4", "B2", 100.0, "2025-01-02", assessment_id="A3"),
        ]
    )
    flagged, _ = detect_duplicate_payments(payments)
    assert flagged == ["P1", "P2"]


def test_missing_assessment_detects_blank_invalid_and_missing_columns() -> None:
    payments = pd.DataFrame(
        {
            "payment_id": ["P1", "P2", "P3"],
            "assessment_id": ["A1", "  ", "NOT-FOUND"],
        }
    )
    assessments = pd.DataFrame({"assessment_id": ["A1"]})
    assert detect_missing_assessment(payments, assessments)[0] == ["P2", "P3"]
    assert detect_missing_assessment(
        pd.DataFrame({"payment_id": ["P4"]}), assessments
    )[0] == ["P4"]


def test_outlier_detectors_and_independent_log_calibration() -> None:
    rng = np.random.default_rng(42)
    calibration = pd.DataFrame(
        {
            "payment_id": [f"C{i}" for i in range(400)],
            "damage_category": ["food"] * 400,
            "amount": rng.lognormal(np.log(180.0), 0.75, 400),
        }
    )
    thresholds = calibrate_log_amount_thresholds(calibration)
    evaluation = calibration.iloc[:80].copy().reset_index(drop=True)
    evaluation["payment_id"] = [f"E{i}" for i in range(len(evaluation))]
    evaluation["ground_truth_duplicate"] = False
    evaluation["ground_truth_missing_assessment"] = False
    evaluation["ground_truth_inflated_amount"] = False
    evaluation.loc[0, "amount"] = thresholds["food"] * 2.0
    evaluation.loc[0, "ground_truth_inflated_amount"] = True
    calibrated_flags, _ = detect_calibrated_log_amounts(evaluation, thresholds)
    assert "E0" in calibrated_flags
    assert len(calibrated_flags) < len(evaluation)
    assert detect_zscore_outliers(pd.DataFrame())[0] == []
    assert detect_modified_zscore_outliers(pd.DataFrame())[0] == []


def test_detection_metrics_include_f1_false_positive_rate_and_empty_case() -> None:
    df = pd.DataFrame(
        {
            "payment_id": ["P1", "P2", "P3"],
            "ground_truth_duplicate": [True, False, False],
            "ground_truth_missing_assessment": [False, False, False],
            "ground_truth_inflated_amount": [False, False, False],
        }
    )
    result = evaluate_detection(df, {"duplicate": ["P1", "P2"]})
    assert result["duplicate"]["tp"] == 1
    assert result["duplicate"]["fp"] == 1
    assert result["duplicate"]["fn"] == 0
    assert result["duplicate"]["f1"] == 2 / 3
    assert result["duplicate"]["false_positive_rate"] == 0.5
    empty = evaluate_detection(pd.DataFrame(), {})
    assert empty["overall"]["precision"] == 0
    assert empty["overall"]["recall"] == 0


def test_malformed_records_are_safe_or_raise_a_clear_validation_error() -> None:
    assessments = pd.DataFrame({"assessment_id": ["A1"]})
    assert detect_missing_assessment(
        pd.DataFrame({"assessment_id": [None]}), assessments
    )[0] == []
    assert detect_duplicate_payments(pd.DataFrame())[0] == []

    checker = IncrementalIntegrityChecker({"A1"})
    with pytest.raises(ValueError, match="finite positive number"):
        checker.check_and_add(_payment("P1", "B1", np.nan, "2025-01-01"))
    with pytest.raises(ValueError, match="amount or date is invalid"):
        checker.check_and_add(
            {
                **_payment("P2", "B2", 100.0, "2025-01-01"),
                "date": "not-a-date",
            }
        )
