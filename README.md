# Sentinel

**A decision support framework for equity-weighted resource allocation and real-time integrity verification in disaster relief**

## Highlights

- At 40% supply, raised vulnerability-weighted coverage from 0.40 to 0.48 over a demand-proportional baseline, while guaranteeing every camp a 20% minimum (simulated data, 30 seeds)
- Duplicate-payment detection with an F1 of 0.96 (pair level)
- Median incremental integrity check of 0.05 to 0.06 ms, excluding database and network time
- Web dashboard with role-based access and explainable results

## Table of Contents

1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [Repository Structure](#3-repository-structure)
4. [Installation](#4-installation)
5. [Usage](#5-usage)
6. [Experimental Setup](#6-experimental-setup)
7. [Results](#7-results)
8. [Limitations](#8-limitations)
9. [Research Paper](#9-research-paper)
10. [Authors](#10-authors)

## 1. Overview

Relief camps often receive scarce supplies without any ranking by who is sheltered in them, and disbursal records are usually checked only in an audit, long after the money has moved. The public documentation of India's national disaster systems (IDRN, NDMIS, NDEM) describes inventory, damage and expenditure records. We found no description of ranking camps by their residents or of automated checks on disbursal records.

Sentinel is a working prototype of a decision support tool with two modules:

- **Equity-weighted allocation.** Each camp gets a priority score from the share of its residents in priority groups. A linear program then splits a scarce batch of supplies, guaranteeing every camp a minimum share.
- **Integrity verification.** Rule-based and statistical checks flag duplicate payments, missing damage assessments and inflated amounts. Every flag names the rule that fired, so an auditor can see why.

The tool is meant for district disaster management staff, not for the public. Real relief records are not available to us, so everything is evaluated on simulated data with known ground truth.

### Priority score

```
P_i(r) = (1 / H_i) * sum_g ( w_g * rho_g(r) * n_{i,g} )
```

`H_i` is the headcount of camp *i*, `n_{i,g}` is the number of residents in group *g* (base, elderly, persons with disabilities, pregnant or lactating women, infants), `w_g` is the group weight and `rho_g(r)` is a per-resource relevance multiplier.

### Allocation program

```
minimise    sum_i P_i * s_i
subject to  x_i + s_i = D_i,   x_i >= phi * D_i,   sum_i x_i <= S,   x_i, s_i >= 0
```

`x_i` is the quantity allocated, `s_i` the unmet demand, `D_i` the shortfall of camp *i*, `S` the supply and `phi` the minimum-share floor (default 0.20).

## 2. Key Features

| Feature | Description |
|---|---|
| Priority scoring | Vulnerability density per camp, with per-resource multipliers |
| Allocation | Linear program with a minimum-share floor, plus four comparison methods |
| Explainability | Each allocation stores the score, rank, group counts, weights and coverage |
| Integrity checks | Duplicate payments, missing assessments, outlier amounts (z-score, modified z-score, calibrated log-amount) |
| Incremental checks | New records are checked on insert against in-memory indexes |
| Role-based access | Coordinator, officer, auditor and admin accounts |
| Web dashboard | Allocations and dispatches views for officers, flags view for auditors |
| Reproducible experiments | 30 seeds, fixed calibration seeds, CSV outputs |

## 3. Repository Structure

```
Sentinel/
├── relief_framework/     # Research engine
│   ├── allocation.py     # Priority score, LP allocation, baselines, hybrid
│   ├── integrity.py      # Duplicate, missing-assessment and outlier detectors
│   ├── metrics.py        # VWC, coverage, precision/recall
│   ├── simulate.py       # Synthetic camps and disbursals
│   ├── experiments.py    # Experiment suite
│   └── tests/            # pytest tests
├── sentinel/             # Web application
│   ├── main.py
│   ├── routers/
│   ├── services/
│   ├── static/
│   └── templates/
├── sim/                  # Experiment entry point and figure scripts
├── results/              # CSV files and figures
├── requirements.txt
└── README.md
```

## 4. Installation

**Tested with:** Python 3.12 on Windows.

```bash
# 1. Clone the repository
git clone https://github.com/SushmithaGembunathan/Sentinel.git
cd Sentinel

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell)
venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 5. Usage

Run these from the repository root.

| Step | Command | Output |
|---|---|---|
| Run the tests | `pytest -q relief_framework/tests` | Test report |
| Run all experiments | `python -m sim.run_all` | CSV files in `results/` |
| Launch the web app | `uvicorn sentinel.main:app --reload` | http://127.0.0.1:8000 |

### Demo accounts (local demonstration only)

| Role | Username | Password |
|---|---|---|
| Coordinator | coordinator1 | coordinator1 |
| Officer | officer1 | officer1 |
| Auditor | auditor1 | auditor1 |
| Admin | admin | admin123 |

Change these accounts, and set your own secret key, before any real deployment.

## 6. Experimental Setup

| Parameter | Value |
|---|---|
| Camps per run | 50 |
| Headcount | Lognormal, clipped to 50 to 2,000 residents |
| Priority groups | 5% to 30% of each camp |
| Resources | 4 (food, water, medical supplies, infant supplies) |
| Supply levels | 40%, 60% and 80% of total demand |
| Evaluation seeds | 1 to 30 |
| Threshold calibration seeds | 10001 to 10030 (separate clean data) |
| Injected anomalies | Duplicates, missing assessments, inflated amounts (2.5 times the original) |
| Group weights | Base 1.0, elderly 1.5, disabled 2.0, pregnant/lactating 2.0, infants 1.5 (design parameters) |
| Floor (proposed) | 0.20 |
| Planning horizon | 3 days |

**Allocation methods compared:** demand-proportional baseline, weighted-proportional, proposed (floor 0.20), hybrid (floor 0.05) and no floor.

**Metrics:** vulnerability-weighted coverage (VWC), minimum camp coverage, camps with no allocation, coverage of non-priority residents, precision, recall, F1 and false-positive rate. Duplicates are scored per pair.

## 7. Results

All allocation values are means over 30 seeds. The groups, weights and norms are design parameters, and the data is simulated.

### 7.1 Allocation

| Supply | Method | VWC | Minimum coverage |
|---|---|---|---|
| 40% | Baseline | 0.400 | 0.396 |
| 40% | Weighted-proportional | 0.415 | 0.320 |
| 40% | **Proposed (floor 0.20)** | **0.479** | **0.200** |
| 40% | Hybrid (floor 0.05) | 0.522 | 0.050 |
| 40% | No floor | 0.534 | 0.000 |
| 60% | Baseline | 0.600 | 0.595 |
| 60% | **Proposed** | **0.713** | **0.200** |
| 60% | Hybrid | 0.733 | 0.051 |
| 60% | No floor | 0.738 | 0.000 |
| 80% | Baseline | 0.800 | 0.795 |
| 80% | **Proposed** | **0.888** | **0.202** |
| 80% | Hybrid | 0.893 | 0.053 |
| 80% | No floor | 0.894 | 0.003 |

- Removing the floor leaves 21.1 of 50 camps without supplies at 40% supply (6.2 at 60%, none at 80%).
- Priority weighting has a cost: coverage of non-priority residents under the proposed method is 0.379, 0.571 and 0.778 at 40%, 60% and 80% supply, against 0.400, 0.600 and 0.800 for the baseline.
- Camp rankings are stable under ±25% weight changes (mean Spearman 0.982 to 0.996, worst single seed 0.970).

### 7.2 Integrity checks

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Duplicate payment (pair level) | 0.972 | 0.953 | 0.962 |
| Missing assessment | 1.000 | 1.000 | 1.000 |
| Inflated amount, z-score | 0.412 | 0.160 | 0.231 |
| Inflated amount, modified z-score | 0.286 | 0.319 | 0.302 |
| Inflated amount, calibrated log-amount | 0.275 | 0.357 | 0.311 |

Missing-assessment detection is perfect by construction, because clean records in the simulator always carry an assessment. Inflated amounts are hard to detect: detection improves as the inflation factor grows (recall 0.142 at 1.5 times, 0.454 at 3.0 times).

### 7.3 Speed

An incremental check takes a median of 0.05 to 0.06 ms per new record (95th percentile at most 0.20 ms). Rerunning all batch detectors takes 0.39 s at 1,000 records and 7.4 s at 20,000. These figures exclude database and network time.

## 8. Limitations

- All results come from a simulator whose assumptions we chose, so different assumptions would change the numbers.
- Only persons with disabilities are tied to a named national guideline. The other priority groups are project-defined, and the group weights are design parameters, not official values.
- Residents are assigned to one primary category, and the model allocates one resource at a time.
- The floor trades coverage of priority residents for a guaranteed minimum for every camp. Choosing the floor is a policy decision.
- Inflated-amount detectors have limited recall and moderate false positives.
- Variation across simulation seeds does not capture real-world uncertainty.

Results require validation on real relief records.

## 9. Research Paper

A conference paper describing this work is in preparation.

## 10. Authors

| Name | Affiliation |
|---|---|
| Sushmitha Gembunathan | Department of Computer Science and Engineering, Saveetha Engineering College, Chennai, India |
| I S Ishita | Department of Information Technology, Saveetha Engineering College, Chennai, India |
| Mohammed Hamza M | Department of Artificial Intelligence and Data Science, Saveetha Engineering College, Chennai, India |