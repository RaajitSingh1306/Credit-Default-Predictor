# Credit Default Predictor (Lending Club, 2012–2015)

**Status:** Working   ·   **Demo:** none   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/Credit-Default-Predictor)

Predicts 36-month consumer loan probability of default (PD) using only application-time borrower fields. On the out-of-time test set (Jul–Dec 2015, n = 162,236), monotonic gradient boosting reaches **AUC 0.6748** (Gini 0.3497, KS 0.2513) vs **0.6034** (Gini 0.2068, KS 0.1545) for FICO alone and **0.6562** (Gini 0.3123, KS 0.2240) for the WoE scorecard; the lender's own interest rate benchmark alone reaches **0.6812** (Gini 0.3624, KS 0.2667). Platt scaling lowers test ECE to `0.0043`, score PSI (valid to test) is `0.0043`, and the validation cutoff (`0.140`) yields `0.0223` profit per dollar applied (at `m=0.10, L=0.60`).

## Problem

Retail credit underwriters and risk analysts must decide whether to approve or decline an unsecured loan application and price for expected loss before any repayment history exists. This project supports **binary credit approval and PD estimation** at application time, strictly excluding lender-assigned outputs (`grade`, `sub_grade`, `int_rate`) from the primary model so it can be evaluated honestly against the lender's own pricing.

## Dataset

- **Primary source:** Lending Club accepted loans 2007–2018Q4 via Kaggle (<https://www.kaggle.com/datasets/wordsforthewise/lending-club>), `accepted_2007_to_2018Q4.csv` (not tracked in git).
- **Size & time range:** 2,260,701 raw rows; 589,488 resolved 36-month loans in the modeling window (`issue_d` 2012-01-01 to 2015-12-31).
- **Target:** Binary default on resolved 36-month loans (`bad_rate`: 13.25% train, 15.12% valid, 14.71% test).
- **Secondary source (fairness audit only):** UCI *Default of Credit Card Clients* (Taiwan, 2005), 30,000 rows (`UCI_Credit_Card.csv`).
- **Licenses:** Lending Club dataset is under CC0: Public Domain (Kaggle terms); UCI dataset is under CC BY 4.0. Verify current terms on each source page before redistribution.

## Data transformations

- **Cohort cleaning & filtering** (`src/01_build_cohort.py`, `results/cohort_summary.json`): drop 33 blank rows, keep 36-month term only, drop `"Does not meet the credit policy"` statuses, keep resolved loans only.
- **Features** (`src/features.py`, `results/feature_decisions.csv`): 21 application-time features (17 numeric, 4 categorical). Added `loan_amnt / annual_inc` (`loan_to_inc`) and credit-history months at `issue_d`. Transformed `mths_since_last_delinq` (53% null) and `mths_since_last_record` (85% null) to recency `1 / (1 + mths)` (`0.0` when missing).
- **Time-based split:** Train 2012–2014 (306,462), Valid Jan–Jun 2015 (120,790), Test Jul–Dec 2015 (162,236). Years 2016+ are excluded due to right-censoring (unresolved share jumps from 0.16% in 2015Q4 to 6.6%–42.9% in 2016Q1–Q4).
- **Leakage checks:** Dropped `installment` (reveals `int_rate` given loan amount and fixed term), `fico_range_high` (`fico_range_low + 4`), geographic proxies (`addr_state`, `zip_code`), `application_type` (constant), and `initial_list_status` (listing-mix shift, PSI 0.42). Held out `grade`, `sub_grade`, and `int_rate` as benchmarks only.

## Data limitations

- **Approval bias:** Contains only funded/accepted 36-month loans—no declined applications and no reject inference.
- **High missingness:** `mths_since_last_record` is 85% null and `mths_since_last_delinq` is 53% null; recency encoding prevents PD inversion when absent, but unobserved events still carry noise.
- **Coverage:** Excludes 60-month loans and 2016–2018 vintages (right-censored outcomes), and ends before later macro cycles.
- **LGD & fairness gaps:** Lending Club recovery data is not modeled here (LGD is a flat assumption in the ECL grid). Fairness checks run on a separate 2005 Taiwan credit-card dataset and do not transfer to Lending Club.

## Approach

- **Baselines:** FICO alone (bureau benchmark), WoE logistic regression scorecard (`Base=600, PDO=20`, interpretable credit points), and the lender's own `int_rate` / `sub_grade` (stronger underwriting benchmark).
- **Final served model:** `HistGradientBoostingClassifier` (`src/04_gbm.py`) with 15 leaves, learning rate 0.05, and **monotonic constraints** (`fico_range_low: -1`, risk drivers and recency terms: `+1`), followed by **Platt scaling** fitted on validation (`src/05_calib.py`).
- **Why chosen:** Monotonic GBM outperforms the WoE scorecard by +0.0186 AUC (0.6748 vs 0.6562) while preserving domain-consistent monotonicity (eliminating missing-delinquency PD inversions) and producing well-calibrated probabilities (`ECE = 0.0043`).

## System design and implementation

```mermaid
flowchart LR
    A[Lending Club CSV] --> B[Cohort & Features<br/>01_build_cohort.py]
    B --> C[Train Models<br/>02_scorecard.py / 04_gbm.py]
    C --> D[Platt Calibration & Cost<br/>05_calib.py / 06_cost.py / 07_ecl_model.py]
    D --> E[Bundle Artifact<br/>models/credit_pd.joblib]
    E --> F[FastAPI + Streamlit<br/>app/api.py / streamlit_app.py]
```

| Layer | Stack |
| --- | --- |
| Data & ML | Python, pandas, numpy, pyarrow, scikit-learn (`HistGradientBoostingClassifier`), joblib |
| Serving & UI | FastAPI, Pydantic, uvicorn, Streamlit |
| Verification | pytest, GitHub Actions CI (`run_all.py --check`, `analysis/fresh_clone_test.sh`) |

## Repository layout

```text
Credit-Default-Predictor/
├── run_all.py         # Full pipeline runner & offline --check verifier
├── src/               # Numbered pipeline (01_ -> 08_) + shared features.py
├── analysis/          # PSI, bootstrap benchmarks, fairness, monotonicity, latency, make_results.py
├── app/               # FastAPI service (api.py) & Streamlit UI (streamlit_app.py)
├── models/            # Served artifact (credit_pd.joblib)
├── results/           # Tracked JSON/CSV metrics used to generate README tables
└── tests/             # Offline pytest suite (test_api.py)
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt pytest

# 2. Fast offline verification (no raw CSV needed; matches CI)
python run_all.py --check
python -m pytest -q

# 3. Full rebuild (requires data/accepted_2007_to_2018Q4.csv; optional data/UCI_Credit_Card.csv)
python run_all.py

# 4. Serve API & Streamlit UI (run in two terminals)
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
python -m streamlit run app/streamlit_app.py
```

**Expected output:** `run_all.py --check` prints `22 checks, 0 FAIL` (including `README results sync check PASS`), and `pytest -q` passes 5 offline tests (API schema, scoring, and monotonicity).

## Results and findings

| Model | Test AUC | Gini | KS | Notes |
| --- | --- | --- | --- | --- |
| FICO alone | 0.6034 | 0.2068 | 0.1545 | Simple bureau baseline |
| WoE scorecard (no lender fields) | 0.6562 | 0.3123 | 0.2240 | Interpretable logistic baseline (`Base=600, PDO=20`) |
| Monotonic GBM (no lender fields) | 0.6748 | 0.3497 | 0.2513 | Served model (`models/credit_pd.joblib`) |
| Lender interest rate alone | 0.6812 | 0.3624 | 0.2667 | Richer underwriting benchmark (+0.0064 vs GBM) |

**What didn't work / key caveats:**
- **Raw boosting calibration:** raw GBM under-predicted default rate (0.1336 vs 0.1471 actual, ECE 0.0135); Platt scaling fixed this on validation.
- **`initial_list_status` feature:** dropped due to severe listing-mix shift (`PSI = 0.42` to test) and negligible predictive value (`IV = 0.0009`).
- **Beating the lender's own pricing:** using application-time fields alone did not beat Lending Club's `int_rate` (`-0.0064` AUC, and the rate cutoff wins 11 of 12 profit-grid cells).
- **Missing-value encoding:** naive missing handling for delinquency/public-record months caused PD inversions; switching to recency `1/(1+mths)` with `monotonic_cst = +1` fixed it (`monotonic_ok = True`).
- **Boosting tree cap (`600/600`):** validation AUC selected `best_iter = 600` (equal to `max_iter = 600`), so the cap acts as a fixed training budget rather than an early-stopped optimum.

_Detailed generated tables below come directly from `results/` via `analysis/make_results.py`._

<!-- RESULTS:START -->
_Every number in Sections 1–10 below is generated directly from files in `results/` by `analysis/make_results.py` and verified offline via `python run_all.py --check`. Do not edit by hand._

## 1. Summary (out-of-time test: loans issued Jul-Dec 2015, n = 162,236)

- **Ranking:** WoE scorecard AUC 0.6562, monotonic gradient boosting 0.6748, the lender's own interest rate alone 0.6812, FICO alone 0.6034. The two models use no lender-produced fields (grade, sub-grade, rate). The lender's rate alone ranks better than the boosting model (AUC difference -0.0064, 95% bootstrap interval -0.0097 to -0.0031); the boosting model beats FICO alone by +0.0714 (section 6.1).
- **Calibration:** raw boosting under-predicts (mean 0.1336 vs actual 0.1471, ECE 0.0135). Platt scaling fitted on the validation slice brings test ECE to 0.0043 (mean predicted 0.1465).
- **Monotonic risk & delinquency recency:** `mths_since_last_delinq` and `mths_since_last_record` are transformed into recency `1 / (1 + mths)` (`0` when absent/never delinquent) with `monotonic_cst = +1`, eliminating the missing-delinquency PD inversion in the served scorer (`monotonic_ok = True` across both sweeps in `results/missing_field_check.json`).
- **Drift:** score PSI valid to test is 0.0043. One feature (`mort_acc`) is in the moderate band, 0.1138.
- **Cost:** under assumed margin 10% and loss given default 60%, a cutoff (0.140) chosen on validation approves 52.5% of test loans at an 8.8% bad rate; profit 0.0223 per dollar of principal applied for, against 0.0000 for approving everyone. The model beats approve-all in all 12 cells of the assumption grid; a cutoff on the lender's own interest rate earns more than the model in 11 of 12 (section 6.1).
- **Fairness (UCI credit-card data, not the main model):** removing sex, age and marital status costs minimal AUC (0.7676 vs 0.7683) and does not remove flag-rate gaps that follow real default-rate gaps.

## 2. Data

- **Primary source:** Lending Club accepted loans 2007-2018Q4, <https://www.kaggle.com/datasets/wordsforthewise/lending-club> (`accepted_2007_to_2018Q4.csv`). Not tracked in git.
- **Secondary source (fairness only):** UCI "Default of Credit Card Clients" (Taiwan, 2005), CSV copy `UCI_Credit_Card.csv`, 30,000 rows. Place in `data/` if rerunning fairness scripts.

### Cohort (`results/cohort_summary.json`)

| Step | Rows |
| --- | --- |
| Raw file | 2,260,701 |
| Drop blank rows (33) | 2,260,668 |
| 36-month term only | 1,609,754 |
| Drop "Does not meet the credit policy" statuses | 1,607,316 |
| Resolved loans only | 1,020,768 |

### Split by `issue_d`

| Split | Issued | n | Bad rate |
| --- | --- | --- | --- |
| Train | 2012-01-01 to 2014-12-31 | 306,462 | 13.25% |
| Valid | 2015-01-01 to 2015-06-30 | 120,790 | 15.12% |
| Test | 2015-07-01 to 2015-12-31 | 162,236 | 14.71% |

- **Why 2016 onward is excluded** (`results/vintage_table.csv`): unresolved share is 0.16% for 2015Q4 but 6.6% for 2016Q1 and 32.5%, 36.2%, 42.9% for 2016Q2-Q4. Over the same quarters the resolved bad rate jumps from 14.8% (2015Q4) to 16.1%, 22.4%, 22.8%, 21.4%.
- **Features:** 21 application-time features (17 numeric, 4 categorical); decisions in `results/feature_decisions.csv`. Delinquency and public-record months are mapped to recency `1 / (1 + mths)` (`0.0` when missing).

## 3. Models and results (`results/baseline_lc_grade.json`, `scorecard.json`, `gbm.json`)

- **Scorecard (`src/02_scorecard.py`):** up to 10 train quantile bins plus `Missing`; smoothed WoE; L2 logistic regression (`C = 1.0`). Largest IV is `fico_range_low` at 0.1320.
- **Challenger (`src/04_gbm.py`):** `HistGradientBoostingClassifier`, 15 leaves, learning rate 0.05, monotonic constraints on credit-risk drivers (`fico_range_low: -1`, `dti/delinq_2yrs/inq_last_6mths/delinq_recency/record_recency/pub_rec/pub_rec_bankruptcies/loan_to_inc: +1`), trees chosen on valid in steps of 25 up to 600 (600 selected).

| Model | Test AUC | Gini | KS |
| --- | --- | --- | --- |
| FICO alone | 0.6034 | 0.2068 | 0.1545 |
| WoE scorecard (no lender fields) | 0.6562 | 0.3123 | 0.2240 |
| Monotonic gradient boosting (no lender fields) | 0.6748 | 0.3497 | 0.2513 |
| Lender interest rate alone | 0.6812 | 0.3624 | 0.2667 |
| Lender sub-grade alone | 0.6814 | 0.3629 | 0.2665 |
| Gradient boosting + lender rate and sub-grade | 0.6969 | 0.3938 | 0.2887 |

AUC by split (train / valid / test): scorecard 0.6513 / 0.6518 / 0.6562; monotonic boosting 0.6975 / 0.6692 / 0.6748.

### 3.1 WoE Scorecard Points (`src/03_scorecard_points.py`, `results/scorecard_points_table.csv`)

Converted the WoE logistic scorecard into standard credit points (**Base = 600** at 50:1 good:bad odds, **PDO = 20** points to double the odds; higher score = lower default risk). Test score range: `487.2` to `601.5` (median `543.9`), preserving test AUC `0.6562` and KS `0.2239`.

| Score decile | Loans | Defaults | Observed bad rate | Mean PD |
| --- | --- | --- | --- | --- |
| (487.199, 524.0] | 16,360 | 4,586 | 0.2803 | 0.2604 |
| (524.0, 530.6] | 16,354 | 3,590 | 0.2195 | 0.1976 |
| (530.6, 535.4] | 16,103 | 3,092 | 0.1920 | 0.1689 |
| (535.4, 539.7] | 16,144 | 2,799 | 0.1734 | 0.1481 |
| (539.7, 543.9] | 16,214 | 2,425 | 0.1496 | 0.1306 |
| (543.9, 548.3] | 16,361 | 2,173 | 0.1328 | 0.1147 |
| (548.3, 553.1] | 16,095 | 1,788 | 0.1111 | 0.0996 |
| (553.1, 559.2] | 16,219 | 1,538 | 0.0948 | 0.0842 |
| (559.2, 568.4] | 16,216 | 1,224 | 0.0755 | 0.0665 |
| (568.4, 601.5] | 16,170 | 648 | 0.0401 | 0.0431 |

## 4. Calibration (`results/calibration.json`, `calibration_table.csv`)

| Test set | Mean predicted | Brier | ECE | AUC |
| --- | --- | --- | --- | --- |
| Actual bad rate | 0.1471 |  |  |  |
| Raw boosting | 0.1336 | 0.11960 | 0.0135 | 0.6748 |
| Platt (fit on valid) | 0.1465 | 0.11939 | 0.0043 | 0.6748 |
| Isotonic (fit on valid) | 0.1464 | 0.11942 | 0.0029 | 0.6744 |

## 5. Drift (`results/psi_features.csv`, `psi_score.json`)

- **Score PSI, valid to test:** `0.0043`.
- **Top feature PSI, train to test:** `mort_acc` 0.1138 (train to valid 0.1084), `verification_status` 0.0943, `record_recency` 0.0399; all remaining features are at or below 0.0364.

## 6. Expected-loss cutoff (`results/cost_threshold.csv`)

Headline case (`m = 0.10`, `L = 0.60`): validation cutoff `0.140`, test approve rate `0.525`, approved bad rate `0.088`, profit `0.0223` per dollar applied vs `0.0000` for approve-all.

| m | L | Cutoff (valid) | Approve rate | Approved bad rate | Profit, model | Profit, approve-all |
| --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 0.5 | 0.096 | 0.289 | 0.060 | 0.0057 | -0.0286 |
| 0.05 | 0.6 | 0.077 | 0.189 | 0.049 | 0.0041 | -0.0429 |
| 0.05 | 0.7 | 0.070 | 0.154 | 0.043 | 0.0034 | -0.0571 |
| 0.05 | 0.8 | 0.069 | 0.149 | 0.041 | 0.0027 | -0.0714 |
| 0.10 | 0.5 | 0.161 | 0.629 | 0.099 | 0.0279 | 0.0143 |
| 0.10 | 0.6 | 0.140 | 0.525 | 0.088 | 0.0223 | 0.0000 |
| 0.10 | 0.7 | 0.125 | 0.449 | 0.079 | 0.0185 | -0.0143 |
| 0.10 | 0.8 | 0.106 | 0.342 | 0.067 | 0.0156 | -0.0286 |
| 0.15 | 0.5 | 0.228 | 0.854 | 0.124 | 0.0620 | 0.0571 |
| 0.15 | 0.6 | 0.181 | 0.712 | 0.107 | 0.0529 | 0.0429 |
| 0.15 | 0.7 | 0.167 | 0.653 | 0.101 | 0.0455 | 0.0286 |
| 0.15 | 0.8 | 0.156 | 0.606 | 0.096 | 0.0388 | 0.0143 |

### 6.1 Benchmarks against the lender's own pricing (`analysis/benchmarks.py`, `results/benchmarks.json`, `results/benchmarks_cost.csv`)

| Score | Test AUC | 95% interval |
| --- | --- | --- |
| Boosting model (calibrated) | 0.6748 | (0.6713, 0.6786) |
| Lender's interest rate alone | 0.6812 | (0.6782, 0.6852) |
| FICO alone | 0.6034 | (0.5997, 0.6070) |

| AUC difference | Point | 95% interval | Excludes zero |
| --- | --- | --- | --- |
| Boosting - lender rate | -0.0064 | (-0.0097, -0.0031) | yes |
| Boosting - FICO alone | +0.0714 | (+0.0681, +0.0748) | yes |

| m | L | Approve-all | Boosting | Lender rate | FICO alone |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.5 | -0.0286 | 0.0057 | 0.0065 | 0.0020 |
| 0.05 | 0.6 | -0.0429 | 0.0041 | 0.0049 | 0.0013 |
| 0.05 | 0.7 | -0.0571 | 0.0034 | 0.0035 | 0.0008 |
| 0.05 | 0.8 | -0.0714 | 0.0027 | 0.0021 | 0.0004 |
| 0.10 | 0.5 | 0.0143 | 0.0279 | 0.0283 | 0.0208 |
| 0.10 | 0.6 | 0.0000 | 0.0223 | 0.0241 | 0.0147 |
| 0.10 | 0.7 | -0.0143 | 0.0185 | 0.0201 | 0.0109 |
| 0.10 | 0.8 | -0.0286 | 0.0156 | 0.0174 | 0.0077 |
| 0.15 | 0.5 | 0.0571 | 0.0620 | 0.0624 | 0.0571 |
| 0.15 | 0.6 | 0.0429 | 0.0529 | 0.0535 | 0.0438 |
| 0.15 | 0.7 | 0.0286 | 0.0455 | 0.0461 | 0.0349 |
| 0.15 | 0.8 | 0.0143 | 0.0388 | 0.0411 | 0.0276 |

### 6.2 Expected Credit Loss: `ECL = PD x LGD x EAD` (`src/07_ecl_model.py`, `results/ecl_summary.csv`)

Computed portfolio ECL on the out-of-time test book (`162,236` loans, total EAD `$2,079,832,925`) using Platt-calibrated PD, `loan_amnt` as EAD, and the assumed LGD grid `{0.5, 0.6, 0.7, 0.8}`. LGD is assumed, not estimated; Lending Club recovery data would be needed. Because the same constant LGD multiplies both ECL and realized loss, the `0.9822` ratio is a single EAD-weighted PD calibration ratio (`sum(PD * EAD) / sum(y * EAD)`) that cancels LGD and says nothing about LGD accuracy.

| Assumed LGD | Total EAD ($) | Portfolio ECL ($) | ECL Rate | Realized Loss ($) | ECL / Realized |
| --- | --- | --- | --- | --- | --- |
| 0.5 | $2,079,832,925 | $145,927,900 | 7.016% | $148,567,512 | 0.9822 |
| 0.6 | $2,079,832,925 | $175,113,480 | 8.420% | $178,281,015 | 0.9822 |
| 0.7 | $2,079,832,925 | $204,299,060 | 9.823% | $207,994,518 | 0.9822 |
| 0.8 | $2,079,832,925 | $233,484,640 | 11.226% | $237,708,020 | 0.9822 |

## 7. Fairness check on UCI data (`results/fairness_uci_groups.csv`, `fairness_uci_pairs.csv`)

Stratified 60/20/20 split on UCI Credit Card Clients (`test n = 6,000`): overall test AUC `0.7676` without protected attributes vs `0.7683` with them (per-subgroup metrics below).

| Attribute | Group | n | Default rate | Mean predicted | Flag rate | FPR | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sex | female | 3,621 | 0.205 | 0.208 | 0.188 | 0.113 | 0.764 |
| sex | male | 2,379 | 0.245 | 0.226 | 0.217 | 0.121 | 0.770 |
| age_band | 30-39 | 2,280 | 0.211 | 0.201 | 0.183 | 0.115 | 0.756 |
| age_band | 40-49 | 1,216 | 0.227 | 0.203 | 0.179 | 0.097 | 0.757 |
| age_band | 50+ | 546 | 0.273 | 0.243 | 0.236 | 0.111 | 0.795 |
| age_band | <30 | 1,958 | 0.216 | 0.232 | 0.221 | 0.132 | 0.782 |
| marr | married | 2,691 | 0.239 | 0.214 | 0.199 | 0.109 | 0.771 |
| marr | other | 75 | 0.213 | 0.222 | 0.200 | 0.153 | 0.689 |
| marr | single | 3,234 | 0.207 | 0.216 | 0.200 | 0.121 | 0.767 |

| Comparison | Default rate | Flag rate | False-positive rate |
| --- | --- | --- | --- |
| male - female | +0.040 (+0.019, +0.063) | +0.030 (+0.011, +0.051) | +0.008 (-0.009, +0.026) |
| <30 - 30-39 | +0.005 (-0.020, +0.030) | +0.038 (+0.014, +0.062) | +0.017 (-0.007, +0.040) |
| 40-49 - 30-39 | +0.016 (-0.011, +0.046) | -0.004 (-0.028, +0.023) | -0.018 (-0.042, +0.007) |
| 50+ - 30-39 | +0.062 (+0.023, +0.105) | +0.053 (+0.016, +0.094) | -0.004 (-0.037, +0.029) |
| single - married | -0.032 (-0.051, -0.010) | +0.001 (-0.020, +0.022) | +0.012 (-0.005, +0.031) |

## 8. Serving & Monotonicity Check (`app/api.py`, `app/streamlit_app.py`, `results/missing_field_check.json`, `results/latency.json`)

- `app/api.py` (FastAPI) loads `models/credit_pd.joblib` (monotonic HGB model, Platt calibrator, category maps, reference profile, cutoff), enforces Pydantic input bounds (`fico_range_low` 300-850, `dti >= 0`, `loan_amnt > 0`, `annual_inc > 0`, `cutoff` 0-1), and maps unseen categories cleanly to `Missing` (or trained mode fallback when a field had zero nulls in train) rather than `NaN`.
- **Monotonicity diagnostic (`analysis/check_missing.py`):** For the typical applicant profile, sweeping `mths_since_last_delinq` gives `None -> 0.1506`, `96m -> 0.1506`, `24m -> 0.1506`, `6m -> 0.1516` (`monotonic_ok = True`); sweeping `mths_since_last_record` gives `None -> 0.1506`, `100m -> 0.1506`, `6m -> 0.1506` (`monotonic_ok = True`).
- **In-process latency (`results/latency.json`):** `n = 200` calls on `Windows-11-10.0.26300-SP0` (Python `3.15.2`): p50 `17.64` ms, p95 `19.24` ms, max `22.14` ms.

### API Endpoints (`app/api.py`)

- `GET /` — health check (`{"status": "Credit PD API is running"}`).
- `GET /schema` — returns valid categorical values (excluding `Missing`), default cutoff, cost assumptions, and package versions.
- `POST /score?cutoff=...` — validates 20 application fields via Pydantic, returns calibrated `pd`, `decision` (`approve`/`decline`), `cutoff`, and top 5 single-feature occlusion `top_drivers`.

## 9. Claim Table

| Claim | Evidence file | Caveat |
| --- | --- | --- |
| Out-of-time test AUC: monotonic GBM 0.6748 vs WoE 0.6562 vs FICO 0.6034 | `results/gbm.json`, `results/scorecard.json`, `results/baseline_lc_grade.json` | Accepted 36m loans only (no reject inference); lender `int_rate` alone reaches 0.6812 using richer underwriting inputs |
| Platt calibration lowers test ECE from 0.0135 to 0.0043 | `results/calibration.json`, `results/calibration_table.csv` | Calibrated on adjacent 2015H1 validation cohort |
| Validation-chosen cutoff (0.140) yields 0.0223 profit/$ applied at m=0.10, L=0.60 | `results/cost_threshold.csv`, `results/benchmarks_cost.csv` | Flat margin and LGD assumptions; lender `int_rate` cutoff wins 11/12 grid cells |
| Score PSI valid-to-test is 0.0043; `mort_acc` PSI is 0.1138 | `results/psi_score.json`, `results/psi_features.csv` | `initial_list_status` dropped earlier due to 0.42 listing-mix PSI |
| Served model has zero PD inversion on missing vs prior delinquency/public record | `results/missing_field_check.json`, `tests/test_api.py` | Drivers reported by `/score` are single-feature occlusion, not TreeSHAP adverse-action notices |
| UCI fairness check: 0.7676 AUC without protected cols vs 0.7683 with them | `results/fairness_uci_groups.csv`, `results/fairness_uci_pairs.csv` | Separate Taiwan credit-card dataset and random split; does not transfer to Lending Club |

## 10. Limitations

- **Accepted Loans Only**: Trained on funded 36-month Lending Club loans (2012-2015) without reject inference for declined applications.
- **Occlusion vs. SHAP**: `/score` `top_drivers` use single-feature occlusion against a reference profile, not TreeSHAP or regulatory adverse-action notices.
- **Lender Rate Benchmark & Static Assumptions**: Lender `int_rate` alone achieves higher AUC (`0.6812`) and wins 11/12 cost-grid cells under flat margin/LGD assumptions; UCI fairness metrics do not transfer to Lending Club.
<!-- RESULTS:END -->

## Project limitations

- **Accepted loans only:** Trained on funded 36-month Lending Club loans (2012–2015) without reject inference for declined applications.
- **Occlusion vs. TreeSHAP:** `/score` `top_drivers` use single-feature occlusion against a reference profile, not TreeSHAP or regulatory adverse-action notices.
- **Static economics:** Expected-loss cutoffs and ECL assume constant margin `m` and flat LGD rather than loan-level recovery curves or EAD amortization.

## Possible upgrades

1. **Empirical LGD / EAD model:** Estimate loan-level loss given default and recovery timing from Lending Club `recoveries` / `total_rec_prncp` instead of using a flat LGD grid.
2. **TreeSHAP adverse-action explanations:** Replace single-feature occlusion in `app/api.py` with exact TreeSHAP reason codes for regulatory explainability.
3. **Reject inference & 60-month cohort:** Incorporate declined-loan data (if available) and model 60-month loans with survival analysis to handle right-censored vintages.
4. **Automated drift monitoring:** Schedule periodic PSI checks against incoming application batches with alerting on feature/score drift above 0.10.
5. **Conformal / bootstrap prediction intervals:** Return PD uncertainty intervals from `/score` alongside point estimates.

## License

[MIT License](LICENSE). Educational portfolio project; not a consumer credit-scoring or adverse-action system.
