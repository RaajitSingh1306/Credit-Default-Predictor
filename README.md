# Credit PD: Out-of-Time Credit Risk Model on Lending Club (36-Month Loans, 2012-2015)

A scikit-learn pipeline for probability of default on real, dated loans: cohort definition that handles censored outcomes, a time-based split, a WoE logistic scorecard, a gradient-boosting challenger, calibration, PSI drift checks, an expected-loss cutoff, a fairness check on a second dataset, and a FastAPI + Streamlit scoring demo.

Every number below is copied from files in `results/` written by one run of `run_all.py` (which asserts 12 of them against frozen values), except the items marked **one-off diagnostic** in section 8. This replaces an earlier loan-approval audit on synthetic data, kept in `archive_loan_approval_audit/`.

## 1. Summary (out-of-time test: loans issued Jul-Dec 2015, n = 162,236)

- **Ranking:** WoE scorecard AUC 0.656, gradient boosting 0.676, the lender's own interest rate alone 0.681, FICO alone 0.603. The two models use no lender-produced fields (grade, sub-grade, rate). The lender's rate alone ranks better than the boosting model (AUC difference -0.0048, 95% bootstrap interval -0.0079 to -0.0016); the boosting model beats FICO alone (section 6.1).
- **Calibration:** raw boosting under-predicts (mean 0.133 vs actual 0.147, ECE 0.0147). Platt scaling fitted on the validation slice brings test ECE to 0.0033.
- **Drift:** score PSI valid to test is 0.0046. One feature (`mort_acc`) is in the moderate band, 0.114.
- **Cost:** under assumed margin 10% and loss given default 60%, a cutoff chosen on validation approves 52.0% of test loans at an 8.6% bad rate; profit 0.0227 per dollar of principal applied for, against 0.0000 for approving everyone. The model beats approve-all in all 12 cells of the assumption grid; a cutoff on the lender's own interest rate earns more than the model in 11 of 12 (section 6.1).
- **Fairness (UCI credit-card data, not the main model):** removing sex, age and marital status costs no AUC (0.7676 vs 0.7683) and does not remove flag-rate gaps that follow real default-rate gaps.

## 2. Data

- **Primary source:** Lending Club accepted loans 2007-2018Q4, <https://www.kaggle.com/datasets/wordsforthewise/lending-club> (`accepted_2007_to_2018Q4.csv`, 1,675,133,810 bytes). Not included in this repo.
- **Secondary source (fairness only):** UCI "Default of Credit Card Clients" (Taiwan, 2005), CSV copy `UCI_Credit_Card.csv`, 30,000 rows. Not included; place it in `data/`.

### Cohort (`results/cohort_summary.json`)

| Step | Rows |
| --- | ---: |
| Raw file | 2,260,701 |
| Drop blank rows (33) | 2,260,668 |
| 36-month term only | 1,609,754 |
| Drop "Does not meet the credit policy" statuses | 1,607,316 |
| Resolved loans only | 1,020,768 |

- **Label:** bad = Charged Off or Default; good = Fully Paid. Current, Late and In Grace Period loans have no outcome yet and are dropped. The label is default at any point in the 36-month life of the loan, so the model estimates lifetime PD for this product, not a 12-month PD.
- **Split by `issue_d`:**

| Split | Issued | n | Bad rate |
| --- | --- | ---: | ---: |
| Train | 2012-01 to 2014-12 | 306,462 | 13.25% |
| Valid | 2015-01 to 2015-06 | 120,790 | 15.12% |
| Test | 2015-07 to 2015-12 | 162,236 | 14.71% |

- **Why 2016 onward is excluded** (`results/vintage_table.csv`): unresolved share is 0.16% for 2015Q4 but 6.6% for 2016Q1 and 32.5%, 36.2%, 42.9% for 2016Q2-Q4. Over the same quarters the resolved bad rate jumps from 14.8% (2015Q4) to 16.1%, 22.4%, 22.8%, 21.4%. The likely cause is censoring (charge-offs are recorded before maturity while open loans are mostly good), but I did not test it. 2007-2011 is excluded as a different underwriting and macro regime (a design choice, not tested).
- **Features:** application-time fields only, 17 numeric and 4 categorical (21 in total). Decisions and reasons are in `results/feature_decisions.csv`:
  - Dropped: `installment` (with a fixed term it reveals the rate), `fico_range_high` (= low + 4), `application_type` (constant), `addr_state` and `zip_code` (geographic proxies), `initial_list_status` (see section 5).
  - Benchmark only, never model inputs: `grade`, `sub_grade`, `int_rate` (the lender's own underwriting output).
  - Derived: credit history in months at issue date, and `loan_amnt / annual_inc`. Impossible `dti` values (5 rows, negative or above 100) are set to missing.
  - Post-origination fields (payments, recoveries, balances, last payment and credit-pull dates) are never loaded.

## 3. Models and results (`results/baseline_lc_grade.json`, `scorecard.json`, `gbm.json`)

- **Scorecard (`scorecard.py`):** each feature is cut into up to 10 quantile bins on train with a separate "Missing" bin; WoE is computed on train with 0.5 smoothing; L2 logistic regression (C = 1) on the WoE columns. It is not a points-scaled scorecard and bins are not constrained to be monotonic. All coefficients are positive. IV is in `results/iv_table.csv`; the largest is `fico_range_low` at 0.132.
- **Challenger (`gbm.py`):** scikit-learn `HistGradientBoostingClassifier`, 15 leaves, learning rate 0.05, trees chosen on valid in steps of 25 up to 600 (550 selected).
- **Ablation:** the same boosting model with the lender's `int_rate` and `sub_grade` added.

Test set:

| Model | AUC | Gini | KS |
| --- | ---: | ---: | ---: |
| FICO alone | 0.603 | 0.207 | 0.155 |
| WoE scorecard (no lender fields) | 0.656 | 0.312 | 0.224 |
| Gradient boosting (no lender fields) | 0.676 | 0.353 | 0.254 |
| Lender interest rate alone | 0.681 | 0.362 | 0.267 |
| Lender sub-grade alone | 0.681 | 0.363 | 0.267 |
| Gradient boosting + lender rate and sub-grade | 0.697 | 0.394 | 0.288 |

AUC by split: scorecard 0.651 / 0.652 / 0.656 (train / valid / test); boosting 0.701 / 0.670 / 0.676. The scorecard shows no train-test gap; boosting overfits mildly. Test AUC is slightly above valid for every model, which I did not investigate.

## 4. Calibration (`results/calibration.json`, `calibration_table.csv`)

| Test set | Mean predicted | Brier | ECE | AUC |
| --- | ---: | ---: | ---: | ---: |
| Actual bad rate | 0.1471 | | | |
| Raw boosting | 0.1326 | 0.1195 | 0.0147 | 0.6764 |
| Platt (fit on valid) | 0.1463 | 0.11924 | 0.0033 | 0.6764 |
| Isotonic (fit on valid) | 0.1462 | 0.11926 | 0.0027 | 0.6762 |

Platt is used: two parameters, monotone, no AUC change, and isotonic is only 0.0006 better on ECE. Valid sits directly before test in time, which flatters recalibration; in production the calibrator would be refit on the most recent resolved cohort.

## 5. Drift (`results/psi_features.csv`, `psi_score.json`)

- Reference is train. Rule of thumb: under 0.10 stable, 0.10-0.25 moderate.
- **Score PSI, valid to test: 0.0046.** Train scores were not saved, so the reference here is valid, not train.
- **Features, train to test:** `mort_acc` 0.114 (moderate; 0.108 train to valid), `verification_status` 0.094, `mths_since_last_record` 0.064; the rest are under 0.04.
- `mort_acc` has 2% missing in train and none in valid or test (from 2014Q1 on). A reporting change in 2012-2013 is the likely cause; I did not check quarter by quarter.
- **`initial_list_status` was dropped** after PSI 0.42 (train to test) with IV 0.0009. Its listing mix swings by quarter (0.38-0.73 share "w" over 2014Q1-2015Q4); the cause is not established. This is the one decision informed by test-set feature distributions (not outcomes). Dropping it moved test AUC by less than 0.001 (outputs before the drop are in `results/pre_drop/`).

## 6. Expected-loss cutoff (`results/cost_threshold.csv`)

- Approve a loan when calibrated PD is at or below the cutoff. A good approved loan earns margin `m` x principal; a bad approved loan loses `L` x principal. The cutoff maximises realised value on valid and is applied unchanged to test. Break-even PD is `m / (m + L)`.
- **Margin and loss given default are assumptions, not data.** Profit is value summed over approved test loans divided by principal summed over all test loans (declined ones included).
- Headline case (`m` = 0.10, `L` = 0.60): cutoff about 0.137, approve rate 52.0%, bad rate among approved 8.6%, profit 0.0227 per dollar, approve-all 0.0000.

| m | L | Approve rate | Profit, model | Profit, approve-all |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.5 | 0.260 | 0.0055 | -0.0286 |
| 0.05 | 0.6 | 0.204 | 0.0041 | -0.0429 |
| 0.05 | 0.7 | 0.172 | 0.0031 | -0.0571 |
| 0.05 | 0.8 | 0.129 | 0.0025 | -0.0714 |
| 0.10 | 0.5 | 0.632 | 0.0282 | 0.0143 |
| 0.10 | 0.6 | 0.520 | 0.0227 | 0.0000 |
| 0.10 | 0.7 | 0.409 | 0.0187 | -0.0143 |
| 0.10 | 0.8 | 0.359 | 0.0158 | -0.0286 |
| 0.15 | 0.5 | 0.831 | 0.0623 | 0.0571 |
| 0.15 | 0.6 | 0.696 | 0.0532 | 0.0429 |
| 0.15 | 0.7 | 0.633 | 0.0455 | 0.0286 |
| 0.15 | 0.8 | 0.582 | 0.0393 | 0.0143 |

- The cutoff is chosen on valid, whose bad rate (15.1%) is above test (14.7%).
- Lending Club data contains only loans the lender accepted, so none of this speaks to rejected applicants. Margin and loss are flat per dollar, with no timing, prepayment or recovery modelling.

### 6.1 Benchmarks against the lender's own pricing (`benchmarks.py`, `results/benchmarks.json`, `results/benchmarks_cost.csv`)

Paired bootstrap (500 resamples of the 162,236 test loans, seed 0). For each score, the cost cutoff is chosen on valid only and applied unchanged to test, as in section 6. Run `python benchmarks.py` after `python run_all.py`.

| Score | Test AUC | 95% interval |
| --- | ---: | --- |
| Boosting model (calibrated) | 0.6764 | (0.6729, 0.6799) |
| Lender's interest rate alone | 0.6812 | (0.6782, 0.6852) |
| FICO alone | 0.6034 | (0.5997, 0.6070) |

| AUC difference | Point | 95% interval | Excludes zero |
| --- | ---: | --- | --- |
| Boosting - lender rate | -0.0048 | (-0.0079, -0.0016) | yes |
| Boosting - FICO alone | 0.0730 | (0.0696, 0.0766) | yes |

Profit per dollar of principal applied for (test):

| m | L | Approve-all | Boosting | Lender rate | FICO alone |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.5 | -0.0286 | 0.0055 | 0.0065 | 0.002 |
| 0.05 | 0.6 | -0.0429 | 0.0041 | 0.0049 | 0.0013 |
| 0.05 | 0.7 | -0.0571 | 0.0031 | 0.0035 | 0.0008 |
| 0.05 | 0.8 | -0.0714 | 0.0025 | 0.0021 | 0.0004 |
| 0.1 | 0.5 | 0.0143 | 0.0282 | 0.0283 | 0.0208 |
| 0.1 | 0.6 | -0.0 | 0.0227 | 0.0241 | 0.0147 |
| 0.1 | 0.7 | -0.0143 | 0.0187 | 0.0201 | 0.0109 |
| 0.1 | 0.8 | -0.0286 | 0.0158 | 0.0174 | 0.0077 |
| 0.15 | 0.5 | 0.0571 | 0.0623 | 0.0624 | 0.0571 |
| 0.15 | 0.6 | 0.0429 | 0.0532 | 0.0535 | 0.0438 |
| 0.15 | 0.7 | 0.0286 | 0.0455 | 0.0461 | 0.0349 |
| 0.15 | 0.8 | 0.0143 | 0.0393 | 0.0411 | 0.0276 |

- The lender's interest rate alone ranks better than the boosting model (difference -0.0048, interval excluding zero). Its cutoff earns more than the model in 11 of 12 cells, and the two are within 0.0005 in 5 cells. The model earns more than the FICO cutoff in 12 of 12 cells.
- The lender's rate carries the lender's own underwriting, which uses information beyond these 21 application fields, so it is an incumbent benchmark and not a like-for-like competitor. The boosting model with the lender's rate and sub-grade added reaches test AUC 0.697 (section 3); no interval was computed for that comparison.
- No interval is computed for the profit differences. Cutoffs for all policies come from the same valid slice and the same assumed margin and loss given default.

## 7. Fairness check on UCI data (`results/fairness_uci_groups.csv`, `fairness_uci_pairs.csv`)

Lending Club has no sex or age field, so the main model cannot be audited this way. This section uses a different dataset, a different model and a random split.

- **Setup:** stratified random 60/20/20 split (seed 0; test n = 6,000). Boosting trained without `SEX`, `AGE` and `MARRIAGE`; `EDUCATION` is kept as a feature and may act as a proxy (its undocumented codes 0, 5 and 6 are left as given). A comparison model includes the three columns. A client is flagged when the score reaches the validation-set quantile matching the base rate; the realised test flag rate was 19.9%, which I did not investigate.
- **AUC:** 0.7676 without the protected columns, 0.7683 with them.
- Group table (model without protected columns, test):

| Attribute | Group | n | Default rate | Mean predicted | Flag rate | FPR | AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sex | female | 3,621 | 0.205 | 0.208 | 0.188 | 0.113 | 0.764 |
| sex | male | 2,379 | 0.245 | 0.226 | 0.217 | 0.121 | 0.770 |
| age | <30 | 1,958 | 0.216 | 0.232 | 0.221 | 0.132 | 0.782 |
| age | 30-39 | 2,280 | 0.211 | 0.201 | 0.183 | 0.115 | 0.756 |
| age | 40-49 | 1,216 | 0.227 | 0.203 | 0.179 | 0.097 | 0.757 |
| age | 50+ | 546 | 0.273 | 0.243 | 0.236 | 0.111 | 0.795 |
| marital | married | 2,691 | 0.239 | 0.214 | 0.199 | 0.109 | 0.771 |
| marital | single | 3,234 | 0.207 | 0.216 | 0.200 | 0.121 | 0.767 |
| marital | other | 75 | 0.213 | 0.222 | 0.200 | 0.153 | 0.689 |

- Signed differences against a reference group, 1,000-resample bootstrap 95% intervals:

| Comparison | Default rate | Flag rate | False-positive rate |
| --- | --- | --- | --- |
| male - female | +0.040 (0.019, 0.063) | +0.030 (0.011, 0.051) | +0.008 (-0.010, 0.026) |
| <30 - 30-39 | +0.005 (-0.020, 0.030) | +0.038 (0.014, 0.062) | +0.017 (-0.007, 0.040) |
| 40-49 - 30-39 | +0.016 (-0.011, 0.046) | -0.004 (-0.028, 0.023) | -0.018 (-0.042, 0.007) |
| 50+ - 30-39 | +0.062 (0.023, 0.105) | +0.053 (0.016, 0.094) | -0.004 (-0.038, 0.029) |
| single - married | -0.032 (-0.051, -0.010) | +0.001 (-0.020, 0.022) | +0.012 (-0.005, 0.031) |

- **Reading:** no false-positive-rate interval excludes zero, but their half-widths are about 0.025, so gaps of 2-3 points are not ruled out. Flag-rate gaps for sex and 50+ follow default-rate gaps. Under-30 is flagged 3.8 points more than 30-39 with no detectable default gap; I did not trace which feature drives this. There are 15 intervals, so about one excluding zero by chance is expected. Single and married are flagged at the same rate although their default rates differ by 3 points. The "other" marital group (75 rows) is too small to read.

## 8. Serving

- `app.py` (FastAPI) loads `models/credit_pd.joblib` (boosting model, Platt calibrator, category maps, reference profile, cutoff). `GET /schema` returns allowed category values and the default cutoff; `POST /score` takes raw application fields (no sex or age field; loan-to-income is computed server-side) and returns calibrated PD, an approve/decline decision at the cutoff (overridable with `?cutoff=`) and five drivers.
- **Drivers are single-feature occlusion, not SHAP and not adverse-action reasons.** Each feature is replaced by a reference value (train median, most common category, or "missing" for fields missing in over half of train rows) and the change in calibrated PD is reported. In the demo's default form, leaving employment length unspecified raised PD by 4.3 points against the reference category.
- `streamlit_app.py` calls the API at `http://127.0.0.1:8000`. Categorical fields left as "(not provided)" are scored as "Missing".
- **Latency** (`results/latency_repeats.json`, in-process `app.score` with a 21-row batch, 200 calls per run, no HTTP, one Windows 11 machine with 16 logical cores, Python 3.15.2). Three interleaved repetitions per setting:

| Threads | p50 (ms) | p95 (ms) | max (ms) |
| --- | --- | --- | --- |
| 1 (shipped default, set in `app.py`) | 6.86-6.87 | 7.76-7.92 | 9.48-11.34 |
| 16 | 16.72-17.25 | 24.05-24.43 | 30.70-38.26 |

Absolute numbers varied by up to 5x between sessions (the same 16-thread configuration gave p50 91 ms in an earlier standalone run, kept in `results/latency_default_threads.json`); the cause is not identified. Treat the one-thread-versus-16 comparison as reliable and the absolute values as machine-specific. `results/latency.json` holds one run of `bench_latency.py` in the shipped configuration.

### One-off diagnostics (`check_missing.py` -> `results/missing_field_check.json`, `latency_repeats.py`; neither is part of `run_all.py`)

- In train, loans with no `mths_since_last_delinq` default at 13.0% (53% of rows) against 13.5% when present; for `mths_since_last_record`, 13.0% (85% of rows) against 14.5%.
- Yet for a typical applicant, the model gives a missing `mths_since_last_delinq` a higher PD (0.1588) than values of 24, 36, 60 and 96 months (0.1331, 0.1369, 0.1457, 0.1546), and `mths_since_last_record` is not monotone either (24 months 0.1385, 60 months 0.1344, 100 months 0.1473). Both fields have IV below 0.004. The cause is not identified; see section 9.
- Train bad rate by home ownership: MORTGAGE 10.9% (145,509 loans), OWN 14.0% (28,779), RENT 15.6% (132,098).

## 9. Limitations and open items

- One lender, one product (36-month loans), US issues 2012-2015. Accepted loans only; no reject inference.
- Margin and loss given default are assumptions; the cutoff is selected on realised outcomes in the validation slice.
- Platt calibration is fit on the slice adjacent to test; the 0.0033 ECE will not generalise to a longer gap.
- Boosting overfits mildly (train 0.701, test 0.676). Hyperparameters beyond the tree count were not tuned.
- The scorecard has no monotonicity constraint on bins and no points scaling; only coefficient signs were checked.
- Open: the boosting model's response to missing `mths_since_last_delinq` and `mths_since_last_record` runs against the raw bad rates (section 8). No ablation without those two fields was run.
- `mort_acc` is in the moderate PSI band; its cause (likely a 2012-2013 reporting artifact) is unverified. No train-to-test score PSI.
- Drivers are occlusion effects against a reference profile, not reasons for a decision. This is a research demo, not a lending tool.
- Fairness results come from a different dataset, a different model and a random split, and do not transfer to the Lending Club model; the 19.9% flag rate and the under-30 flag-rate gap are unexplained.
- Results were checked on one environment (below). Behaviour across scikit-learn versions was not tested; an earlier project in this repo found version-dependent results.

## 10. Reproduce

```bash
git clone https://github.com/RaajitSingh1306/Credit-Default-Predictor.git
cd Credit-Default-Predictor

python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
# put accepted_2007_to_2018Q4.csv in the project root
# optional, for the fairness step: put UCI_Credit_Card.csv in data/
python run_all.py          # about 2.5 minutes on the author's machine (147 s, 10 steps)
python benchmarks.py       # paired bootstrap intervals and cost-grid comparison
python -m uvicorn app:app                      # terminal 1
python -m streamlit run streamlit_app.py       # terminal 2
```

`run_all.py` runs each step, logs to `results/logs/`, and ends with a PASS/FAIL table of 12 frozen numbers (tolerance 0.0005). A PASS run means the numbers in this README reproduce on that machine and these versions.

| Item | Value |
| --- | --- |
| python | 3.15.2 |
| platform | Windows-11-10.0.26300-SP0 |
| pandas | 3.1.1 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| pyarrow | 26.0.1 |
| joblib | 1.6.0 |
| fastapi | 0.165.0 |
| streamlit | 1.67.0 |
| seeds | model `random_state=0`; fairness split and bootstrap seed 0 |
| data date range | cohort issued 2012-01 to 2015-12 |

## 11. Layout

```text
build_cohort.py           raw CSV -> data/cohort.parquet, cohort/vintage/feature tables, lender-grade baselines
features.py               shared feature construction
scorecard.py              WoE logistic scorecard
gbm.py                    boosting challenger and lender-rate ablation
calib.py                  Platt / isotonic calibration, writes data/preds.parquet
psi.py                    feature and score PSI
cost.py                   expected-loss cutoff grid
train_final.py            final model artifact -> models/credit_pd.joblib
bench_latency.py          in-process latency -> results/latency.json
fairness.py               UCI group metrics (random split)
fairness_pairs.py         signed differences with bootstrap intervals
check_missing.py          one-off diagnostic (section 8)
latency_repeats.py        one-off interleaved latency runs (section 8)
run_all.py                runs all steps and checks 12 frozen numbers
app.py                    FastAPI scoring service
streamlit_app.py          Streamlit front end
results/                  all outputs; results/pre_drop/ holds outputs before dropping initial_list_status
data/                     cohort.parquet, preds.parquet, UCI CSV (git-ignored)
models/credit_pd.joblib   served model artifact
archive_loan_approval_audit/   earlier synthetic-data loan-approval audit (summarised below)
requirements.txt          pinned versions
```

## 12. Archived Synthetic Loan-Approval Audit (`archive_loan_approval_audit/`)

Before building the Lending Club out-of-time PD pipeline, an earlier audit evaluated `taweilo/loan-approval-classification-data` (`loan_data(best).csv`, 45,000 synthetic rows; 44,990 clean rows after dropping age > 100 and experience > 60, winsorizing income at the 99th percentile `$271,269`, dropping `person_emp_exp` due to 0.952 age correlation, and encoding 18 features across an 80/20 stratified split of 35,992 train / 8,998 test rows at a 22.2% status-1 rate):

- **Label-direction caveat:** `loan_status = 1` is documented as approved, yet `previous_loan_defaults_on_file = Yes` has 0 of 22,855 rows with status 1 (an approval policy rule), whereas higher `loan_int_rate` (12.86% vs 10.48%), higher `loan_percent_income` ($r = 0.385$), renting (32.4% vs 7.5% for owners), and lower median income (`$50,629` vs `$72,926`) point toward default risk.
- **Model comparison & single-rule baseline:** Full unconstrained tree test AUC 0.852 (acc 0.894, F1 0.765); depth-4 tree AUC 0.943 (acc 0.909, F1 0.775); unweighted 100-tree Random Forest AUC 0.975 (precision 0.896, recall 0.777, F1 0.832); balanced Random Forest (`class_weight=balanced`, scikit-learn 1.9.0) AUC 0.976 (precision 0.820, recall 0.861, F1 0.840). However, the deterministic rule `previous_loan_defaults_on_file == No` alone achieves **AUC 0.827**.
- **Feature ablation & row-order drift:** Dropping `previous_loan_defaults_on_file` lowers balanced-forest AUC to 0.929; dropping `loan_int_rate` gives 0.954; dropping both leaves **0.868** (driven by `loan_percent_income`, `person_income`, and `person_home_ownership_RENT`, which also lead mean absolute TreeSHAP after prior default and interest rate). Contiguous 7,500-row blocks exhibit non-random class-mix drift (6.7% status-1 in block 5 vs 38.6% in block 6, >30 SE from overall rate); shuffling removes the ordered fold-5 AUC jump. Reproduce from `archive_loan_approval_audit/` via `python run_all_loan_approval_audit.py "loan_data(best).csv"`.

## 13. License and disclaimer

MIT. Educational portfolio project; not a credit-scoring system. The Lending Club and UCI datasets belong to their publishers; check their terms before redistributing any data.


