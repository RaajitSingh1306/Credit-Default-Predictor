# Loan Approval Predictor: Random Forest, Ablation and TreeSHAP on a Synthetic Dataset

A scikit-learn pipeline (cleaning, decision trees, class-weighted Random Forest, feature ablation, row-order check, TreeSHAP) with a FastAPI scoring service and a Streamlit front end. **The data is synthetic.** Every number below is copied from one seeded run (`run_all.py` -> `results/`), not from the notebook.

## 1. Data

- **Source:** Kaggle `taweilo/loan-approval-classification-data` ("Loan Approval Classification"), described as synthetic enhancements of the Credit Risk dataset. 45,000 rows x 14 columns, no missing values, **no date column** (so no out-of-time split is possible).
- **File:** `loan_data(best).csv`, SHA-256 `02b155f666b145b7f28d1c5224cb06da5d8dd9fa6863c9e5af5b0380bd265751`.
- **Label:** `loan_status`, **1 = approved, 0 = rejected** per the dataset documentation. 22.2% of rows are 1 (10,000 of  44,990).
- **Pipeline target:** predict `loan_status` as given. This is a loan-approval model, not a measured default model.

### Label direction caveat

The documented meaning and the feature directions do not fully agree, and I have not resolved it:

| Signal | Value | Reads like |
| --- | --- | --- |
| `previous_loan_defaults_on_file` = Yes | status 1 in 0 of 22,855 rows | approval policy (prior defaulters always 0) |
| Mean `loan_int_rate`, status 1 vs 0 | 12.86% vs 10.48% | default risk |
| Correlation of `loan_percent_income` with status | 0.385 | default risk |
| Status-1 rate, renters vs owners | 32.4% vs 7.5% | default risk |
| Median income, status 1 vs 0 | 50,629 vs 72,926 | default risk |
| Correlation of `credit_score` with status | -0.007 | no signal |

The app therefore says "Approved / Rejected" and never "risk" or "default".

### Cleaning (cells match `run_all.py`)

- Dropped 10 rows (age > 100: 7 rows; experience > 60: 10 rows; overlapping) -> **44,990 clean rows**, age 20-78, experience 0-58.
- Income capped (winsorized) at the 99th percentile, **$271,269**. 450 rows were above the cap; their status-1 rate is 12.9% vs 22.3% for the rest. They are capped, not dropped.
- `person_emp_exp` dropped (correlation with age 0.952). Gender and prior default label-encoded, education ordinal (High School < Associate < Bachelor < Master < Doctorate), home ownership and loan intent one-hot (`drop_first`). **18 features.**
- Stratified 80/20 split, seed 42: **35,992 train / 8,998 test**, status-1 rate 22.2% in both.

## 2. Results (test set, 8,998 rows)

Label-1 columns = approved class. F1 is computed from the listed precision and recall.

| Model | Hyperparameters | Train acc | Test acc | Precision (1) | Recall (1) | F1 (1) | Test AUC |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full decision tree | unconstrained | 1.000 | 0.894 | 0.753 | 0.777 | 0.765 | 0.852 |
| Shallow decision tree | `max_depth=4` | 0.909 | 0.909 | 0.859 | 0.706 | 0.775 | 0.943 |
| Random Forest, unweighted | 100 trees | 1.000 | 0.930 | 0.896 | 0.777 | 0.832 | 0.975 |
| Random Forest, balanced | 100 trees, `class_weight=balanced` | 0.999 | 0.927 | 0.820 | 0.861 | 0.840 | 0.976 |

The unconstrained tree reaches depth 33 with 1.000 train accuracy and 0.894 test accuracy; limiting depth to 4 gives 0.909 test accuracy and a higher AUC (0.943 vs 0.852).

### 2.1 Confusion matrices

Depth-4 tree:

```text
                      Predicted 0    Predicted 1
Actual 0 (rejected)      6766            232
Actual 1 (approved)       588           1412
```

Balanced Random Forest:

```text
                      Predicted 0    Predicted 1
Actual 0 (rejected)      6621            377
Actual 1 (approved)       278           1722
```

Class weights `balanced` (0.6429 for class 0, 2.2495 for class 1) change the trade-off, not the AUC: false negatives for label 1 fall from 446 (unweighted forest) to 278, recall rises 0.777 -> 0.861, and precision falls 0.896 -> 0.820. AUC is 0.976 vs 0.975.

> **Version dependence.** These forests were fitted on scikit-learn 1.9.0. An earlier run of the same code on scikit-learn 1.8.0 gave a balanced-forest recall of 0.760, not 0.861. I have not identified why. All numbers here are from one run on Python 3.12.10, scikit-learn 1.9.0.

### 2.2 One rule explains much of the score

`previous_loan_defaults_on_file` = Yes is always status 0 (22,855 of 22,855). The single rule "prior default = No" already gives **AUC 0.827**, and the full forest reaches 0.976. Treat the headline AUC as partly this deterministic rule.

### 2.3 Feature ablation

Drop the strongest features, refit the depth-4 tree and the balanced forest, and re-score on the same test set. CV columns are 5-fold expanding-window `TimeSeriesSplit` on the original row order and on shuffled rows (population std).

| Dropped | Tree AUC | Forest AUC | Forest recall (1) | CV, original order | CV, shuffled | Top 3 mean abs SHAP |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| none (full model) | 0.943 | 0.976 | 0.861 | 0.967 +/- 0.007 | 0.973 +/- 0.002 | `previous_loan_defaults_on_file`, `loan_int_rate`, `loan_percent_income` |
| `previous_loan_defaults_on_file` | 0.864 | 0.929 | 0.715 | 0.906 +/- 0.022 | 0.922 +/- 0.008 | `loan_int_rate`, `loan_percent_income`, `person_income` |
| `loan_int_rate` | 0.919 | 0.954 | 0.805 | 0.936 +/- 0.017 | 0.953 +/- 0.003 | `previous_loan_defaults_on_file`, `loan_percent_income`, `person_home_ownership_RENT` |
| both | 0.770 | 0.868 | 0.592 | 0.823 +/- 0.043 | 0.863 +/- 0.009 | `loan_percent_income`, `person_income`, `person_home_ownership_RENT` |

Dropping both leaves forest AUC 0.868 (a loss of 0.107): income, loan-to-income ratio and renting still carry signal.

### 2.4 Row order is not random

Ordered `TimeSeriesSplit` has no time meaning here (no date column), but the file's row order carries information. Fold 5 scores highest in every ordered run:

| Fold | Train rows | Test rows | Test status-1 rate (ordered) | AUC (ordered) | Test status-1 rate (shuffled) | AUC (shuffled) |
| :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1 | 7,500 | 7,498 | 19.3% | 0.960 | 22.4% | 0.969 |
| 2 | 14,998 | 7,498 | 22.9% | 0.966 | 22.3% | 0.974 |
| 3 | 22,496 | 7,498 | 19.5% | 0.966 | 21.9% | 0.975 |
| 4 | 29,994 | 7,498 | 6.7% | 0.960 | 21.8% | 0.974 |
| 5 | 37,492 | 7,498 | 38.6% | 0.980 | 22.6% | 0.975 |

Mean of folds 1-4 vs fold 5, per ablation (AUC):

| Dropped | Ordered, folds 1-4 | Ordered, fold 5 | Shuffled, folds 1-4 | Shuffled, fold 5 |
| --- | :---: | :---: | :---: | :---: |
| none (full model) | 0.963 | 0.980 | 0.973 | 0.975 |
| `previous_loan_defaults_on_file` | 0.897 | 0.942 | 0.921 | 0.926 |
| `loan_int_rate` | 0.929 | 0.966 | 0.952 | 0.955 |
| both | 0.802 | 0.905 | 0.861 | 0.870 |

Splitting the rows into 6 contiguous blocks (out-of-fold AUC from shuffled 5-fold CV over all data):

| Block | Rows | Status-1 rate | Std errors from overall rate | Prior-default share | Mean int rate | OOF AUC |
| :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 7,499 | 26.4% | 8.8 | 48.8% | 11.04 | 0.976 |
| 2 | 7,499 | 19.3% | -6.1 | 54.1% | 10.83 | 0.972 |
| 3 | 7,498 | 22.9% | 1.4 | 49.6% | 11.15 | 0.971 |
| 4 | 7,498 | 19.5% | -5.7 | 51.0% | 10.99 | 0.972 |
| 5 | 7,498 | 6.7% | -32.4 | 60.4% | 10.68 | 0.970 |
| 6 | 7,498 | 38.6% | 34.0 | 40.9% | 11.34 | 0.982 |

Binomial noise at ~7,500 rows is about 0.5 percentage points, so the class mix drifts with row position far beyond chance. Fold 5 is block 6 (highest status-1 rate, lowest prior-default share, highest OOF AUC 0.982). **Established:** row order is not random and shuffling removes the fold-5 jump. **Not established:** why block 6 is easier to rank. Use shuffled CV for model comparison.

### 2.5 Global importance

Gini importance of the unconstrained tree next to mean absolute TreeSHAP of the balanced forest, computed on 500 test rows sampled with seed 42. `TreeExplainer` is called without a background set, and values are in probability units of class 1 (approved).

| Rank (by SHAP) | Feature | Mean abs SHAP | Gini (full tree) |
| :---: | --- | :---: | :---: |
| 1 | `previous_loan_defaults_on_file` | 0.2396 | 0.2952 |
| 2 | `loan_int_rate` | 0.1003 | 0.1702 |
| 3 | `loan_percent_income` | 0.0809 | 0.1577 |
| 4 | `person_income` | 0.0546 | 0.1250 |
| 5 | `person_home_ownership_RENT` | 0.0469 | 0.0401 |
| 6 | `credit_score` | 0.0217 | 0.0570 |
| 7 | `loan_intent_VENTURE` | 0.0206 | 0.0076 |
| 8 | `loan_amnt` | 0.0192 | 0.0330 |
| 9 | `person_home_ownership_OWN` | 0.0127 | 0.0068 |
| 10 | `loan_intent_EDUCATION` | 0.0102 | 0.0080 |

## 3. Serving

- `app.py` (FastAPI) loads `models/model.pkl`, the balanced forest written by `run_all.py` (18 features, scikit-learn 1.9.0). `POST /predict` returns `prediction` (1 = approved), `label` (`Approved` / `Rejected`), `approval_probability`, `shap_values` and the top-5 `top_drivers`.
- `streamlit_app.py` calls the API at `http://127.0.0.1:8000`; income and loan amount are in USD.
- Example from `results/latency.json` (28-year-old renter, $45,000 income, $12,000 loan at 14.5%, credit score 620): no prior default -> `prediction` 1, `Approved`, `approval_probability` 0.97; with a prior default -> `prediction` 0, `Rejected`, `approval_probability` 0.12. These are model outputs on synthetic data, not credit decisions.
- **Latency:** `bench_latency.py` times `app.predict` in-process (model, probabilities and TreeSHAP, no HTTP): **p50 120.25 ms, p95 131.43 ms, max 278.37 ms** over 200 calls on Windows-11-10.0.26300-SP0, Python 3.12.10.
- `predict_proba` is raw forest output from a class-weighted model; **it is not calibrated**.

## 4. Reproduce

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt            # pinned to the versions below
python run_all.py "loan_data(best).csv"    # fits 51 forests; writes results/ and models/model.pkl
python bench_latency.py                    # writes results/latency.json
uvicorn app:app --port 8000                # terminal 1
streamlit run streamlit_app.py             # terminal 2
```

`main.ipynb` is exploration (EDA, first models, plots in `output/`); it is not the source of any number here. Run it in the same interpreter.

Recorded run:

| Item | Value |
| --- | --- |
| python | `3.12.10` |
| platform | `Windows-11-10.0.26300-SP0` |
| pandas | `3.0.5` |
| numpy | `2.5.3` |
| scikit-learn | `1.9.0` |
| shap | `0.52.0` |
| matplotlib | `3.10.8` |
| joblib | `1.5.1` |
| fastapi | `0.141.1` |
| streamlit | `1.63.0` |
| seed | `42` |
| data date range | none (file has no date column) |

## 5. Limitations

- Synthetic data; no out-of-time validation and no way to build one.
- The label meaning is documented as approval but several features point the other way (section 1). Results say how well the label can be reproduced, not how well defaults can be predicted.
- A deterministic prior-default rule gives AUC 0.827 alone; headline AUC overstates the modelling contribution.
- Row order carries class-mix information (section 2.4); ordered CV is not a time split.
- One seed and one split, no confidence intervals. `balanced` forest recall changed between scikit-learn 1.8.0 and 1.9.0.
- No probability calibration; fixed 0.5 threshold; no cost matrix.
- `person_gender` is a model input, and no fairness audit was run.

## 6. Layout

```text
run_all.py                one seeded run -> results/, models/model.pkl
bench_latency.py          in-process latency -> results/latency.json
app.py                    FastAPI scoring service
streamlit_app.py          Streamlit front end
main.ipynb                exploration
results/                  results.json, ablation_results.csv, fold_results.csv, latency.json, run.log
models/model.pkl          balanced forest served by app.py
output/                   notebook figures
requirements.txt          pinned versions
loan_data(best).csv       dataset
```

## 7. License and disclaimer

MIT. Educational portfolio project on synthetic data; not a credit-scoring system.
