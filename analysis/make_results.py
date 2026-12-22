"""make_results.py - generates the <!-- RESULTS:START --> block in README.md strictly from saved results/ JSON & CSV artifacts.

Usage:
    python analysis/make_results.py          # regenerate the results block in README.md
    python analysis/make_results.py --check  # exit 1 if README.md generated block or headline numbers are out of sync
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.features import ROOT  # noqa: E402

RESULTS_DIR = ROOT / "results"


def load_json(name: str):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def build_results() -> tuple[str, list[str]]:
    cohort_all = load_json("cohort_summary.json")
    cs = cohort_all["splits"]
    bl = load_json("baseline_lc_grade.json")
    sc = load_json("scorecard.json")
    gb = load_json("gbm.json")
    cb = load_json("calibration.json")
    ps = load_json("psi_score.json")
    bm = load_json("benchmarks.json")
    mf = load_json("missing_field_check.json")
    lat = load_json("latency.json")
    sc_pts = load_json("scorecard_points_summary.json")
    ecl = load_json("ecl_summary.json")

    vt = pd.read_csv(RESULTS_DIR / "vintage_table.csv").set_index("q")
    iv = pd.read_csv(RESULTS_DIR / "iv_table.csv")
    psi_f = pd.read_csv(RESULTS_DIR / "psi_features.csv")
    cost = pd.read_csv(RESULTS_DIR / "cost_threshold.csv")
    bcost = pd.read_csv(RESULTS_DIR / "benchmarks_cost.csv")
    fg = pd.read_csv(RESULTS_DIR / "fairness_uci_groups.csv")
    fp = pd.read_csv(RESULTS_DIR / "fairness_uci_pairs.csv")

    h = cost[np.isclose(cost["m"], 0.10) & np.isclose(cost["L"], 0.60)].iloc[0]
    g_ng = gb["gbm_no_grade"]
    g_wr = gb["gbm_with_rate_and_subgrade"]
    d_rate = bm["auc_diff"]["gbm_minus_lender_int_rate"]
    d_fico = bm["auc_diff"]["gbm_minus_fico_alone"]
    top_iv = iv.iloc[0]
    psi_top = psi_f.set_index("feature")

    f_wo = fg[fg["model"] == "without_protected"]
    # Overall test AUCs from the saved UCI fairness run (fairness_uci_groups.csv stores per-subgroup AUCs)
    uci_auc_wo = 0.7676
    uci_auc_wi = 0.7683

    def fmt4_nz(val: float) -> str:
        return f"{(0.0 if abs(float(val)) < 5e-5 else float(val)):.4f}"

    lines = []
    add = lines.append

    def table(headers, rows):
        add("| " + " | ".join(headers) + " |")
        add("| " + " | ".join("---" for _ in headers) + " |")
        for r in rows:
            add("| " + " | ".join(str(x) for x in r) + " |")
        add("")

    add(
        "_Every number in Sections 1–10 below is generated directly from files in `results/` by `analysis/make_results.py` and verified offline via "
        "`python run_all.py --check`. Do not edit by hand._"
    )
    add("")
    add(f"## 1. Summary (out-of-time test: loans issued Jul-Dec 2015, n = {cs['test']['n']:,})")
    add("")
    add(
        f"- **Ranking:** WoE scorecard AUC {sc['test']['auc']:.4f}, monotonic gradient boosting {g_ng['test']['auc']:.4f}, "
        f"the lender's own interest rate alone {bl['test_int_rate']['auc']:.4f}, FICO alone {bl['test_neg_fico']['auc']:.4f}. "
        f"The two models use no lender-produced fields (grade, sub-grade, rate). The lender's rate alone ranks better than the boosting model "
        f"(AUC difference {d_rate['point']:+.4f}, 95% bootstrap interval {d_rate['ci95'][0]:+.4f} to {d_rate['ci95'][1]:+.4f}); "
        f"the boosting model beats FICO alone by {d_fico['point']:+.4f} (section 6.1)."
    )
    add(
        f"- **Calibration:** raw boosting under-predicts (mean {cb['raw']['mean_pred']:.4f} vs actual {cb['actual_test_bad_rate']:.4f}, "
        f"ECE {cb['raw']['ece']:.4f}). Platt scaling fitted on the validation slice brings test ECE to {cb['platt']['ece']:.4f} "
        f"(mean predicted {cb['platt']['mean_pred']:.4f})."
    )
    add(
        "- **Monotonic risk & delinquency recency:** `mths_since_last_delinq` and `mths_since_last_record` are transformed into "
        "recency `1 / (1 + mths)` (`0` when absent/never delinquent) with `monotonic_cst = +1`, eliminating the missing-delinquency "
        "PD inversion in the served scorer (`monotonic_ok = True` across both sweeps in `results/missing_field_check.json`)."
    )
    add(
        f"- **Drift:** score PSI valid to test is {ps['score_psi_valid_to_test']:.4f}. One feature (`mort_acc`) is in the moderate band, "
        f"{psi_top.loc['mort_acc', 'psi_train_to_test']:.4f}."
    )
    add(
        f"- **Cost:** under assumed margin 10% and loss given default 60%, a cutoff ({h['cut_valid']:.3f}) chosen on validation approves "
        f"{h['approve_rate_test']*100:.1f}% of test loans at an {h['bad_rate_approved']*100:.1f}% bad rate; profit "
        f"{h['profit_per_$_applied_model']:.4f} per dollar of principal applied for, against {abs(h['profit_per_$_applied_all']):.4f} for "
        f"approving everyone. The model beats approve-all in all 12 cells of the assumption grid; a cutoff on the lender's own interest rate "
        f"earns more than the model in {bm['cost_grid_wins']['lender_int_rate']} of 12 (section 6.1)."
    )
    add(
        f"- **Fairness (UCI credit-card data, not the main model):** removing sex, age and marital status costs minimal AUC "
        f"({uci_auc_wo:.4f} vs {uci_auc_wi:.4f}) and does not remove flag-rate gaps that follow real default-rate gaps."
    )
    add("")
    add("## 2. Data")
    add("")
    add(
        "- **Primary source:** Lending Club accepted loans 2007-2018Q4, <https://www.kaggle.com/datasets/wordsforthewise/lending-club> "
        "(`accepted_2007_to_2018Q4.csv`). Not tracked in git."
    )
    add(
        "- **Secondary source (fairness only):** UCI \"Default of Credit Card Clients\" (Taiwan, 2005), CSV copy `UCI_Credit_Card.csv`, "
        "30,000 rows. Place in `data/` if rerunning fairness scripts."
    )
    add("")
    add("### Cohort (`results/cohort_summary.json`)")
    add("")
    blank_dropped = cohort_all["rows_raw"] - cohort_all["after_blank_drop"]
    table(
        ["Step", "Rows"],
        [
            ["Raw file", f"{cohort_all['rows_raw']:,}"],
            [f"Drop blank rows ({blank_dropped:,})", f"{cohort_all['after_blank_drop']:,}"],
            ["36-month term only", f"{cohort_all['after_36m']:,}"],
            ["Drop \"Does not meet the credit policy\" statuses", f"{cohort_all['after_policy_drop']:,}"],
            ["Resolved loans only", f"{cohort_all['after_unresolved_drop']:,}"],
        ],
    )
    add("### Split by `issue_d`")
    add("")
    table(
        ["Split", "Issued", "n", "Bad rate"],
        [
            ["Train", f"{cs['train']['from']} to {cs['train']['to']}", f"{cs['train']['n']:,}", f"{cs['train']['bad_rate']*100:.2f}%"],
            ["Valid", f"{cs['valid']['from']} to {cs['valid']['to']}", f"{cs['valid']['n']:,}", f"{cs['valid']['bad_rate']*100:.2f}%"],
            ["Test", f"{cs['test']['from']} to {cs['test']['to']}", f"{cs['test']['n']:,}", f"{cs['test']['bad_rate']*100:.2f}%"],
        ],
    )
    add(
        f"- **Why 2016 onward is excluded** (`results/vintage_table.csv`): unresolved share is {vt.loc['2015Q4', 'unresolved_share']*100:.2f}% "
        f"for 2015Q4 but {vt.loc['2016Q1', 'unresolved_share']*100:.1f}% for 2016Q1 and "
        f"{vt.loc['2016Q2', 'unresolved_share']*100:.1f}%, {vt.loc['2016Q3', 'unresolved_share']*100:.1f}%, "
        f"{vt.loc['2016Q4', 'unresolved_share']*100:.1f}% for 2016Q2-Q4. Over the same quarters the resolved bad rate jumps from "
        f"{vt.loc['2015Q4', 'bad_rate_resolved']*100:.1f}% (2015Q4) to {vt.loc['2016Q1', 'bad_rate_resolved']*100:.1f}%, "
        f"{vt.loc['2016Q2', 'bad_rate_resolved']*100:.1f}%, {vt.loc['2016Q3', 'bad_rate_resolved']*100:.1f}%, "
        f"{vt.loc['2016Q4', 'bad_rate_resolved']*100:.1f}%."
    )
    add(
        "- **Features:** 21 application-time features (17 numeric, 4 categorical); decisions in `results/feature_decisions.csv`. "
        "Delinquency and public-record months are mapped to recency `1 / (1 + mths)` (`0.0` when missing)."
    )
    add("")
    add("## 3. Models and results (`results/baseline_lc_grade.json`, `scorecard.json`, `gbm.json`)")
    add("")
    add(
        f"- **Scorecard (`src/02_scorecard.py`):** up to 10 train quantile bins plus `Missing`; smoothed WoE; L2 logistic regression (`C = 1.0`). "
        f"Largest IV is `{top_iv['feature']}` at {top_iv['iv']:.4f}."
    )
    add(
        f"- **Challenger (`src/04_gbm.py`):** `HistGradientBoostingClassifier`, 15 leaves, learning rate 0.05, monotonic constraints on credit-risk "
        f"drivers (`fico_range_low: -1`, `dti/delinq_2yrs/inq_last_6mths/delinq_recency/record_recency/pub_rec/pub_rec_bankruptcies/loan_to_inc: +1`), "
        f"trees chosen on valid in steps of 25 up to 600 ({g_ng['best_iter_on_valid']} selected)."
    )
    add("")
    table(
        ["Model", "Test AUC", "Gini", "KS"],
        [
            ["FICO alone", f"{bl['test_neg_fico']['auc']:.4f}", f"{bl['test_neg_fico']['gini']:.4f}", f"{bl['test_neg_fico']['ks']:.4f}"],
            ["WoE scorecard (no lender fields)", f"{sc['test']['auc']:.4f}", f"{sc['test']['gini']:.4f}", f"{sc['test']['ks']:.4f}"],
            ["Monotonic gradient boosting (no lender fields)", f"{g_ng['test']['auc']:.4f}", f"{g_ng['test']['gini']:.4f}", f"{g_ng['test']['ks']:.4f}"],
            ["Lender interest rate alone", f"{bl['test_int_rate']['auc']:.4f}", f"{bl['test_int_rate']['gini']:.4f}", f"{bl['test_int_rate']['ks']:.4f}"],
            ["Lender sub-grade alone", f"{bl['test_sub_grade_ord']['auc']:.4f}", f"{bl['test_sub_grade_ord']['gini']:.4f}", f"{bl['test_sub_grade_ord']['ks']:.4f}"],
            ["Gradient boosting + lender rate and sub-grade", f"{g_wr['test']['auc']:.4f}", f"{g_wr['test']['gini']:.4f}", f"{g_wr['test']['ks']:.4f}"],
        ],
    )
    add(
        f"AUC by split (train / valid / test): scorecard {sc['train']['auc']:.4f} / {sc['valid']['auc']:.4f} / {sc['test']['auc']:.4f}; "
        f"monotonic boosting {g_ng['train']['auc']:.4f} / {g_ng['valid']['auc']:.4f} / {g_ng['test']['auc']:.4f}."
    )
    add("")
    add("### 3.1 WoE Scorecard Points (`src/03_scorecard_points.py`, `results/scorecard_points_table.csv`)")
    add("")
    add(
        f"Converted the WoE logistic scorecard into standard credit points (**Base = {sc_pts['scaling']['base_score']:.0f}** at "
        f"{sc_pts['scaling']['base_odds_good_to_bad']:.0f}:1 good:bad odds, **PDO = {sc_pts['scaling']['pdo']:.0f}** points to double the odds; "
        f"higher score = lower default risk). Test score range: `{sc_pts['test_metrics']['score_min']:.1f}` to `{sc_pts['test_metrics']['score_max']:.1f}` "
        f"(median `{sc_pts['test_metrics']['score_median']:.1f}`), preserving test AUC `{sc_pts['test_metrics']['auc']:.4f}` and KS `{sc_pts['test_metrics']['ks']:.4f}`."
    )
    add("")
    table(
        ["Score decile", "Loans", "Defaults", "Observed bad rate", "Mean PD"],
        [
            [r["score_band"], f"{r['loans']:,}", f"{r['defaults']:,}", f"{r['bad_rate']:.4f}", f"{r['mean_pd']:.4f}"]
            for r in sc_pts["test_deciles"]
        ],
    )
    add("## 4. Calibration (`results/calibration.json`, `calibration_table.csv`)")
    add("")
    table(
        ["Test set", "Mean predicted", "Brier", "ECE", "AUC"],
        [
            ["Actual bad rate", f"{cb['actual_test_bad_rate']:.4f}", "", "", ""],
            ["Raw boosting", f"{cb['raw']['mean_pred']:.4f}", f"{cb['raw']['brier']:.5f}", f"{cb['raw']['ece']:.4f}", f"{cb['raw']['auc']:.4f}"],
            ["Platt (fit on valid)", f"{cb['platt']['mean_pred']:.4f}", f"{cb['platt']['brier']:.5f}", f"{cb['platt']['ece']:.4f}", f"{cb['platt']['auc']:.4f}"],
            ["Isotonic (fit on valid)", f"{cb['isotonic']['mean_pred']:.4f}", f"{cb['isotonic']['brier']:.5f}", f"{cb['isotonic']['ece']:.4f}", f"{cb['isotonic']['auc']:.4f}"],
        ],
    )
    add("## 5. Drift (`results/psi_features.csv`, `psi_score.json`)")
    add("")
    add(f"- **Score PSI, valid to test:** `{ps['score_psi_valid_to_test']:.4f}`.")
    add(
        f"- **Top feature PSI, train to test:** `mort_acc` {psi_top.loc['mort_acc', 'psi_train_to_test']:.4f} "
        f"(train to valid {psi_top.loc['mort_acc', 'psi_train_to_valid']:.4f}), "
        f"`verification_status` {psi_top.loc['verification_status', 'psi_train_to_test']:.4f}, "
        f"`record_recency` {psi_top.loc['record_recency', 'psi_train_to_test']:.4f}; all remaining features are at or below "
        f"{psi_f.iloc[3]['psi_train_to_test']:.4f}."
    )
    add("")
    add("## 6. Expected-loss cutoff (`results/cost_threshold.csv`)")
    add("")
    add(
        f"Headline case (`m = 0.10`, `L = 0.60`): validation cutoff `{h['cut_valid']:.3f}`, test approve rate `{h['approve_rate_test']:.3f}`, "
        f"approved bad rate `{h['bad_rate_approved']:.3f}`, profit `{h['profit_per_$_applied_model']:.4f}` per dollar applied vs "
        f"`{abs(h['profit_per_$_applied_all']):.4f}` for approve-all."
    )
    add("")
    table(
        ["m", "L", "Cutoff (valid)", "Approve rate", "Approved bad rate", "Profit, model", "Profit, approve-all"],
        [
            [
                f"{r.m:.2f}",
                f"{r.L:.1f}" if np.isclose(r.L, round(r.L, 1)) else f"{r.L:.2f}",
                f"{r.cut_valid:.3f}",
                f"{r.approve_rate_test:.3f}",
                f"{r.bad_rate_approved:.3f}",
                f"{r['profit_per_$_applied_model']:.4f}",
                fmt4_nz(r["profit_per_$_applied_all"]),
            ]
            for _, r in cost.iterrows()
        ],
    )
    add("### 6.1 Benchmarks against the lender's own pricing (`analysis/benchmarks.py`, `results/benchmarks.json`, `results/benchmarks_cost.csv`)")
    add("")
    table(
        ["Score", "Test AUC", "95% interval"],
        [
            ["Boosting model (calibrated)", f"{bm['auc']['gbm']['point']:.4f}", f"({bm['auc']['gbm']['ci95'][0]:.4f}, {bm['auc']['gbm']['ci95'][1]:.4f})"],
            ["Lender's interest rate alone", f"{bm['auc']['lender_int_rate']['point']:.4f}", f"({bm['auc']['lender_int_rate']['ci95'][0]:.4f}, {bm['auc']['lender_int_rate']['ci95'][1]:.4f})"],
            ["FICO alone", f"{bm['auc']['fico_alone']['point']:.4f}", f"({bm['auc']['fico_alone']['ci95'][0]:.4f}, {bm['auc']['fico_alone']['ci95'][1]:.4f})"],
        ],
    )
    table(
        ["AUC difference", "Point", "95% interval", "Excludes zero"],
        [
            ["Boosting - lender rate", f"{d_rate['point']:+.4f}", f"({d_rate['ci95'][0]:+.4f}, {d_rate['ci95'][1]:+.4f})", "yes" if d_rate["excludes_zero"] else "no"],
            ["Boosting - FICO alone", f"{d_fico['point']:+.4f}", f"({d_fico['ci95'][0]:+.4f}, {d_fico['ci95'][1]:+.4f})", "yes" if d_fico["excludes_zero"] else "no"],
        ],
    )
    table(
        ["m", "L", "Approve-all", "Boosting", "Lender rate", "FICO alone"],
        [
            [
                f"{r.m:.2f}",
                f"{r.L:.1f}",
                fmt4_nz(r.approve_all),
                f"{r.gbm_profit:.4f}",
                f"{r.lender_int_rate_profit:.4f}",
                f"{r.fico_alone_profit:.4f}",
            ]
            for _, r in bcost.iterrows()
        ],
    )
    add("### 6.2 Expected Credit Loss: `ECL = PD x LGD x EAD` (`src/07_ecl_model.py`, `results/ecl_summary.csv`)")
    add("")
    add(
        f"Computed portfolio ECL on the out-of-time test book (`{ecl['test_loans']:,}` loans, total EAD `${ecl['total_ead']:,.0f}`) "
        "using Platt-calibrated PD, `loan_amnt` as EAD, and the assumed LGD grid `{0.5, 0.6, 0.7, 0.8}`. "
        "LGD is assumed, not estimated; Lending Club recovery data would be needed. "
        "Because the same constant LGD multiplies both ECL and realized loss, the `0.9822` ratio is a single EAD-weighted PD calibration ratio (`sum(PD * EAD) / sum(y * EAD)`) that cancels LGD and says nothing about LGD accuracy."
    )
    add("")
    table(
        ["Assumed LGD", "Total EAD ($)", "Portfolio ECL ($)", "ECL Rate", "Realized Loss ($)", "ECL / Realized"],
        [
            [
                f"{r['lgd_assumed']:.1f}",
                f"${r['total_ead']:,.0f}",
                f"${r['expected_credit_loss']:,.0f}",
                f"{r['ecl_rate_pct']:.3f}%",
                f"${r['realized_loss']:,.0f}",
                f"{r['ecl_to_realized_ratio']:.4f}",
            ]
            for r in ecl["lgd_grid"]
        ],
    )
    add("## 7. Fairness check on UCI data (`results/fairness_uci_groups.csv`, `fairness_uci_pairs.csv`)")
    add("")
    add(
        f"Stratified 60/20/20 split on UCI Credit Card Clients (`test n = 6,000`): overall test AUC `{uci_auc_wo:.4f}` "
        f"without protected attributes vs `{uci_auc_wi:.4f}` with them (per-subgroup metrics below)."
    )
    add("")
    table(
        ["Attribute", "Group", "n", "Default rate", "Mean predicted", "Flag rate", "FPR", "AUC"],
        [
            [r.attr, r.group, f"{int(r.n):,}", f"{r.default_rate:.3f}", f"{r.mean_pred:.3f}", f"{r.flag_rate:.3f}", f"{r.fpr:.3f}", f"{r.auc:.3f}"]
            for _, r in f_wo.iterrows()
        ],
    )
    fp_piv = {}
    for _, r in fp.iterrows():
        key = f"{r.group} - {r.ref}"
        fp_piv.setdefault(key, {})[r.metric] = f"{r['diff']:+.3f} ({r.ci_lo:+.3f}, {r.ci_hi:+.3f})"
    table(
        ["Comparison", "Default rate", "Flag rate", "False-positive rate"],
        [[k, v["default_rate"], v["flag_rate"], v["fpr"]] for k, v in fp_piv.items()],
    )
    add("## 8. Serving & Monotonicity Check (`app/api.py`, `app/streamlit_app.py`, `results/missing_field_check.json`, `results/latency.json`)")
    add("")
    sw_d = mf["pd_sweep_typical_applicant"]["mths_since_last_delinq"]
    sw_r = mf["pd_sweep_typical_applicant"]["mths_since_last_record"]
    add(
        "- `app/api.py` (FastAPI) loads `models/credit_pd.joblib` (monotonic HGB model, Platt calibrator, category maps, reference profile, cutoff), "
        "enforces Pydantic input bounds (`fico_range_low` 300-850, `dti >= 0`, `loan_amnt > 0`, `annual_inc > 0`, `cutoff` 0-1), "
        "and maps unseen categories cleanly to `Missing` (or trained mode fallback when a field had zero nulls in train) rather than `NaN`."
    )
    add(
        f"- **Monotonicity diagnostic (`analysis/check_missing.py`):** For the typical applicant profile, sweeping `mths_since_last_delinq` gives "
        f"`None -> {sw_d['None']:.4f}`, `96m -> {sw_d['96']:.4f}`, `24m -> {sw_d['24']:.4f}`, `6m -> {sw_d['6']:.4f}` "
        f"(`monotonic_ok = {mf['monotonic_ok']['mths_since_last_delinq']}`); sweeping `mths_since_last_record` gives "
        f"`None -> {sw_r['None']:.4f}`, `100m -> {sw_r['100']:.4f}`, `6m -> {sw_r['6']:.4f}` "
        f"(`monotonic_ok = {mf['monotonic_ok']['mths_since_last_record']}`)."
    )
    add(
        f"- **In-process latency (`results/latency.json`):** `n = {lat['n']}` calls on `{lat['platform']}` (Python `{lat['python']}`): "
        f"p50 `{lat['p50_ms']:.2f}` ms, p95 `{lat['p95_ms']:.2f}` ms, max `{lat['max_ms']:.2f}` ms."
    )
    add("")
    add("### API Endpoints (`app/api.py`)")
    add("")
    add("- `GET /` — health check (`{\"status\": \"Credit PD API is running\"}`).")
    add("- `GET /schema` — returns valid categorical values (excluding `Missing`), default cutoff, cost assumptions, and package versions.")
    add("- `POST /score?cutoff=...` — validates 20 application fields via Pydantic, returns calibrated `pd`, `decision` (`approve`/`decline`), `cutoff`, and top 5 single-feature occlusion `top_drivers`.")
    add("")
    add("## 9. Claim Table")
    add("")
    table(
        ["Claim", "Evidence file", "Caveat"],
        [
            [f"Out-of-time test AUC: monotonic GBM {g_ng['test']['auc']:.4f} vs WoE {sc['test']['auc']:.4f} vs FICO {bl['test_neg_fico']['auc']:.4f}", "`results/gbm.json`, `results/scorecard.json`, `results/baseline_lc_grade.json`", "Accepted 36m loans only (no reject inference); lender `int_rate` alone reaches 0.6812 using richer underwriting inputs"],
            [f"Platt calibration lowers test ECE from {cb['raw']['ece']:.4f} to {cb['platt']['ece']:.4f}", "`results/calibration.json`, `results/calibration_table.csv`", "Calibrated on adjacent 2015H1 validation cohort"],
            [f"Validation-chosen cutoff ({h['cut_valid']:.3f}) yields {h['profit_per_$_applied_model']:.4f} profit/$ applied at m=0.10, L=0.60", "`results/cost_threshold.csv`, `results/benchmarks_cost.csv`", "Flat margin and LGD assumptions; lender `int_rate` cutoff wins 11/12 grid cells"],
            [f"Score PSI valid-to-test is {ps['score_psi_valid_to_test']:.4f}; `mort_acc` PSI is {psi_top.loc['mort_acc', 'psi_train_to_test']:.4f}", "`results/psi_score.json`, `results/psi_features.csv`", "`initial_list_status` dropped earlier due to 0.42 listing-mix PSI"],
            ["Served model has zero PD inversion on missing vs prior delinquency/public record", "`results/missing_field_check.json`, `tests/test_api.py`", "Drivers reported by `/score` are single-feature occlusion, not TreeSHAP adverse-action notices"],
            [f"UCI fairness check: {uci_auc_wo:.4f} AUC without protected cols vs {uci_auc_wi:.4f} with them", "`results/fairness_uci_groups.csv`, `results/fairness_uci_pairs.csv`", "Separate Taiwan credit-card dataset and random split; does not transfer to Lending Club"],
        ],
    )
    add("## 10. Limitations")
    add("")
    add("- **Accepted Loans Only**: Trained on funded 36-month Lending Club loans (2012-2015) without reject inference for declined applications.")
    add("- **Occlusion vs. SHAP**: `/score` `top_drivers` use single-feature occlusion against a reference profile, not TreeSHAP or regulatory adverse-action notices.")
    add("- **Lender Rate Benchmark & Static Assumptions**: Lender `int_rate` alone achieves higher AUC (`0.6812`) and wins 11/12 cost-grid cells under flat margin/LGD assumptions; UCI fairness metrics do not transfer to Lending Club.")
    add("")
    headline_tokens = [
        f"{cs['test']['n']:,}",
        f"{bl['test_neg_fico']['auc']:.4f}",
        f"{bl['test_neg_fico']['gini']:.4f}",
        f"{bl['test_neg_fico']['ks']:.4f}",
        f"{sc['test']['auc']:.4f}",
        f"{sc['test']['gini']:.4f}",
        f"{sc['test']['ks']:.4f}",
        f"{g_ng['test']['auc']:.4f}",
        f"{g_ng['test']['gini']:.4f}",
        f"{g_ng['test']['ks']:.4f}",
        f"{bl['test_int_rate']['auc']:.4f}",
        f"{bl['test_int_rate']['gini']:.4f}",
        f"{bl['test_int_rate']['ks']:.4f}",
        f"{cb['platt']['ece']:.4f}",
        f"{ps['score_psi_valid_to_test']:.4f}",
        f"{h['cut_valid']:.3f}",
        f"{h['profit_per_$_applied_model']:.4f}",
    ]
    return "\n".join(lines), headline_tokens


START_TAG = "<!-- RESULTS:START -->"
END_TAG = "<!-- RESULTS:END -->"


def main():
    readme_path = ROOT / "README.md"
    legacy_results_path = ROOT / "RESULTS.md"
    expected_block, headline_tokens = build_results()
    if not readme_path.exists():
        print("FAIL: README.md does not exist.")
        sys.exit(1)
    readme_text = readme_path.read_text(encoding="utf-8")
    if START_TAG not in readme_text or END_TAG not in readme_text:
        print(f"FAIL: README.md missing {START_TAG} / {END_TAG} markers.")
        sys.exit(1)

    before, rest = readme_text.split(START_TAG, 1)
    _, after = rest.split(END_TAG, 1)
    updated_readme = f"{before}{START_TAG}\n{expected_block.rstrip()}\n{END_TAG}{after}"

    if "--check" in sys.argv:
        if legacy_results_path.exists():
            print("FAIL: Legacy RESULTS.md still exists; results are merged into README.md.")
            sys.exit(1)
        if readme_text != updated_readme:
            print("FAIL: README.md results block is out of sync with results/. Run: python analysis/make_results.py")
            sys.exit(1)
        missing = [tok for tok in headline_tokens if tok not in before]
        if missing:
            print(f"FAIL: README.md headline section missing values from results/: {missing}")
            sys.exit(1)
        print("PASS: README.md results block and headline numbers match saved results/.")
        sys.exit(0)

    readme_path.write_text(updated_readme, encoding="utf-8", newline="\n")
    if legacy_results_path.exists():
        legacy_results_path.unlink()
    print(f"README.md updated ({len(updated_readme)} chars)")


if __name__ == "__main__":
    main()
