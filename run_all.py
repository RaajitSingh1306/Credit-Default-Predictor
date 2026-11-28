"""run_all.py - ONE seeded run. Writes results/results.json, ablation_results.csv, fold_results.csv.
Usage (project root):  python run_all.py "loan_data(best).csv"
Every README number must be copied from results/results.json. Same cleaning/encoding/split as main.ipynb.
"""
import sys, os, json, hashlib, platform
import importlib.metadata as md
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.model_selection import train_test_split, TimeSeriesSplit, KFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, recall_score, classification_report
from sklearn.utils import shuffle

SEED = 42
CSV = sys.argv[1] if len(sys.argv) > 1 else "loan_data(best).csv"
OUT = "results"
os.makedirs(OUT, exist_ok=True)
R = {}


def log(*a):
    print(*a, flush=True)


def rf(weight="balanced"):
    return RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight=weight, n_jobs=-1)


# ---- environment + data identity ----
env = {"python": platform.python_version(), "platform": platform.platform(), "seed": SEED}
for p in ["pandas", "numpy", "scikit-learn", "shap", "matplotlib", "joblib", "fastapi", "streamlit"]:
    try:
        env[p] = md.version(p)
    except md.PackageNotFoundError:
        env[p] = None
R["env"] = env
with open(CSV, "rb") as f:
    R["data"] = {"file": os.path.basename(CSV), "sha256": hashlib.sha256(f.read()).hexdigest(),
                 "date_range": "none - file has no date column"}
raw = pd.read_csv(CSV)
R["data"]["raw_shape"] = list(raw.shape)
R["data"]["status_counts_raw"] = {str(k): int(v) for k, v in raw.loan_status.value_counts().items()}
log("loaded", raw.shape)

# ---- cleaning (notebook cell 9) ----
bad = raw[(raw.person_age > 100) | (raw.person_emp_exp > 60)]
df = raw[raw.person_age <= 100]
df = df[df.person_emp_exp <= 60].copy()
cap = float(df.person_income.quantile(0.99))
hi = df.person_income > cap
C = {"rows_dropped": int(len(bad)), "age_gt_100": int((raw.person_age > 100).sum()),
     "exp_gt_60": int((raw.person_emp_exp > 60).sum()), "income_cap": cap,
     "n_income_above_cap_after_drop": int(hi.sum()),
     "n_income_above_cap_raw": int((raw.person_income > cap).sum()),
     "status1_rate_above_cap": float(df.loc[hi, "loan_status"].mean()),
     "status1_rate_rest": float(df.loc[~hi, "loan_status"].mean())}
df["person_income"] = df.person_income.clip(upper=cap)
C["clean_shape"] = list(df.shape)
C["age_range"] = [int(df.person_age.min()), int(df.person_age.max())]
C["exp_range"] = [int(df.person_emp_exp.min()), int(df.person_emp_exp.max())]
C["income_range"] = [float(df.person_income.min()), float(df.person_income.max())]
R["cleaning"] = C

# ---- label semantics + EDA claims ----
ct = pd.crosstab(df.previous_loan_defaults_on_file, df.loan_status)
S = {"status1_rate": float(df.loan_status.mean()),
     "prior_default_x_status": {str(k): {str(a): int(b) for a, b in v.items()} for k, v in ct.iterrows()},
     "single_rule_auc_prior_default_no": float(roc_auc_score(df.loan_status, (df.previous_loan_defaults_on_file == "No").astype(int))),
     "status1_rate_by_home": df.groupby("person_home_ownership").loan_status.mean().round(4).to_dict(),
     "status1_rate_by_education": df.groupby("person_education").loan_status.mean().round(4).to_dict(),
     "median_income_by_status": {str(k): float(v) for k, v in df.groupby("loan_status").person_income.median().items()},
     "mean_int_rate_by_status": {str(k): float(v) for k, v in df.groupby("loan_status").loan_int_rate.mean().items()},
     "corr_age_emp_exp": float(df.person_age.corr(df.person_emp_exp)),
     "corr_lpi_status": float(df.loan_percent_income.corr(df.loan_status)),
     "corr_credit_status": float(df.credit_score.corr(df.loan_status)),
     "corr_int_rate_status": float(df.loan_int_rate.corr(df.loan_status))}
R["label_semantics"] = S

# ---- encoding (cells 24-25) + split (26) ----
df["person_gender"] = LabelEncoder().fit_transform(df["person_gender"])
df["previous_loan_defaults_on_file"] = LabelEncoder().fit_transform(df["previous_loan_defaults_on_file"])
df["person_education"] = OrdinalEncoder(categories=[["High School", "Associate", "Bachelor", "Master", "Doctorate"]]).fit_transform(df[["person_education"]])
df = pd.get_dummies(df, columns=["person_home_ownership", "loan_intent"], dtype=int, drop_first=True)
df = df.drop(columns=["person_emp_exp"])
X = df.drop(columns=["loan_status"]).reset_index(drop=True)
y = df["loan_status"].reset_index(drop=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
R["split"] = {"n_features": int(X.shape[1]), "train": int(len(Xtr)), "test": int(len(Xte)),
              "status1_rate_train": float(ytr.mean()), "status1_rate_test": float(yte.mean())}
cw = {int(c): float(len(ytr) / (2 * (ytr == c).sum())) for c in (0, 1)}
R["balanced_class_weights"] = cw

# ---- models ----
def score(name, m):
    p = m.predict(Xte)
    tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
    R.setdefault("models", {})[name] = {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "test_acc": float((tn + tp) / len(yte)), "train_acc": float(m.score(Xtr, ytr)),
        "class1_precision": float(tp / (tp + fp)) if tp + fp else None, "class1_recall": float(tp / (tp + fn)),
        "class0_precision": float(tn / (tn + fn)), "class0_recall": float(tn / (tn + fp)),
        "test_auc": float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1])),
        "report": classification_report(yte, p, digits=3)}
    log("model", name, round(R["models"][name]["test_auc"], 4))


dt4 = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(Xtr, ytr)
dtf = DecisionTreeClassifier(random_state=SEED).fit(Xtr, ytr)
rfb = rf("balanced").fit(Xtr, ytr)
rfu = rf(None).fit(Xtr, ytr)
for n, m in [("dt_depth4", dt4), ("dt_full", dtf), ("rf_balanced", rfb), ("rf_unweighted", rfu)]:
    score(n, m)
os.makedirs("models", exist_ok=True)
joblib.dump(rfb, os.path.join("models", "model.pkl"), compress=3)
R["model_file"] = {"path": "models/model.pkl", "estimator": "RandomForestClassifier(balanced), fit on train split", "n_features": int(X.shape[1]), "feature_columns": list(X.columns), "sklearn": md.version("scikit-learn")}
R["dt_full_depth"] = int(dtf.get_depth())
R["gini_full_tree"] = pd.Series(dtf.feature_importances_, index=X.columns).sort_values(ascending=False).round(4).to_dict()
R["gini_depth4_tree"] = pd.Series(dt4.feature_importances_, index=X.columns).sort_values(ascending=False).round(4).to_dict()

# ---- SHAP (explained rows = 500 test rows; no background set) ----
try:
    import shap
    def shap_series(model, Xs):
        sv = shap.TreeExplainer(model).shap_values(Xs)
        sv = sv[1] if isinstance(sv, list) else sv[..., 1]
        return pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
    R["mean_abs_shap_rf_balanced"] = shap_series(rfb, Xte.sample(500, random_state=SEED)).round(4).to_dict()
except Exception as e:
    shap_series = None
    R["mean_abs_shap_rf_balanced"] = "shap unavailable: %r" % (e,)

# ---- ablation + ordered/shuffled expanding-window CV ----
configs = {"none": [], "previous_loan_defaults_on_file": ["previous_loan_defaults_on_file"],
           "loan_int_rate": ["loan_int_rate"], "both": ["previous_loan_defaults_on_file", "loan_int_rate"]}
abl, folds = [], []
for name, cols in configs.items():
    log("ablation", name)
    A_tr, A_te = Xtr.drop(columns=cols), Xte.drop(columns=cols)
    d = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(A_tr, ytr)
    r = rf("balanced").fit(A_tr, ytr)
    Xo = X.drop(columns=cols)
    Xs_, ys_ = shuffle(Xo, y, random_state=SEED)
    res = {}
    for tag, (A, b) in {"ordered": (Xo, y), "shuffled": (Xs_.reset_index(drop=True), ys_.reset_index(drop=True))}.items():
        sc = []
        for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=5).split(A), 1):
            m = rf("balanced").fit(A.iloc[tr], b.iloc[tr])
            sc.append(float(roc_auc_score(b.iloc[te], m.predict_proba(A.iloc[te])[:, 1])))
            folds.append({"dropped": name, "rows": tag, "fold": k, "auc": sc[-1], "train_rows": int(len(tr)),
                          "test_rows": int(len(te)), "test_status1_rate": float(b.iloc[te].mean())})
        res[tag] = sc
    top3 = None
    if shap_series is not None:
        top3 = ", ".join(shap_series(r, A_te.sample(500, random_state=SEED)).index[:3])
    abl.append({"dropped": name, "DT_AUC": float(roc_auc_score(yte, d.predict_proba(A_te)[:, 1])),
                "RF_AUC": float(roc_auc_score(yte, r.predict_proba(A_te)[:, 1])),
                "RF_class1_recall": float(recall_score(yte, r.predict(A_te))),
                "ordered_cv_mean": float(np.mean(res["ordered"])), "ordered_cv_std_pop": float(np.std(res["ordered"])),
                "shuffled_cv_mean": float(np.mean(res["shuffled"])), "shuffled_cv_std_pop": float(np.std(res["shuffled"])),
                "fold5_ordered": res["ordered"][-1], "fold5_shuffled": res["shuffled"][-1], "top3_shap": top3})
pd.DataFrame(abl).to_csv(os.path.join(OUT, "ablation_results.csv"), index=False)
pd.DataFrame(folds).to_csv(os.path.join(OUT, "fold_results.csv"), index=False)
R["ablation"] = abl

# ---- row-order check: 6 contiguous blocks, OOF AUC from shuffled 5-fold CV ----
oof = cross_val_predict(rf("balanced"), X, y, cv=KFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
blocks = []
for i, b in enumerate(np.array_split(np.arange(len(y)), 6), 1):
    blocks.append({"block": i, "rows": int(len(b)), "status1_rate": float(y.iloc[b].mean()),
                   "prior_default_share": float(X.previous_loan_defaults_on_file.iloc[b].mean()),
                   "mean_int_rate": float(X.loan_int_rate.iloc[b].mean()), "oof_auc": float(roc_auc_score(y.iloc[b], oof[b]))})
R["row_blocks"] = blocks

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2)
log("WROTE", os.path.join(OUT, "results.json"))
