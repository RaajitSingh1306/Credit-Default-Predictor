import pandas as pd, numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

d = pd.read_csv("data/UCI_Credit_Card.csv")
T = "default.payment.next.month"
d["sex"] = d["SEX"].map({1: "male", 2: "female"})
d["marr"] = d["MARRIAGE"].map({1: "married", 2: "single", 3: "other", 0: "other"})
d["age_band"] = pd.cut(d["AGE"], [0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"]).astype(str)
PROT = ["SEX", "MARRIAGE", "AGE"]
base = [c for c in d.columns if c not in PROT + ["ID", T, "sex", "marr", "age_band"]]
tr, tmp = train_test_split(d, test_size=0.4, stratify=d[T], random_state=0)
va, te = train_test_split(tmp, test_size=0.5, stratify=tmp[T], random_state=0)

def run(name, feats):
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=1.0, random_state=0).fit(tr[feats], tr[T])
    pv, pt = m.predict_proba(va[feats])[:, 1], m.predict_proba(te[feats])[:, 1]
    thr = np.quantile(pv, 1 - tr[T].mean())
    x = te.assign(p=pt, flag=(pt >= thr).astype(int))
    print(name, "overall test AUC", round(roc_auc_score(x[T], x["p"]), 4), "flag rate", round(x["flag"].mean(), 3))
    rows = []
    for a in ["sex", "age_band", "marr"]:
        for g, s in x.groupby(a):
            rows.append({"model": name, "attr": a, "group": g, "n": len(s), "default_rate": round(s[T].mean(), 3), "mean_pred": round(s["p"].mean(), 3), "flag_rate": round(s["flag"].mean(), 3), "fpr": round(s.loc[s[T] == 0, "flag"].mean(), 3), "auc": round(roc_auc_score(s[T], s["p"]), 3)})
    rng = np.random.default_rng(0)
    gaps = []
    for a in ["sex", "age_band", "marr"]:
        fl, fp = [], []
        for _ in range(200):
            b = x.sample(len(x), replace=True, random_state=int(rng.integers(1e9)))
            g1 = b.groupby(a)["flag"].mean()
            g2 = b[b[T] == 0].groupby(a)["flag"].mean()
            fl.append(g1.max() - g1.min()); fp.append(g2.max() - g2.min())
        g1 = x.groupby(a)["flag"].mean(); g2 = x[x[T] == 0].groupby(a)["flag"].mean()
        gaps.append({"model": name, "attr": a, "flag_gap": round(g1.max() - g1.min(), 3), "flag_gap_ci": [round(np.percentile(fl, 2.5), 3), round(np.percentile(fl, 97.5), 3)], "fpr_gap": round(g2.max() - g2.min(), 3), "fpr_gap_ci": [round(np.percentile(fp, 2.5), 3), round(np.percentile(fp, 97.5), 3)]})
    return rows, gaps

r1, g1 = run("without_protected", base)
r2, g2 = run("with_protected", base + PROT)
t = pd.DataFrame(r1 + r2)
t.to_csv("results/fairness_uci_groups.csv", index=False)
print(t.to_string(index=False))
with open("results/fairness_uci_gaps.json", "w", newline="", encoding="utf-8") as f:
    json.dump(g1 + g2, f, indent=2)
print(json.dumps(g1 + g2, indent=1))
