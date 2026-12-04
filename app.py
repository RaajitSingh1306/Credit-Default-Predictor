import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ART = joblib.load(Path(__file__).parent / "models" / "credit_pd.joblib")
MODEL, PLATT = ART["model"], ART["platt"]
FEATS, NUM, CAT = ART["feats"], ART["num"], ART["cat"]
MAPS, REF, CUTOFF = ART["cat_maps"], ART["ref"], ART["cutoff"]
CATC = [c + "_c" for c in CAT]

app = FastAPI(title="Credit PD scoring")


class Application(BaseModel):
    loan_amnt: float = Field(gt=0)
    annual_inc: float = Field(gt=0)
    fico_range_low: float
    dti: float | None = None
    delinq_2yrs: float | None = None
    inq_last_6mths: float | None = None
    mths_since_last_delinq: float | None = None
    mths_since_last_record: float | None = None
    open_acc: float | None = None
    pub_rec: float | None = None
    revol_bal: float | None = None
    revol_util: float | None = None
    total_acc: float | None = None
    mort_acc: float | None = None
    pub_rec_bankruptcies: float | None = None
    cr_hist_months: float | None = None
    emp_length: str | None = None
    home_ownership: str | None = None
    verification_status: str | None = None
    purpose: str | None = None


def build(a):
    row = {}
    for f in NUM:
        v = a.get(f)
        row[f] = np.nan if v is None else float(v)
    row["loan_to_inc"] = a["loan_amnt"] / a["annual_inc"]
    if not (0 <= row["dti"] <= 100):
        row["dti"] = np.nan
    for c in CAT:
        v = a.get(c)
        row[c + "_c"] = MAPS[c].get("Missing" if v is None else v, np.nan)
    return pd.DataFrame([row])[FEATS].astype(float)


def calibrated(df):
    raw = np.clip(MODEL.predict_proba(df)[:, 1], 1e-6, 1 - 1e-6)
    return PLATT.predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]


@app.get("/")
def root():
    return {"status": "Credit PD API is running"}


@app.get("/schema")
def schema():
    return {"categories": {c: [k for k in MAPS[c] if k != "Missing"] for c in CAT},
            "cutoff": CUTOFF, "assumptions": ART["cutoff_assumptions"], "versions": ART["versions"]}


@app.post("/score")
def score(a: Application, cutoff: float | None = None):
    x = build(a.model_dump())
    occ = pd.concat([x] * len(FEATS), ignore_index=True)
    for i, f in enumerate(FEATS):
        occ.loc[i, f] = REF[f]
    ps = calibrated(pd.concat([x, occ], ignore_index=True))
    p = float(ps[0])
    deltas = p - ps[1:]
    cut = CUTOFF if cutoff is None else cutoff
    top = np.argsort(-np.abs(deltas))[:5]
    return {"pd": round(p, 4),
            "decision": "approve" if p <= cut else "decline",
            "cutoff": cut,
            "assumptions": ART["cutoff_assumptions"],
            "top_drivers": [{"feature": FEATS[i][:-2] if FEATS[i] in CATC else FEATS[i],
                             "effect_on_pd": round(float(deltas[i]), 4)} for i in top],
            "note": "Drivers are single-feature occlusion vs a reference profile: train median, most common category, and a missing value for fields missing in most train rows (positive raises PD). Not SHAP and not adverse-action reasons."}

# To run: uvicorn app:app
