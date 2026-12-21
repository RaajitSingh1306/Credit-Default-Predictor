import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from typing import Annotated
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

ART = joblib.load(Path(__file__).resolve().parents[1] / "models" / "credit_pd.joblib")
MODEL, PLATT = ART["model"], ART["platt"]
FEATS, NUM, CAT = ART["feats"], ART["num"], ART["cat"]
MAPS, REF, CUTOFF = ART["cat_maps"], ART["ref"], ART["cutoff"]
CATC = [c + "_c" for c in CAT]

app = FastAPI(title="Credit PD scoring")


class Application(BaseModel):
    loan_amnt: float = Field(gt=0)
    annual_inc: float = Field(gt=0)
    fico_range_low: float = Field(ge=300, le=850)
    dti: float | None = Field(default=None, ge=0)
    delinq_2yrs: float | None = Field(default=None, ge=0)
    inq_last_6mths: float | None = Field(default=None, ge=0)
    mths_since_last_delinq: float | None = Field(default=None, ge=0)
    mths_since_last_record: float | None = Field(default=None, ge=0)
    open_acc: float | None = Field(default=None, ge=0)
    pub_rec: float | None = Field(default=None, ge=0)
    revol_bal: float | None = Field(default=None, ge=0)
    revol_util: float | None = Field(default=None, ge=0)
    total_acc: float | None = Field(default=None, ge=0)
    mort_acc: float | None = Field(default=None, ge=0)
    pub_rec_bankruptcies: float | None = Field(default=None, ge=0)
    cr_hist_months: float | None = Field(default=None, ge=0)
    emp_length: str | None = None
    home_ownership: str | None = None
    verification_status: str | None = None
    purpose: str | None = None


def _recency(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    return float(1.0 / (1.0 + max(float(val), 0.0)))


def build(a):
    row = {}
    for f in NUM:
        if f == "delinq_recency":
            row[f] = _recency(a.get("mths_since_last_delinq"))
        elif f == "record_recency":
            row[f] = _recency(a.get("mths_since_last_record"))
        elif f == "loan_to_inc":
            row[f] = float(a["loan_amnt"]) / float(a["annual_inc"])
        else:
            v = a.get(f)
            row[f] = np.nan if v is None else float(v)
    if "mths_since_last_delinq" in NUM:
        v = a.get("mths_since_last_delinq")
        row["mths_since_last_delinq"] = np.nan if v is None else float(v)
    if "mths_since_last_record" in NUM:
        v = a.get("mths_since_last_record")
        row["mths_since_last_record"] = np.nan if v is None else float(v)
    row["loan_to_inc"] = float(a["loan_amnt"]) / float(a["annual_inc"])
    if not (0 <= row["dti"] <= 100):
        row["dti"] = np.nan
    for c in CAT:
        v = a.get(c)
        fallback = MAPS[c].get("Missing", REF[c + "_c"])
        key = "Missing" if v is None else v
        row[c + "_c"] = float(MAPS[c].get(key, fallback))
    return pd.DataFrame([row])[FEATS].astype(float)


def calibrated(df):
    raw = np.clip(MODEL.predict_proba(df)[:, 1], 1e-6, 1 - 1e-6)
    return PLATT.predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]


@app.get("/")
def root():
    return {"status": "Credit PD API is running"}


@app.get("/schema")
def schema():
    return {
        "categories": {c: [k for k in MAPS[c] if k != "Missing"] for c in CAT},
        "cutoff": CUTOFF,
        "assumptions": ART["cutoff_assumptions"],
        "versions": ART["versions"],
    }


@app.post("/score")
def score(a: Application, cutoff: Annotated[float | None, Query(ge=0.0, le=1.0)] = None):
    x = build(a.model_dump())
    occ = pd.concat([x] * len(FEATS), ignore_index=True)
    for i, f in enumerate(FEATS):
        occ.loc[i, f] = REF[f]
    ps = calibrated(pd.concat([x, occ], ignore_index=True))
    p = float(ps[0])
    deltas = p - ps[1:]
    cut = CUTOFF if cutoff is None else cutoff
    top = np.argsort(-np.abs(deltas))[:5]
    return {
        "pd": round(p, 4),
        "decision": "approve" if p <= cut else "decline",
        "cutoff": cut,
        "assumptions": ART["cutoff_assumptions"],
        "top_drivers": [
            {
                "feature": FEATS[i][:-2] if FEATS[i] in CATC else FEATS[i],
                "effect_on_pd": round(float(deltas[i]), 4),
            }
            for i in top
        ],
        "note": "Drivers are single-feature occlusion vs a reference profile: train median, most common category, and 0 recency for delinquency/public-record fields (positive raises PD). Not SHAP and not adverse-action reasons.",
    }
